"""Take a shorter prefix hit without changing the expected MLX reduction partitions.

The mapping is specific to the tested M1 Pro, four-bit Qwen checkpoint and package
versions. It is an empirical path. See ../notices/MLX-LICENSE, MLX-LM-LICENSE and
the paired numerical replay. No learned weight, scale or affine bias is refitted.
"""

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.activations import swiglu

from .layout import partitions, signature


def extent(old_rows, new_rows, shared):
    if min(old_rows, new_rows) < 65 or max(old_rows, new_rows) > 2048:
        return 0
    if signature(old_rows) != signature(new_rows):
        return 0
    # Leave two 32-row tiles, counting a partial tile, to process in MLX.
    n = ((new_rows - 33) // 32) * 32
    return n if n <= shared else 0


def _plan(layers, rows):
    sample = layers[0]
    inputs = sample.weight.shape[-1] * 8
    outputs = sample.weight.shape[0]
    target = partitions(rows, inputs, outputs)
    # Any retained suffix between 33 and 64 positions has the same number of tiles.
    if len(layers) == 1 and partitions(64, inputs, outputs) == target:
        return sample, 0

    def weights(name):
        entries = [getattr(layer, name) for layer in layers]
        return entries[0] if len(entries) == 1 else mx.concatenate(entries, axis=0)

    w, s, b = map(weights, ("weight", "scales", "biases"))
    bias = weights("bias") if hasattr(sample, "bias") else None
    count = outputs * len(layers)
    width = count
    if target == 1:
        # Two output-channel groups map to an unsplit, batched MLX multiplication.
        # They read the same activations and occupy views of the original matrix.
        w, s, b = [t.reshape(2, count // 2, -1) for t in (w, s, b)]
    else:
        # Increase output width until MLX chooses the original partition count.
        # Padded rows are zero and never enter the model's hidden state.
        while partitions(64, inputs, width) != target:
            width += 32
            if width > 4096:
                raise ValueError("Unsupported matrix partition count")
        if width != count:
            w, s, b = [mx.pad(t, [(0, width - count), (0, 0)]) for t in (w, s, b)]
    mx.eval(w, s, b)
    if bias is not None:
        mx.eval(bias)
    allocated = sum(t.nbytes for t in (w, s, b)) if width != count or len(layers) > 1 else 0
    if bias is not None and len(layers) > 1:
        allocated += bias.nbytes

    def apply(x):
        out = mx.quantized_matmul(x, w, s, b, transpose=True, group_size=64, bits=4)
        if target == 1:
            out = out.transpose(1, 0, 2).reshape(1, x.shape[1], count)
        elif width != count:
            out = out[:, :, :count]
        return out + bias if bias is not None else out

    return apply, allocated


class SuffixModel(nn.Module):
    """The token-by-token part always delegates to the unmodified source model."""

    def __init__(self, model, rows):
        super().__init__()
        self.source = model
        self.profile = signature(rows)
        ops = []
        extra = 0
        for layer in model.layers:
            a, ff = layer.self_attn, layer.mlp
            groups = (
                (a.q_proj,),
                (a.k_proj, a.v_proj),
                (a.o_proj,),
                (ff.gate_proj,),
                (ff.up_proj,),
                (ff.down_proj,),
            )
            projections = [_plan(group, rows) for group in groups]
            extra += sum(n for _, n in projections)
            ops.append(tuple(fn for fn, _ in projections))
        self._plans = tuple(ops)
        self.extra = extra
        self.calls = 0

    @property
    def layers(self):
        return self.source.layers

    def __call__(self, x, cache=None, input_embeddings=None):
        if x.shape[1] == 1:
            return self.source(x, cache=cache, input_embeddings=input_embeddings)
        n = x.shape[1]
        if (
            x.shape != (1, n)
            or not 33 <= n <= 64
            or not cache
            or input_embeddings is not None
            or signature(n + cache[0].offset) != self.profile
        ):
            raise ValueError("The projection plan is specific to one cached prompt suffix")
        self.calls += 1
        h = self.source.model.embed_tokens(x)
        for layer, op, state in zip(self.layers, self._plans, cache, strict=True):
            a = layer.self_attn
            query, kv, output, gate, up, down = op
            z = layer.input_layernorm(h)
            q = query(z).reshape(1, n, 14, 64).transpose(0, 2, 1, 3)
            k, v = mx.split(kv(z), 2, axis=-1)
            k = k.reshape(1, n, 2, 64).transpose(0, 2, 1, 3)
            v = v.reshape(1, n, 2, 64).transpose(0, 2, 1, 3)
            q = a.rope(q, offset=state.offset)
            k = a.rope(k, offset=state.offset)
            k, v = state.update_and_fetch(k, v)
            ctx = mx.fast.scaled_dot_product_attention(q, k, v, scale=a.scale, mask="causal")
            h = h + output(ctx.transpose(0, 2, 1, 3).reshape(1, n, 896))
            z = layer.post_attention_layernorm(h)
            h = h + down(swiglu(gate(z), up(z)))
        return self.source.model.embed_tokens.as_linear(self.source.model.norm(h))
