"""Compiled greedy generation for full attention Qwen2 and Llama decoders.

The reference for attention, normalization, RoPE and the MLP is MLX-LM.
See ../notices/MLX-LM-LICENSE. The baseline model is never patched.
"""

from dataclasses import dataclass

import mlx.core as mx
from mlx_lm.models.activations import swiglu

from ..spec import LabError
from .projections import chooser, groups, head, projection


@dataclass(frozen=True)
class Layer:
    norm: object
    post: object
    rope: object
    scale: float
    qkv: object
    out: object
    up: object
    down: object

    @classmethod
    def make(cls, layer, kernels, indexed):
        a = layer.self_attn
        ops = {
            op: projection(parts, kernels.get(op), indexed)
            for op, parts in groups(layer).items()
        }
        return cls(
            layer.input_layernorm, layer.post_attention_layernorm, a.rope, a.scale, **ops
        )


def merge(states, lengths, capacity, right=False):
    """Unequal prompts can share a write slot or append at individual offsets."""
    longest = max(lengths)
    if len(states) == 1 and all(c.keys.shape[2] == capacity for c in states[0]):
        return [(c.keys, c.values) for c in states[0]]

    def stack(entries, name):
        rows = []
        for c, length in zip(entries, lengths, strict=True):
            x = getattr(c, name)[:, :, :length, :]
            pad = (0, capacity - length) if right else (longest - length, capacity - longest)
            rows.append(mx.pad(x, [(0, 0), (0, 0), pad, (0, 0)]))
        return mx.concatenate(rows, axis=0) if len(rows) > 1 else rows[0]

    return [
        (stack(layer, "keys"), stack(layer, "values")) for layer in zip(*states, strict=True)
    ]


class Graph:
    def __init__(self, model, plan):
        a = model.args
        self.heads = a.num_attention_heads
        self.kv = a.num_key_value_heads
        self.dim = getattr(a, "head_dim", None) or a.hidden_size // self.heads
        self.width = self.heads * self.dim
        self.key_width = self.kv * self.dim
        self.model = model
        self.plan = plan
        kernels = {k.op: k for k in plan.kernels}
        if self.heads % self.kv or len(kernels) != len(plan.kernels):
            raise LabError("Invalid attention layout or duplicate kernel")
        if plan.batch > 1 and any(k.family == "dense" for k in kernels.values()):
            raise LabError("Single-vector projection in a batched plan")
        indexed = plan.attention == "indexed"
        self.ops = [Layer.make(layer, kernels, indexed) for layer in model.layers]
        self.readout = projection(head(model), kernels.get("head"), indexed)
        self.choose = chooser(kernels.get("choose"))
        self.step = mx.compile(self._step)

    def _step(self, x, index, pads, state):
        h = self.model.model.embed_tokens(x)
        batch = x.shape[0]
        capacity = state[0][0].shape[2]
        keys = mx.arange(capacity)
        offset = index if batch == 1 else index - pads
        mask = keys <= index
        if batch > 1:
            mask = (
                keys <= offset[:, None]
                if self.plan.attention == "indexed"
                else (keys >= pads[:, None]) & mask
            )
            mask = mask[:, None, None, :]
        if self.plan.attention == "grouped" and batch > 1:
            mask = mx.repeat(mask, self.kv, axis=0)
        updated = []
        for op, (k_cache, v_cache) in zip(self.ops, state, strict=True):
            q, k, v = mx.split(
                op.qkv(op.norm(h)), [self.width, self.width + self.key_width], axis=-1
            )
            q = op.rope(q.reshape(batch, self.heads, 1, self.dim), offset=offset)
            k = op.rope(k.reshape(batch, self.kv, 1, self.dim), offset=offset)
            v = v.reshape(batch, self.kv, 1, self.dim)
            if batch > 1 and self.plan.attention == "indexed":
                rows = mx.broadcast_to(offset.reshape(batch, 1, 1, 1), k.shape)
                k_cache = mx.put_along_axis(k_cache, rows, k, axis=2)
                v_cache = mx.put_along_axis(v_cache, rows, v, axis=2)
            else:
                k_cache = mx.slice_update(k_cache, k, index, axes=[2])
                v_cache = mx.slice_update(v_cache, v, index, axes=[2])
            updated.append((k_cache, v_cache))
            if self.plan.attention == "grouped":
                # Fold adjacent query heads into the row dimension. Each group reads
                # just one shared KV head, with the identical mask on every row.
                q = q.reshape(batch * self.kv, 1, self.heads // self.kv, self.dim)
                k_cache = k_cache.reshape(batch * self.kv, 1, capacity, self.dim)
                v_cache = v_cache.reshape(batch * self.kv, 1, capacity, self.dim)
            context = mx.fast.scaled_dot_product_attention(
                q, k_cache, v_cache, scale=op.scale, mask=mask
            )
            h = h + op.out(context.reshape(batch, 1, self.width))
            gate, up = mx.split(op.up(op.post(h)), 2, axis=-1)
            h = h + op.down(swiglu(gate, up))
        logits = self.readout(self.model.model.norm(h))[:, -1, :]
        scores = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        return self.choose(scores), updated, logits

    def decode(self, inputs, limit, stop, prefill, stats, on_first, inspect=None):
        lengths = [len(ids) - 1 for ids in inputs]
        pos = max(lengths)
        page = self.plan.page
        capacity = ((pos + limit + page - 1) // page) * page
        states = [prefill.fill(ids) for ids in inputs]
        history = merge(states, lengths, capacity, self.plan.attention == "indexed")
        del states
        pads = mx.array([pos - n for n in lengths], mx.int32)
        x = mx.array([[ids[-1]] for ids in inputs], mx.uint32)
        out = [[] for _ in inputs]
        active = [True] * len(inputs)
        stats["capacity"] = max(stats.get("capacity", 0), capacity)

        def queue(x, offset, state):
            y, cache, logits = self.step(x, mx.array([offset]), pads, state)
            mx.async_eval(y)
            stats["steps"] += 1
            if inspect is not None:
                inspect(logits)
            return y, cache

        current, history = queue(x, pos, history)
        for i in range(limit):
            if i + 1 < limit and inspect is None:
                following, history = queue(current, pos + i + 1, history)
            tokens = (
                [current.item()] if len(inputs) == 1 else [row[0] for row in current.tolist()]
            )
            if i == 0:
                on_first()
            for j, token in enumerate(tokens):
                if active[j]:
                    out[j].append(token)
                    active[j] = token not in stop
            if not any(active):
                break
            if i + 1 < limit:
                if inspect is not None:
                    following, history = queue(current, pos + i + 1, history)
                current = following
        return out

    def close(self):
        self.step = None
