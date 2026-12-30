"""Build packed and generated projections without touching the reference weights."""

from functools import lru_cache

import mlx.core as mx

from ..spec import Kernel, LabError
from .source import verified_source


def groups(layer):
    a, m = layer.self_attn, layer.mlp
    return {
        "qkv": (a.q_proj, a.k_proj, a.v_proj),
        "out": (a.o_proj,),
        "up": (m.gate_proj, m.up_proj),
        "down": (m.down_proj,),
    }


def head(model):
    return (model.model.embed_tokens if model.args.tie_word_embeddings else model.lm_head,)


def geometry(layers):
    first = layers[0]
    n = sum(layer.weight.shape[0] for layer in layers)
    dtype = first.weight.dtype
    if any(
        layer.weight.dtype != dtype
        or layer.weight.shape[1] != first.weight.shape[1]
        or hasattr(layer, "bias") != hasattr(first, "bias")
        for layer in layers
    ):
        raise LabError("Mixed projection geometry")
    if hasattr(first, "scales"):
        for layer in layers:
            if (layer.group_size, layer.bits, layer.mode) != (64, 4, "affine") or not (
                layer.weight.dtype == mx.uint32
                and layer.scales.dtype == layer.biases.dtype == mx.bfloat16
                and layer.scales.shape
                == layer.biases.shape
                == (layer.weight.shape[0], layer.weight.shape[1] // 8)
            ):
                raise LabError("The Q4 path expects affine BF16 groups of 64")
        return "q4", first.weight.shape[1] * 8, n
    if dtype not in (mx.float16, mx.bfloat16, mx.float32):
        raise LabError("Unsupported dense weights")
    return "dense", first.weight.shape[1], n


@lru_cache(maxsize=128)
def _compile(k):
    names = {"dense": ["x", "w"], "q4": ["x", "w", "affine"], "choose": ["x"]}
    source = verified_source(k)
    return mx.fast.metal_kernel(
        name="kernellab_" + k.source_hash[:20],
        input_names=names[k.family],
        output_names=["out"],
        source=source,
    )


def chooser(k: Kernel | None):
    if k is None:
        return lambda scores: mx.argmax(scores, axis=-1, keepdims=True)
    if k.family != "choose":
        raise LabError("Invalid token selector")
    kernel = _compile(k)

    def select(scores):
        if scores.ndim != 2 or scores.shape[-1] != k.width:
            raise LabError("Selector shape changed")
        batch = scores.shape[0]
        return kernel(
            inputs=[scores],
            grid=(k.group, batch, 1),
            threadgroup=(k.group, 1, 1),
            output_shapes=[(batch, 1)],
            output_dtypes=[mx.uint32],
        )[0]

    return select


def projection(layers, k: Kernel | None = None, indexed=False):
    family, width, n = geometry(layers)
    if k and (k.family, k.width, k.rows) != (family, width, n):
        raise LabError("Kernel does not match projection geometry")

    def rows(name):
        tensors = [getattr(layer, name) for layer in layers]
        return tensors[0] if len(tensors) == 1 else mx.concatenate(tensors, axis=0)

    w = rows("weight")
    add = rows("bias") if hasattr(layers[0], "bias") else None
    if add is not None:
        mx.eval(add)
    if family == "q4":
        s, b = rows("scales"), rows("biases")
    if k is None:
        if family == "dense":
            mx.eval(w)
            return (lambda x: mx.addmm(add, x, w.T)) if add is not None else (lambda x: x @ w.T)
        if indexed:
            # A per-batch view keeps MLX on the one-row reduction even at B>=3.
            # The leading singleton broadcasts without duplicating the weights.
            w, s, b = w[None], s[None], b[None]
        mx.eval(w, s, b)

        def apply(x):
            y = mx.quantized_matmul(x, w, s, b, transpose=True, group_size=64, bits=4)
            return y + add if add is not None else y

        return apply

    fn = _compile(k)
    if family == "q4":

        def interleave(t):
            return mx.contiguous(t.reshape(n // 4, 4, -1).transpose(0, 2, 1))

        # Preserve both affine BF16 values bit for bit.
        affine = (s.view(mx.uint16).astype(mx.uint32) << 16) | b.view(mx.uint16).astype(
            mx.uint32
        )
        arrays = [interleave(w), interleave(affine)]
        threads = n * 8
        dtype = mx.bfloat16
    else:
        arrays = [mx.contiguous(w)]
        threads = n * 32
        dtype = w.dtype
    mx.eval(*arrays)

    def matvec(x):
        if (
            x.ndim != 3
            or x.shape[1:] != (1, width)
            or x.dtype != dtype
            or (family == "dense" and x.shape[0] != 1)
        ):
            raise LabError("Generated matvec shape changed")
        batch = x.shape[0]
        tiles = (batch + k.vectors - 1) // k.vectors
        padding = tiles * k.vectors - batch
        if padding:
            x = mx.pad(x, [(0, padding), (0, 0), (0, 0)])
        out = fn(
            inputs=[x, *arrays],
            template=[("T", dtype)],
            grid=(threads, tiles, 1),
            threadgroup=(k.group, 1, 1),
            output_shapes=[(batch + padding, 1, n)],
            output_dtypes=[dtype],
        )[0]
        if padding:
            out = out[:batch]
        return out + add if add is not None else out

    return matvec
