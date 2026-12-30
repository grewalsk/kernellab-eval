"""Compile source variants and compare real outputs before timing any kernel."""

from dataclasses import asdict
from random import Random
from statistics import median
from time import perf_counter_ns

import mlx.core as mx
from mlx_lm.models.activations import swiglu

from ..spec import LabError
from .projections import chooser, geometry, groups, head, projection
from .source import generate


def _samples(model, ids):
    layer = model.layers[0]
    t = mx.array([ids[-24:]], mx.uint32)
    x = model.model.embed_tokens(t[:, -1:])
    z = layer.input_layernorm(x)
    a = layer.self_attn
    # At sequence length one causal attention returns the repeated V heads.
    v = a.v_proj(z).reshape(1, 1, a.n_kv_heads, -1)
    v = mx.repeat(v, a.n_heads // a.n_kv_heads, axis=2).reshape(1, 1, -1)
    u = layer.post_attention_layernorm(x + a.o_proj(v))
    m = layer.mlp
    down = swiglu(m.gate_proj(u), m.up_proj(u))
    h = model.model(t)[:, -1:, :]
    scores = projection(head(model))(h)[:, -1, :]
    samples = dict(
        qkv=z,
        out=v,
        up=u,
        down=down,
        head=h,
        choose=scores - mx.logsumexp(scores, axis=-1, keepdims=True),
    )
    mx.eval(samples)
    return samples


def _vectors(x, op):
    w = x.shape[-1]
    noise = mx.random.normal(x.shape, key=mx.random.key(177)).astype(x.dtype)
    vectors = [x, mx.zeros_like(x), noise, -x]
    if op == "choose":
        # Exercise ties across lanes and first/last vocabulary positions in a batch.
        edge = mx.arange(w)
        ties = mx.where((edge == 3) | (edge == w - 1), 2, 0).astype(x.dtype)
        vectors.append(mx.stack([ties, edge.astype(x.dtype), -edge.astype(x.dtype)]))
    mx.eval(vectors)
    return vectors


def _compare(fn, vectors, expected):
    wrong = total = 0
    for x, ref in zip(vectors, expected, strict=True):
        got = fn(x)
        if got.shape != ref.shape or got.dtype != ref.dtype:
            raise LabError("Projection output shape or dtype changed")
        errors = (ref != got) | (~mx.isfinite(got)) | (~mx.isfinite(ref))
        wrong += int(mx.sum(errors).item())
        total += ref.size
    return wrong, total


def _measure(fn, vectors, count):
    mx.synchronize()
    start = perf_counter_ns()
    values = [fn(vectors[i % len(vectors)]) for i in range(count)]
    mx.eval(values)
    mx.synchronize()
    return (perf_counter_ns() - start) / count


def _bench(op, layers, x, emit, rng, tile=1):
    if op == "choose":
        family, w, n = "choose", x.shape[-1], 1
        build = chooser
    else:
        family, w, n = geometry(layers)

        def build(k):
            return projection(layers, k, indexed=tile > 1)

    native = build(None)
    if tile > 1:
        noise = mx.random.normal((tile - 1, 1, w), key=mx.random.key(92)).astype(x.dtype)
        x = mx.concatenate([x, noise], axis=0)
    vectors = _vectors(x, op)
    expected = (
        [native(v) for v in vectors]
        if tile == 1
        else [
            mx.concatenate([native(v[i : i + 1]) for i in range(tile)], axis=0) for v in vectors
        ]
    )
    mx.eval(expected)
    info = {"op": op, "family": family, "shape": [n, w], "vectors": tile, "variants": []}
    valid = {}
    latency = {None: []}
    for k, code in generate(op, family, w, n, tile):
        emit(k, code)
        row = {"kernel": asdict(k)}
        info["variants"].append(row)
        try:
            start = perf_counter_ns()
            fn = build(k)
            wrong, checked = _compare(fn, vectors, expected)
            row.update(
                build_and_check_ns=perf_counter_ns() - start, different=wrong, checked=checked
            )
            if wrong:
                row["rejected"] = "output_mismatch"
                continue
            valid[k] = row
            latency[k] = []
        except (ValueError, TypeError, RuntimeError, LabError) as exc:
            row["rejected"] = type(exc).__name__
            row["reason"] = str(exc)[:240]
    # Rebuild each trial outside the timed region to bound weight-buffer memory.
    trials = list(latency)
    rng.shuffle(trials)
    count = 3 if w * n > 8_000_000 else 12
    for k in trials:
        fn = build(k)
        _measure(fn, vectors, 2)
        latency[k] = [_measure(fn, vectors[:4], count) for _ in range(5)]
        del fn
    info["native_ns"] = latency[None]
    for k, row in valid.items():
        row["samples_ns"] = latency[k]
    top = min(valid, key=lambda k: median(latency[k]), default=None)
    info["fastest"] = top.source_hash if top else None
    beats = top is not None and median(latency[top]) < median(latency[None])
    return info, top, beats


def screen(model, ids, emit, seed, tile=1):
    samples = _samples(model, ids)
    rng = Random(seed)
    ops = {**groups(model.layers[0]), "head": head(model), "choose": ()}
    info, fastest, hybrid = [], [], []
    for op, layers in ops.items():
        if op == "choose" and tile != 1:
            continue
        result, winner, beats = _bench(op, layers, samples[op], emit, rng, tile)
        info.append(result)
        if winner:
            fastest.append(winner)
            if beats:
                hybrid.append(winner)
        mx.clear_cache()
    return info, tuple(fastest), tuple(hybrid)
