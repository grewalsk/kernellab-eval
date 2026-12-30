"""Compile and time Triton candidates independently of the request benchmark."""

import hashlib
import random
from dataclasses import asdict
from statistics import median
from time import perf_counter_ns

import torch

from ..spec import LabError
from .decode import rotate
from .kernels import Operation, variants


def _inputs(b, tokens, op):
    layer = b.model.model.layers[0]
    a = layer.self_attn
    ids = torch.tensor([row[-1:] for row in tokens], device=b.device)
    x = b.model.model.embed_tokens(ids)
    noise = torch.randn_like(x)
    vectors = [x, noise, torch.zeros_like(x), -x]
    if op in ("rms", "rms_scale"):
        return (lambda layer, z: layer(z)), [(layer.input_layernorm, z) for z in vectors]
    normed = [layer.input_layernorm(z) for z in vectors]
    if op == "swiglu":
        m = layer.mlp
        return (lambda g, u: m.act_fn(g) * u), [(m.gate_proj(z), m.up_proj(z)) for z in normed]
    batch = len(tokens)
    capacity = 32
    samples = []
    for idx, z in zip((0, 1, 15, 31), normed):
        q = a.q_proj(z).view(batch, b.heads, b.dim)
        key = a.k_proj(z).view(batch, b.kv, b.dim)
        value = a.v_proj(z).view(batch, b.kv, b.dim)
        positions = torch.full((batch, 1), idx, device=b.device, dtype=torch.long)
        cos, sin = b.model.model.rotary_emb(z, positions)
        slot = torch.tensor([idx], device=b.device)
        kc = torch.ones((batch, b.kv, capacity, b.dim), device=b.device, dtype=b.dtype)
        vc = -kc
        samples.append((q, key, value, cos.contiguous(), sin.contiguous(), slot, kc, vc))

    def native(q, k, v, cos, sin, slot, keys, values):
        keys.index_copy_(2, slot, rotate(k, cos, sin).unsqueeze(2))
        values.index_copy_(2, slot, v.unsqueeze(2))
        return rotate(q, cos, sin)

    return native, samples


def _snapshot(op, fn, args):
    if op == "rotary":
        args = (*args[:-2], args[-2].clone(), args[-1].clone())
        return (fn(*args), args[-2], args[-1])
    return (fn(*args),)


def _time(fn, samples):
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(8):
        for sample in samples:
            fn(*sample)
    stop.record()
    stop.synchronize()
    return start.elapsed_time(stop) * 1e6 / (8 * len(samples))


def _bench(b, tokens, op, emit, rng):
    native, samples = _inputs(b, tokens, op)
    target = [_snapshot(op, native, args) for args in samples]
    result = {"op": op, "family": "triton", "variants": []}
    fns = {None: native}
    records = {}
    for k, text in variants(b, op):
        emit(k, text)
        result["shape"] = [k.rows, k.width]
        row = {"kernel": asdict(k)}
        result["variants"].append(row)
        try:
            start = perf_counter_ns()
            fn = Operation(b, k)
            checked = different = 0
            for sample, reference in zip(samples, target, strict=True):
                outputs = _snapshot(op, fn, sample)
                for y, ref in zip(outputs, reference, strict=True):
                    if y.dtype != ref.dtype or y.shape != ref.shape:
                        raise LabError("Triton output metadata changed")
                    different += int(
                        ((ref != y) | ~torch.isfinite(y) | ~torch.isfinite(ref)).sum().item()
                    )
                    checked += y.numel()
            row.update(
                checked=checked,
                different=different,
                build_and_check_ns=perf_counter_ns() - start,
            )
            asm = getattr(fn.compiled, "asm", {})
            if "ptx" in asm:
                ptx = asm["ptx"].encode()
                row.update(ptx_sha256=hashlib.sha256(ptx).hexdigest(), ptx_bytes=len(ptx))
            if different:
                row["rejected"] = "output_mismatch"
                continue
            fns[k] = fn
            records[k] = row
        except Exception as exc:
            if isinstance(exc, torch.cuda.OutOfMemoryError):
                raise
            row["rejected"] = "compilation_or_execution_error"
            row["error_type"] = type(exc).__name__
            # Only a compiler diagnostic, outside customer request processing.
            row["reason"] = str(exc)[:360]
    order = list(fns)
    latency = {k: [] for k in fns}
    for k in order:
        _time(fns[k], samples)
    for _ in range(5):
        rng.shuffle(order)
        for k in order:
            latency[k].append(_time(fns[k], samples))
    for k, row in records.items():
        row["samples_ns"] = latency[k]
    winner = min(records, key=lambda k: median(latency[k]), default=None)
    result.update(native_ns=latency[None], fastest=winner.source_hash if winner else None)
    return (
        result,
        winner,
        winner is not None and median(latency[winner]) < median(latency[None]),
    )


@torch.inference_mode()
def screen(b, call, emit):
    tokens = b.inputs(call)[: b.settings.max_batch]
    rng = random.Random(b.settings.seed)
    results, top, hybrid = [], [], []
    with torch.random.fork_rng(devices=[b.device.index]):
        torch.cuda.manual_seed(b.settings.seed)
        for op in ("rotary", "rms", "rms_scale", "swiglu"):
            result, k, beats = _bench(b, tokens, op, emit, rng)
            results.append(result)
            if k:
                top.append(k)
                if beats:
                    hybrid.append(k)
    return results, tuple(top), tuple(hybrid)
