"""Triton specializations for projection rotation and storage, SiLU, and RMSNorm.

The persisted text identifies the exact template and specialization. Deployments
always instantiate packaged functions using validated values, never eval or exec.
"""

import hashlib
import inspect
from dataclasses import replace

import torch
import triton
import triton.language as tl

from ..spec import Kernel, LabError


@triton.jit
def _rotary(
    Q,
    K,
    V,
    COS,
    SIN,
    SLOT,
    OUT,
    KC,
    VC,
    H: tl.constexpr,
    KV: tl.constexpr,
    D: tl.constexpr,
    CAP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Flatten the query and key vectors for one token. Only the key lanes write
    # to the K and V caches. Cosines are shared by the heads of the same row.
    b = tl.program_id(1)
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    d = idx % D
    other = idx + tl.where(d < D // 2, D // 2, -D // 2)
    isq = idx < H * D
    isk = (idx >= H * D) & (idx < (H + KV) * D)
    qi = b * H * D
    ki = b * KV * D - H * D
    x = tl.where(
        isq, tl.load(Q + qi + idx, mask=isq, other=0), tl.load(K + ki + idx, mask=isk, other=0)
    )
    r = tl.where(
        isq,
        tl.load(Q + qi + other, mask=isq, other=0),
        tl.load(K + ki + other, mask=isk, other=0),
    )
    c = tl.load(COS + b * D + d)
    s = tl.load(SIN + b * D + d)
    # Match the two rounding points of the eager products.
    a = (x.to(tl.float32) * c.to(tl.float32)).to(Q.dtype.element_ty)
    rot = tl.where(d < D // 2, -r, r)
    z = (rot.to(tl.float32) * s.to(tl.float32)).to(Q.dtype.element_ty)
    y = a + z
    slot = tl.load(SLOT)
    dest = ((b * KV + idx // D - H) * CAP + slot) * D + d
    tl.store(OUT + qi + idx, y, mask=isq)
    tl.store(KC + dest, y, mask=isk)
    tl.store(VC + dest, tl.load(V + ki + idx, mask=isk, other=0), mask=isk)


@triton.jit
def _swiglu(G, U, OUT, N: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(G + i, mask=i < N, other=0).to(tl.float32)
    up = tl.load(U + i, mask=i < N, other=0)
    act = (x / (1.0 + tl.exp(-x))).to(U.dtype.element_ty)
    tl.store(OUT + i, act * up, mask=i < N)


@triton.jit
def _rms(X, W, OUT, EPS: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    i = tl.arange(0, BLOCK)
    x = tl.load(X + row * D + i, mask=i < D, other=0).to(tl.float32)
    weight = tl.load(W + i, mask=i < D, other=0)
    variance = tl.sum(x * x, axis=0) / D
    normalized = (x * tl.rsqrt(variance + EPS)).to(X.dtype.element_ty)
    tl.store(OUT + row * D + i, normalized * weight, mask=i < D)


@triton.jit
def _rms_scale(X, W, MS, OUT, EPS: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr):
    # Preserve PyTorch's reduction tree. Fuse only the post-reduction operations.
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = tl.program_id(1)
    pos = row * D + i
    x = tl.load(X + pos, mask=i < D, other=0).to(tl.float32)
    weight = tl.load(W + i, mask=i < D, other=0)
    variance = tl.load(MS + row)
    normalized = (x * tl.rsqrt(variance + EPS)).to(X.dtype.element_ty)
    tl.store(OUT + pos, normalized * weight, mask=i < D)


_FUNCTIONS = {"rotary": _rotary, "rms": _rms, "rms_scale": _rms_scale, "swiglu": _swiglu}


def source(k):
    if (
        k.op not in _FUNCTIONS
        or k.family != "triton"
        or k.group not in (1, 2, 4, 8)
        or k.vectors not in (64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384)
        or k.mode not in ("float16", "bfloat16", "float32")
        or k.unroll
    ):
        raise LabError("Illegal Triton specialization")
    if k.op == "rms" and k.vectors < k.width:
        raise LabError("RMS tile does not span the hidden dimension")
    return (
        f"# KernelLab {k.op} width={k.width} rows={k.rows} dtype={k.mode}\n"
        f"# BLOCK={k.vectors} num_warps={k.group} enable_fp_fusion=False\n"
        + inspect.getsource(_FUNCTIONS[k.op].fn)
    )


def variants(b, op):
    widths = {
        "rotary": b.dim,
        "swiglu": b.params.intermediate_size,
        "rms": b.params.hidden_size,
        "rms_scale": b.params.hidden_size,
    }
    w = widths[op]
    n = b.heads + b.kv if op == "rotary" else 1
    layouts = [(128, 1), (256, 2), (512, 4), (1024, 4)]
    if op == "rms":
        layouts = [(triton.next_power_of_2(w), warps) for warps in (1, 2, 4, 8)]
    for block, warps in layouts:
        k = Kernel(op, "triton", w, n, warps, b.precision, False, "", block)
        text = source(k)
        yield replace(k, source_hash=hashlib.sha256(text.encode()).hexdigest()), text


class Operation:
    def __init__(self, b, k):
        if k not in [item for item, _ in variants(b, k.op)]:
            raise LabError("Kernel is not valid for this model and runtime")
        self.backend = b
        self.spec = k
        self.compiled = None

    def _launch(self, grid, *args):
        k = self.spec
        self.compiled = _FUNCTIONS[k.op][grid](
            *args, BLOCK=k.vectors, num_warps=k.group, enable_fp_fusion=False
        )

    def __call__(self, *args):
        k = self.spec
        b = self.backend
        if k.op == "rotary":
            q, key, value, cos, sin, slot, keys, values = args
            batch = q.shape[0]
            if not (
                q.shape == (batch, b.heads, b.dim)
                and key.shape == value.shape == (batch, b.kv, b.dim)
                and cos.shape == sin.shape == (batch, 1, b.dim)
                and slot.numel() == 1
                and keys.shape == values.shape == (batch, b.kv, keys.shape[2], b.dim)
                and all(
                    t.is_contiguous() and t.dtype == b.dtype
                    for t in (q, key, value, cos, sin, keys, values)
                )
            ):
                raise LabError("Rotary buffer layout changed")
            out = torch.empty_like(q)
            grid = (triton.cdiv((b.heads + b.kv) * b.dim, k.vectors), batch)
            self._launch(
                grid,
                q,
                key,
                value,
                cos,
                sin,
                slot,
                out,
                keys,
                values,
                b.heads,
                b.kv,
                b.dim,
                keys.shape[2],
            )
            return out
        if k.op == "swiglu":
            gate, up = args
            if (
                gate.shape != up.shape
                or gate.shape[-1] != k.width
                or not (gate.is_contiguous() and up.is_contiguous())
            ):
                raise LabError("SiLU input layout changed")
            out = torch.empty_like(gate)
            self._launch((triton.cdiv(gate.numel(), k.vectors),), gate, up, out, gate.numel())
            return out
        layer, x = args
        if x.shape[-1] != k.width or not x.is_contiguous() or layer.weight.numel() != k.width:
            raise LabError("RMS input layout changed")
        out = torch.empty_like(x)
        if k.op == "rms_scale":
            variance = x.float().square().mean(-1)
            grid = triton.cdiv(k.width, k.vectors), x.numel() // k.width
            self._launch(grid, x, layer.weight, variance, out, layer.variance_epsilon, k.width)
        else:
            self._launch(
                (x.numel() // k.width,), x, layer.weight, out, layer.variance_epsilon, k.width
            )
        return out
