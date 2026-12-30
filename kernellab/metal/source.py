"""Small, bounded Metal source generator. Release files never supply executable code."""

from dataclasses import replace
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

from ..spec import Kernel, LabError


@lru_cache
def _template(family: str):
    return Path(__file__).with_name("kernels").joinpath(family + ".metal").read_text()


def render(k: Kernel) -> str:
    if k.family not in ("q4", "dense", "choose") or k.group not in (64, 128, 256, 512):
        raise LabError("Unsupported GPU implementation")
    if (
        type(k.width) is not int
        or type(k.rows) is not int
        or not (0 < k.width < 2**24 and 0 < k.rows < 2**24 and k.width * k.rows < 2**32)
    ):
        raise LabError("Invalid projection dimensions")
    if k.op not in ("qkv", "out", "up", "down", "head", "choose"):
        raise LabError("Invalid kernel operation")
    if (k.op == "choose") != (k.family == "choose"):
        raise LabError("Kernel family mismatch")
    if type(k.vectors) is not int or k.vectors not in ((1, 2, 4) if k.family == "q4" else (1,)):
        raise LabError("Invalid token tile")
    header = f"// KernelLab {k.op} | {k.rows} x {k.width} | {k.group} threads\n"
    header += f"constexpr uint K = {k.width}u;\n"
    body = _template(k.family)
    if k.family == "q4":
        if k.mode not in ("split", "wide") or k.width % 64 or (k.rows * 8) % k.group:
            raise LabError("Invalid Q4 tile geometry")
        header += f"constexpr uint VECTORS = {k.vectors}u;\nconstexpr uint ROWS = {k.rows}u;\n"
        header += "constexpr bool SPLIT = " + ("true" if k.mode == "split" else "false") + ";\n"
    else:
        vec = {"scalar": 1, "pair": 2, "quad": 4}.get(k.mode)
        if not vec or k.width % vec or k.family == "dense" and k.rows * 32 % k.group:
            raise LabError("Invalid vector geometry")
        header += f"constexpr uint V = {vec}u;\nconstexpr uint WG = {k.group}u;\n"
    if not k.unroll:
        body = body.replace("unroll(full)\nfor (uint base", "unroll(disable)\nfor (uint base")
    return header + body


def source_hash(source: str) -> str:
    return sha256(source.encode()).hexdigest()


def verified_source(k: Kernel) -> str:
    text = render(k)
    if source_hash(text) != k.source_hash:
        raise LabError("The installed Metal template has changed")
    return text


def generate(op: str, family: str, width: int, rows: int, vectors: int = 1):
    if family == "q4":
        groups = (64, 256)
        modes = ("wide", "split")
    elif family == "dense":
        groups = (64, 256)
        modes = ("scalar", "quad")
    else:
        groups = (128, 256, 512)
        modes = ("scalar", "quad")
    for mode in modes:
        for group in groups:
            for unroll in (
                (False, True) if family == "q4" and width >= 2048 else (family == "q4",)
            ):
                k = Kernel(op, family, width, rows, group, mode, unroll, "", vectors)
                try:
                    text = render(k)
                except LabError:
                    continue
                yield replace(k, source_hash=source_hash(text)), text
