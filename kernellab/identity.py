"""Portable, content-based identities and a cheap signal for running processes."""

import hashlib
import platform
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path

from .spec import LabError, Settings, Workload, digest


def is_cuda(gpu):
    choice = gpu.casefold()
    if choice.startswith(("cuda", "nvidia", "tesla", "geforce")):
        return True
    return platform.system() != "Darwin" and not choice.startswith(("metal", "apple"))


def device(gpu: str):
    if is_cuda(gpu):
        from .cuda.hardware import describe

        return describe(gpu)
    try:
        import mlx.core as mx

        versions = {
            p: metadata.version(p)
            for p in ("mlx", "mlx-metal", "mlx-lm", "transformers", "tokenizers")
        }
    except (ImportError, OSError, metadata.PackageNotFoundError):
        raise LabError("Install the metal extra on Apple silicon to run inference") from None
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        raise LabError("This installation needs an Apple Metal GPU")
    props = mx.device_info()
    aliases = {
        "auto",
        "metal",
        "metal:0",
        props["device_name"].casefold(),
        props["architecture"].casefold(),
    }
    if gpu.casefold() not in aliases:
        raise LabError(f"GPU selection does not match {props['device_name']}")
    return {
        "backend": "metal",
        "name": props["device_name"],
        "architecture": props["architecture"],
        "memory_bytes": props["memory_size"],
        "working_set_bytes": props["max_recommended_working_set_size"],
        "os": platform.platform(),
        "python": platform.python_version(),
        "versions": versions,
    }


def make_backend(settings):
    if is_cuda(settings.gpu):
        from .cuda.runtime import Nvidia

        return Nvidia(settings)
    from .metal.runtime import Metal

    return Metal(settings)


def digest_file(path: Path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _model_files(root):
    if not root.is_dir():
        raise LabError(
            "Provide a local directory with config.json, tokenizer and safetensors weights"
        )
    # MLX-LM globs for model*.safetensors. Metacharacters in the parent could
    # otherwise expand to checkpoints outside this inventory.
    if any(c in str(root) for c in "*?["):
        raise LabError("Checkpoint paths cannot contain glob patterns")
    files = [
        p
        for p in root.iterdir()
        if p.is_file()
        and not p.name.startswith(".")
        and p.suffix
        in (".json", ".jinja", ".model", ".txt", ".tiktoken", ".safetensors", ".jsonl")
    ]
    files.extend(p for p in (root / "additional_chat_templates").glob("*.jinja") if p.is_file())
    if root / "config.json" not in files or not any(
        p.match("model*.safetensors") for p in files
    ):
        raise LabError("Model requires config.json and model*.safetensors")
    if not any(p.name.startswith("tokenizer.") for p in files):
        raise LabError("Model requires a local tokenizer")
    return sorted(files)


def _code_files():
    package = Path(__file__).parent
    return sorted([*package.rglob("*.py"), *package.rglob("*.metal")])


def code_digest():
    package = Path(__file__).parent
    return digest({str(p.relative_to(package)): digest_file(p) for p in _code_files()})


def _stat(path):
    info = path.stat()
    return (
        str(path),
        info.st_dev,
        info.st_ino,
        info.st_size,
        info.st_mtime_ns,
        info.st_ctime_ns,
    )


def stamp(settings: Settings):
    files = _model_files(Path(settings.model))
    return tuple(_stat(p) for p in [*files, Path(settings.workload)])


@dataclass(frozen=True)
class Inputs:
    settings: Settings
    fingerprint: str
    identity: dict
    workload: Workload
    signal: tuple


def identify(settings: Settings, gpu_info=None) -> Inputs:
    """Hash the actual files at startup and after tuning. Never trust a directory name."""
    root = Path(settings.model)
    signal = stamp(settings)
    raw = Path(settings.workload).read_bytes()
    workload = Workload.parse(raw, require_checks=settings.min_quality is not None)
    gpu_info = gpu_info if gpu_info is not None else device(settings.gpu)
    checkpoint = {str(p.relative_to(root)): digest_file(p) for p in _model_files(root)}
    identity = {
        "model": digest(checkpoint),
        "workload": hashlib.sha256(raw).hexdigest(),
        "runtime": code_digest(),
        "device": gpu_info,
        "policy": settings.policy(),
    }
    if signal != stamp(settings):
        raise LabError("Model or workload changed during fingerprinting")
    return Inputs(settings, digest(identity), identity, workload, signal)


def assert_current(inputs):
    if stamp(inputs.settings) != inputs.signal or code_digest() != inputs.identity["runtime"]:
        raise LabError("Inputs changed during the run, leaving the active release unchanged")
    if device(inputs.settings.gpu) != inputs.identity["device"]:
        raise LabError("GPU or software environment changed during the run")


def live_device(gpu):
    """Check the hardware identity on the serving path without rehashing a model."""
    if is_cuda(gpu):
        from .cuda.hardware import properties

        return properties(gpu)
    try:
        import mlx.core as mx
    except (ImportError, OSError):
        raise LabError("Apple Metal is unavailable") from None
    props = mx.device_info()
    return (
        str(mx.default_device()),
        props.get("device_name"),
        props.get("architecture"),
        props.get("memory_size"),
        props.get("max_recommended_working_set_size"),
    )
