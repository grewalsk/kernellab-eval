"""Resolve one CUDA device. Never silently fall back to CPU."""

import platform
from importlib import metadata

from ..spec import LabError


def properties(gpu):
    try:
        import torch
    except (ImportError, OSError):
        raise LabError("Install the cuda extra on an NVIDIA GPU host") from None
    if not torch.cuda.is_available():
        raise LabError("CUDA is unavailable")
    choice = gpu.casefold()
    if choice in ("cuda", "auto", "nvidia"):
        index = torch.cuda.current_device()
    elif choice.startswith("cuda:") and choice[5:].isdigit():
        index = int(choice[5:])
    else:
        matches = [
            i
            for i in range(torch.cuda.device_count())
            if torch.cuda.get_device_name(i).casefold() == choice
        ]
        if len(matches) != 1:
            raise LabError("Select one installed GPU with cuda:N")
        index = matches[0]
    if index >= torch.cuda.device_count():
        raise LabError("Requested CUDA index is unavailable")
    props = torch.cuda.get_device_properties(index)
    return (
        index,
        props.name,
        props.major,
        props.minor,
        props.total_memory,
        props.multi_processor_count,
    )


def describe(gpu):
    index, name, major, minor, memory, sms = properties(gpu)
    import torch

    try:
        versions = {
            p: metadata.version(p)
            for p in ("torch", "triton", "transformers", "tokenizers", "safetensors")
        }
    except metadata.PackageNotFoundError:
        raise LabError("Install all dependencies in the cuda extra") from None
    versions["cuda"] = torch.version.cuda
    try:
        from cuda.bindings import driver

        rc, number = driver.cuDriverGetVersion()
        if int(rc) == 0:
            versions["cuda_driver_api"] = str(number)
    except (ImportError, AttributeError, RuntimeError):
        pass
    return {
        "backend": "cuda",
        "index": index,
        "name": name,
        "architecture": f"sm_{major}{minor}",
        "multiprocessors": sms,
        "memory_bytes": memory,
        "os": platform.platform(),
        "python": platform.python_version(),
        "versions": versions,
    }
