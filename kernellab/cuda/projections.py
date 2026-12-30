"""Optional decode-only weight packing. The eager model stays intact."""

import torch

from ..spec import LabError


def parameters(linears):
    biases = [module.bias for module in linears]
    bias = None
    if any(v is not None for v in biases):
        if not all(v is not None for v in biases):
            raise LabError("Mixed projection biases")
        bias = torch.cat(biases)
    return torch.cat([m.weight for m in linears], dim=0), bias


class Packed:
    """Combine independent reads of the same hidden state. Never alias the original weights."""

    @torch.inference_mode()
    def __init__(self, backend, mode):
        if mode not in ("qkv", "all"):
            raise LabError("Unsupported packing mode")
        groups = []
        for layer in backend.model.model.layers:
            a = layer.self_attn
            groups.append((a.q_proj, a.k_proj, a.v_proj))
        if mode == "all":
            for layer in backend.model.model.layers:
                groups.append((layer.mlp.gate_proj, layer.mlp.up_proj))
        extra = sum(
            p.numel() * p.element_size()
            for group in groups
            for m in group
            for p in m.parameters()
        )
        limit = backend.settings.max_peak_mib
        if limit and torch.cuda.memory_allocated(backend.device) + extra > limit * 2**20:
            raise LabError("Projection packing exceeds the memory limit")
        free, _ = torch.cuda.mem_get_info(backend.device)
        if extra > free:
            raise LabError("Insufficient GPU memory for packed weights")
        count = len(backend.model.model.layers)
        self.qkv = [parameters(g) for g in groups[:count]]
        self.mlp = [parameters(g) for g in groups[count:]]
