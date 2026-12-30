"""Predict the reduction partitions for the pinned MLX v0.33.0, Qwen2.5 and M1 Pro.

This is a scheduling heuristic. Equality must also be measured. See MLX-LICENSE and
mlx/backend/metal/quantized.cpp functions get_qmv_batch_limit and qmm_splitk.
"""

# Columns in Qwen's Q/O, KV, gate/up, and down matrices, in that order.
MATRICES = ((896, 896), (896, 128), (896, 4864), (4864, 896))


def partitions(rows, inputs, outputs):
    if rows < (14 if max(inputs, outputs) <= 2048 else 7):
        return 0
    blocks = ((rows + 31) // 32) * ((outputs + 31) // 32)
    parts = min(inputs // 64, max(1, 512 // blocks))
    while parts > 1 and inputs % (parts * 64):
        parts -= 1
    return parts


def signature(rows):
    return tuple(partitions(rows, ci, co) for ci, co in MATRICES)


def keep(old, new, common):
    """Inputs count prefill positions, always excluding the final prompt token."""
    if not 64 <= min(old, new) or max(old, new) > 2048:
        return 0
    target = signature(new)
    if signature(old) != target:
        return 0
    for extent in range(min(common, old, new - 1) // 32 * 32, 0, -32):
        if signature(new - extent) == target:
            return extent
    return 0
