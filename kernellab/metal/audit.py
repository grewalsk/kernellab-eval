"""Independent teacher-forced replay. No score work enters the measured interval."""

import hashlib

import mlx.core as mx
from mlx_lm.generate import generation_stream
from mlx_lm.models.cache import make_prompt_cache

from ..spec import LabError


def _digest(x):
    flat = mx.contiguous(x.reshape(-1))
    if not mx.all(mx.isfinite(flat)).item():
        raise LabError("Non-finite vocabulary score")
    return str(flat.dtype), flat.size, hashlib.sha256(memoryview(flat.view(mx.uint8))).digest()


def _reference(model, ids, tokens, normalized):
    # Drive MLX-LM directly, with its ordinary 2,048-token prefill boundary.
    # Each next input is a previously checked reference ID, never a candidate ID.
    state = make_prompt_cache(model)
    for start in range(0, len(ids) - 1, 2048):
        stop = min(start + 2048, len(ids) - 1)
        model(mx.array([ids[start:stop]], mx.uint32), cache=state)
        mx.eval([c.state for c in state])
    expected = []
    token = ids[-1]
    for target in tokens:
        scores = model(mx.array([[token]], mx.uint32), cache=state)[:, -1, :]
        logp = scores - mx.logsumexp(scores, axis=-1, keepdims=True)
        if mx.argmax(logp, axis=-1).item() != target:
            raise LabError("Eager score replay disagrees with reference generation")
        expected.append(_digest(logp if normalized else scores))
        token = target
    return expected


def audit(backend, runner, call, reference):
    normalized = runner.plan.engine == "stock"
    metric = "log_probabilities" if normalized else "raw_logits"
    with mx.stream(generation_stream):
        frames = [
            _reference(backend.model, ids, reply.token_ids, normalized)
            for ids, reply in zip(backend.inputs(call), reference, strict=True)
        ]
    offsets = [0] * len(frames)
    different = 0
    checked = 0

    def record(index, vector):
        nonlocal checked, different
        # Finished rows stay padded in a fixed-width decode batch.
        if offsets[index] >= len(frames[index]):
            return
        expected = frames[index][offsets[index]]
        observed = _digest(vector)
        different += int(expected != observed)
        checked += expected[1]
        offsets[index] += 1

    def inspect(start, scores):
        if normalized:
            record(start, scores)
        else:
            for i in range(scores.shape[0]):
                record(start + i, scores[i])

    got = runner.run(call, inspect=inspect)
    backend.sync()
    if got.answers != reference or offsets != list(map(len, frames)):
        raise LabError("Incomplete or different answers during score replay")
    return {
        "metric": metric,
        "values": checked,
        "frames": sum(offsets),
        "different_frames": different,
    }
