"""One exact-prefix KV snapshot, scoped to one call and one loaded checkpoint."""

import mlx.core as mx
from mlx_lm.models.cache import KVCache, make_prompt_cache

from .layout import keep
from .retarget import SuffixModel, extent


def shared(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def _snapshot(cache, length):
    saved = []
    for src in cache:
        out = KVCache()
        out.keys = mx.contiguous(src.keys[:, :, :length, :])
        out.values = mx.contiguous(src.values[:, :, :length, :])
        out.offset = length
        saved.append(out)
    return saved


class Prefill:
    def __init__(self, model, plan):
        self.model = model
        self.plan = plan
        self.snapshot = None
        self.reused = 0
        self.retargeted = 0
        self.suffix = None

    def remember(self, ids, cache):
        size = len(ids) - 1
        if self.plan.cache == "fresh" or self.snapshot is not None or size < 2:
            return
        if not all(type(c) is KVCache and c.offset >= size for c in cache):
            return
        self.first = ids[:-1]
        self.snapshot = _snapshot(cache, size)
        mx.eval([c.state for c in self.snapshot])

    def restore(self, ids):
        if self.snapshot is None:
            return self.model, make_prompt_cache(self.model), 0
        a, b = len(self.first), len(ids) - 1
        common = min(shared(self.first, ids), b)
        model = self.model
        if self.plan.cache == "aligned":
            n = extent(a, b, common)
            if n:
                if self.suffix is None:
                    self.suffix = SuffixModel(model, b)
                model = self.suffix
                self.retargeted += 1
            else:
                n = keep(a, b, common)
        elif self.plan.cache == "block":
            n = common // self.plan.prefill * self.plan.prefill
        else:
            n = common if common >= 32 else 0
        self.reused += n
        if n:
            return model, _snapshot(self.snapshot, n), n
        return model, make_prompt_cache(model), 0

    def fill(self, ids):
        model, state, start = self.restore(ids)
        for left in range(start, len(ids) - 1, self.plan.prefill):
            right = min(left + self.plan.prefill, len(ids) - 1)
            x = mx.array([ids[left:right]], mx.uint32)
            model(x, cache=state)
            mx.eval([c.state for c in state])
        self.remember(ids, state)
        return state
