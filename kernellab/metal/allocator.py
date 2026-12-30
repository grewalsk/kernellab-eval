"""Scope MLX's process-wide pool of reusable buffers to a single GPU operation."""

from contextlib import contextmanager
from threading import RLock

CACHE_LIMIT_BYTES = 96 * 2**20
_allocator = RLock()


@contextmanager
def bounded_cache(mx):
    """Keep cached buffers bounded across input lengths, including failed calls.

    MLX enforces the recycling limit on the next allocation. Check for excess
    buffers again at the boundary so an idle server doesn't retain the last
    large allocation. A stricter upstream setting always wins. KernelLab
    serializes Metal work and restores the caller's setting even on error.
    """
    with _allocator:
        previous = mx.set_cache_limit(CACHE_LIMIT_BYTES)
        limit = min(CACHE_LIMIT_BYTES, previous)
        try:
            if previous < CACHE_LIMIT_BYTES:
                mx.set_cache_limit(previous)
            yield limit
        finally:
            try:
                if mx.get_cache_memory() > limit:
                    mx.clear_cache()
            finally:
                mx.set_cache_limit(previous)
