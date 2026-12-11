"""Host buffer pool (allocation reuse) and device-pool statistics.

Repeatedly allocating multi-hundred-megabyte NumPy arrays inside an iteration
loop costs page faults on first touch (the kernel zero-fills every page) and
defeats transparent huge pages.  :class:`HostBufferPool` keeps a bounded set
of released buffers, bucketed by rounded size, and hands them out again.
"""
from __future__ import annotations

import threading
from collections import OrderedDict
from typing import Any, Optional, Sequence

import numpy as np

from ..hardware.discovery import cupy_or_none

__all__ = ["HostBufferPool", "get_host_pool", "device_pool_stats"]


def _bucket(nbytes: int) -> int:
    """Round up to 1/4-octave size classes (at most ~19 % internal waste)."""
    if nbytes <= 4096:
        return 4096
    exp = nbytes.bit_length() - 1
    base = 1 << exp
    step = base >> 2
    return base + ((nbytes - base + step - 1) // step) * step


class HostBufferPool:
    def __init__(self, capacity_bytes: int = 512 * 2**20) -> None:
        self.capacity_bytes = int(capacity_bytes)
        self._free: "OrderedDict[int, list[np.ndarray]]" = OrderedDict()
        self._cached_bytes = 0
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def acquire(self, shape: Sequence[int], dtype: Any = np.float64) -> np.ndarray:
        """Return an *uninitialised* array of the requested shape."""
        dtype = np.dtype(dtype)
        shape = tuple(int(s) for s in shape)
        nbytes = int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
        size = _bucket(max(nbytes, 1))
        with self._lock:
            bucket = self._free.get(size)
            if bucket:
                raw = bucket.pop()
                if not bucket:
                    del self._free[size]
                self._cached_bytes -= size
                self.hits += 1
            else:
                raw = None
                self.misses += 1
        if raw is None:
            raw = np.empty(size, dtype=np.uint8)
        return raw[:nbytes].view(dtype).reshape(shape)

    def release(self, arr: Optional[np.ndarray]) -> None:
        """Give a buffer obtained from :meth:`acquire` back to the pool."""
        if arr is None:
            return
        raw = arr
        while isinstance(raw.base, np.ndarray):
            raw = raw.base
        if raw.dtype != np.uint8 or raw.ndim != 1:
            return  # not one of ours
        size = raw.nbytes
        with self._lock:
            if size > self.capacity_bytes:
                return
            self._free.setdefault(size, []).append(raw)
            self._free.move_to_end(size)
            self._cached_bytes += size
            while self._cached_bytes > self.capacity_bytes and self._free:
                old_size, bucket = next(iter(self._free.items()))
                bucket.pop()
                if not bucket:
                    del self._free[old_size]
                self._cached_bytes -= old_size
                self.evictions += 1

    def clear(self) -> None:
        with self._lock:
            self._free.clear()
            self._cached_bytes = 0

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {"cached_bytes": self._cached_bytes, "capacity_bytes": self.capacity_bytes,
                    "hits": self.hits, "misses": self.misses, "evictions": self.evictions}


_host_pool: Optional[HostBufferPool] = None
_lock = threading.Lock()


def get_host_pool() -> HostBufferPool:
    global _host_pool
    with _lock:
        if _host_pool is None:
            from .allocator import get_memory_manager

            # cache at most 1/8 of the RAM budget in released buffers
            _host_pool = HostBufferPool(capacity_bytes=max(
                64 * 2**20, get_memory_manager().budget("ram") // 8))
        return _host_pool


def device_pool_stats() -> dict[str, int]:
    """Statistics of CuPy's device memory pool (the GPU-side allocation reuse)."""
    cp = cupy_or_none()
    if cp is None:
        return {}
    pool = cp.get_default_memory_pool()
    free, total = cp.cuda.Device().mem_info
    return {"pool_used_bytes": int(pool.used_bytes()), "pool_cached_bytes": int(pool.free_bytes()),
            "pool_total_bytes": int(pool.total_bytes()), "pool_limit_bytes": int(pool.get_limit()),
            "device_free_bytes": int(free), "device_total_bytes": int(total)}
