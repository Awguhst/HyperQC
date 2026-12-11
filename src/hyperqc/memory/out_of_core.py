"""Out-of-core storage: memory-mapped arrays in the scratch directory.

The disk tier is the last resort (measured ~0.3 GiB/s on the reference
machine versus 12 GiB/s over PCIe), so it is only used when a tensor fits
neither the VRAM nor the RAM budget -- and only if ``out_of_core`` is enabled.
Files are created sparse, accounted against the disk budget and removed when
the array is closed or garbage collected.
"""
from __future__ import annotations

import os
import threading
import time
import uuid
import weakref
from typing import Any, Optional, Sequence

import numpy as np

from ..config import get_config, scratch_dir
from ..core.profiler import get_profiler
from .allocator import Reservation, get_memory_manager

__all__ = ["DiskArray", "create_array", "ReadAhead"]


def _cleanup(path: str, reservation: Optional[Reservation]) -> None:
    try:
        os.remove(path)
    except OSError:
        pass
    if reservation is not None:
        reservation.release()


class DiskArray:
    """A NumPy memmap with budget accounting and automatic deletion."""

    def __init__(self, shape: Sequence[int], dtype: Any = np.float64, name: str = "tensor") -> None:
        self.shape = tuple(int(s) for s in shape)
        self.dtype = np.dtype(dtype)
        self.nbytes = int(np.prod(self.shape, dtype=np.int64)) * self.dtype.itemsize
        self._reservation = get_memory_manager().reserve("disk", self.nbytes, name)
        self.path = os.path.join(scratch_dir(), f"hqc_{name}_{os.getpid()}_{uuid.uuid4().hex[:8]}.mmap")
        try:
            self.array: np.memmap = np.memmap(self.path, dtype=self.dtype, mode="w+",
                                              shape=self.shape)
        except Exception:
            self._reservation.release()
            raise
        self._finalizer = weakref.finalize(self, _cleanup, self.path, self._reservation)

    def flush(self) -> None:
        self.array.flush()

    def close(self) -> None:
        arr = getattr(self, "array", None)
        if arr is not None:
            try:
                arr._mmap.close()  # type: ignore[union-attr]
            except Exception:  # noqa: BLE001
                pass
            self.array = None  # type: ignore[assignment]
        self._finalizer()

    def __enter__(self) -> "DiskArray":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def create_array(shape: Sequence[int], dtype: Any = np.float64, name: str = "tensor",
                 prefer: Sequence[str] = ("ram", "disk")) -> tuple[Any, str, Any]:
    """Allocate a host-side array on the first tier that can hold it.

    Returns ``(array, tier, handle)``; ``handle`` must be kept alive (and
    ``.release()``/``.close()``d when done): a :class:`Reservation` for RAM or
    a :class:`DiskArray` for disk.
    """
    dtype = np.dtype(dtype)
    nbytes = int(np.prod(tuple(shape), dtype=np.int64)) * dtype.itemsize
    mgr = get_memory_manager()
    tier = mgr.choose_tier(nbytes, prefer=prefer)
    if tier == "ram":
        res = mgr.reserve("ram", nbytes, name)
        try:
            return np.empty(tuple(shape), dtype=dtype), "ram", res
        except MemoryError:
            res.release()
            if "disk" not in prefer or not get_config().out_of_core:
                raise
    disk = DiskArray(shape, dtype, name)
    get_profiler().record_decision("storage", "disk", tensor=name, nbytes=nbytes)
    return disk.array, "disk", disk


class ReadAhead:
    """Background reader that keeps the next slab of a memmap warm.

    ``advise(lo, hi)`` asks the kernel to start reading rows ``lo:hi`` (via
    ``posix_fadvise(WILLNEED)`` when available) so that a later synchronous
    read finds the pages in the page cache.  It never blocks the caller.
    """

    def __init__(self, disk: DiskArray) -> None:
        self._disk = disk
        self._row_bytes = disk.nbytes // max(1, disk.shape[0])
        self._fd: Optional[int] = None
        self._lock = threading.Lock()
        if hasattr(os, "posix_fadvise"):
            try:
                self._fd = os.open(disk.path, os.O_RDONLY)
            except OSError:
                self._fd = None

    def advise(self, lo: int, hi: int) -> None:
        if self._fd is None or hi <= lo:
            return
        with self._lock:
            try:
                os.posix_fadvise(self._fd, lo * self._row_bytes, (hi - lo) * self._row_bytes,
                                 os.POSIX_FADV_WILLNEED)
            except OSError:
                pass

    def read(self, lo: int, hi: int, out: Optional[np.ndarray] = None) -> np.ndarray:
        """Synchronous, accounted read of rows ``lo:hi`` into host memory."""
        t0 = time.perf_counter()
        src = self._disk.array[lo:hi]
        if out is None:
            out = np.array(src)
        else:
            np.copyto(out, src)
        get_profiler().record_transfer("disk_read", out.nbytes, time.perf_counter() - t0)
        return out

    def close(self) -> None:
        if self._fd is not None:
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = None
