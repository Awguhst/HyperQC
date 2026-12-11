"""Tiled, tier-aware tensors.

A :class:`TiledTensor` is a dense tensor cut into slabs ("tiles") along its
first axis.  The authoritative copy lives on one *home* tier chosen at
creation (device, host RAM or a memory-mapped file); host/disk-homed tensors
can additionally mirror tiles on the GPU through a bounded
:class:`~hyperqc.memory.cache.DeviceCache`.

This is the object behind "do not transfer complete tensors when only
individual blocks are needed": consumers iterate tiles and ask for each on
the device they are going to run on; the tensor tracks where every tile
currently resides and moves only what is requested.
"""
from __future__ import annotations

import itertools
import threading
import time
from typing import Any, Iterator, Optional, Sequence

import numpy as np

from ..core.profiler import get_profiler
from ..errors import HyperQCMemoryError
from ..hardware.discovery import cupy_or_none
from .allocator import get_memory_manager
from .cache import DeviceCache
from .out_of_core import DiskArray
from .transfers import to_device, to_host

__all__ = ["TiledTensor"]

_ids = itertools.count()


class TiledTensor:
    def __init__(self, shape: Sequence[int], dtype: Any = np.float64, tile_rows: Optional[int] = None,
                 home: str = "auto", name: str = "tensor",
                 device_cache: Optional[DeviceCache] = None) -> None:
        self.shape = tuple(int(s) for s in shape)
        self.dtype = np.dtype(dtype)
        self.name = name
        self.id = next(_ids)
        self.row_bytes = int(np.prod(self.shape[1:], dtype=np.int64)) * self.dtype.itemsize
        self.nbytes = self.row_bytes * self.shape[0]
        mgr = get_memory_manager()
        if home == "auto":
            prefer = ("vram", "ram", "disk") if cupy_or_none() is not None else ("ram", "disk")
            # a tensor may take at most half of the free VRAM as its home: the
            # kernels that consume it need workspace too
            if "vram" in prefer and self.nbytes > 0.5 * mgr.available("vram"):
                prefer = ("ram", "disk")
            home = mgr.choose_tier(self.nbytes, prefer=prefer)
        if home not in ("vram", "ram", "disk"):
            raise ValueError(f"unknown home tier {home!r}")
        self.home = home
        if tile_rows is None:
            # default: tiles of ~64 MiB, at least one row
            tile_rows = max(1, (64 * 2**20) // max(1, self.row_bytes))
        self.tile_rows = max(1, min(int(tile_rows), max(1, self.shape[0])))
        self._versions = [0] * self.n_tiles
        self._lock = threading.RLock()
        self._disk: Optional[DiskArray] = None
        self._reservation = None
        self._host: Any = None
        self._dev: Any = None
        if home == "vram":
            cp = cupy_or_none()
            if cp is None:
                raise HyperQCMemoryError("home='vram' requested without a CUDA device")
            self._reservation = mgr.reserve("vram", self.nbytes, name)
            try:
                self._dev = cp.empty(self.shape, dtype=self.dtype)
            except Exception:
                self._reservation.release()
                raise
        elif home == "ram":
            self._reservation = mgr.reserve("ram", self.nbytes, name)
            self._host = np.empty(self.shape, dtype=self.dtype)
        else:
            self._disk = DiskArray(self.shape, self.dtype, name)
            self._host = self._disk.array
        self._cache = device_cache
        get_profiler().record_decision("tensor_home", home, tensor=name, nbytes=self.nbytes,
                                       tile_rows=self.tile_rows)

    # ------------------------------------------------------------------ layout
    @property
    def n_tiles(self) -> int:
        return (self.shape[0] + self.tile_rows - 1) // self.tile_rows if self.shape[0] else 0

    def tile_range(self, t: int) -> tuple[int, int]:
        lo = t * self.tile_rows
        return lo, min(self.shape[0], lo + self.tile_rows)

    def tiles(self) -> Iterator[tuple[int, int, int]]:
        """Yield ``(tile_index, row_lo, row_hi)``."""
        for t in range(self.n_tiles):
            lo, hi = self.tile_range(t)
            yield t, lo, hi

    def _tile_of(self, lo: int, hi: int) -> int:
        t = lo // self.tile_rows
        if self.tile_range(t) != (lo, hi):
            raise ValueError(f"rows {lo}:{hi} are not a tile of '{self.name}' "
                             f"(tile_rows={self.tile_rows})")
        return t

    # ------------------------------------------------------------------- write
    def write(self, lo: int, hi: int, data: Any) -> None:
        """Store rows ``lo:hi`` (``data`` may be a host or device array)."""
        cp = cupy_or_none()
        is_dev = cp is not None and isinstance(data, cp.ndarray)
        with self._lock:
            if self.home == "vram":
                self._dev[lo:hi] = data if is_dev else to_device(np.asarray(data), self.dtype)
            else:
                t0 = time.perf_counter()
                if is_dev:
                    self._host[lo:hi] = to_host(data.astype(self.dtype, copy=False))
                else:
                    self._host[lo:hi] = data
                if self.home == "disk":
                    get_profiler().record_transfer(
                        "disk_write", (hi - lo) * self.row_bytes, time.perf_counter() - t0)
            # bump versions of every tile the write touches -> stale device copies die
            for t in range(lo // self.tile_rows, (max(hi, lo + 1) - 1) // self.tile_rows + 1):
                self._versions[t] += 1
                if self._cache is not None:
                    self._cache.invalidate((self.id, t))

    # -------------------------------------------------------------------- read
    def host(self, lo: int, hi: int) -> np.ndarray:
        """Rows ``lo:hi`` as a host array (a view for RAM/disk homes)."""
        if self.home == "vram":
            return to_host(self._dev[lo:hi])
        if self.home == "disk":
            t0 = time.perf_counter()
            out = np.array(self._host[lo:hi])
            get_profiler().record_transfer("disk_read", out.nbytes, time.perf_counter() - t0)
            return out
        return self._host[lo:hi]

    def device(self, lo: int, hi: int, cache: bool = True) -> Any:
        """Rows ``lo:hi`` as a device array.

        For host/disk homes the tile is uploaded; with ``cache=True`` and a
        device cache attached it stays resident (LRU) for later reuse.
        """
        if self.home == "vram":
            return self._dev[lo:hi]
        if self._cache is not None and cache:
            t = self._tile_of(lo, hi)
            nbytes = (hi - lo) * self.row_bytes
            try:
                return self._cache.get((self.id, t), self._versions[t],
                                       lambda: to_device(self.host(lo, hi)), nbytes)
            except HyperQCMemoryError:
                pass  # fall through: transient, uncached upload
        return to_device(self.host(lo, hi))

    def residency(self, t: int) -> set[str]:
        """Tiers on which tile ``t`` currently has a valid copy."""
        tiers = {self.home}
        if self._cache is not None and self._cache.contains((self.id, t), self._versions[t]):
            tiers.add("vram")
        return tiers

    def to_numpy(self) -> np.ndarray:
        if self.home == "vram":
            return to_host(self._dev)
        return np.array(self._host)

    # ----------------------------------------------------------------- cleanup
    def close(self) -> None:
        with self._lock:
            if self._cache is not None:
                for t in range(self.n_tiles):
                    self._cache.invalidate((self.id, t))
            self._dev = None
            self._host = None
            if self._disk is not None:
                self._disk.close()
                self._disk = None
            if self._reservation is not None:
                self._reservation.release()
                self._reservation = None

    def __enter__(self) -> "TiledTensor":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __del__(self) -> None:  # best effort; close() is the supported path
        try:
            self.close()
        except Exception:  # noqa: BLE001
            pass
