"""Device-residency cache and the store-versus-recompute decision.

:class:`DeviceCache` keeps device copies of host tiles, bounded in bytes, with
LRU eviction and pin counts (a tile in use by a running kernel is never
evicted).  Each entry carries the *version* of the host tile it mirrors, so a
write to the host copy invalidates the device copy (read/write consistency).

:func:`should_store` encodes the "intelligent recomputation versus storage"
rule: keep an intermediate only if re-creating it would cost more than
holding and (if it has to leave the device) moving it.
"""
from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable, Hashable, Optional

from ..errors import HyperQCMemoryError
from .allocator import Reservation, get_memory_manager

__all__ = ["DeviceCache", "should_store"]


@dataclass
class _Entry:
    array: Any
    nbytes: int
    version: int
    pins: int
    reservation: Optional[Reservation]


class DeviceCache:
    def __init__(self, capacity_bytes: Optional[int] = None, name: str = "cache") -> None:
        self.name = name
        self.capacity_bytes = capacity_bytes  # None -> limited by the VRAM budget only
        self._entries: "OrderedDict[Hashable, _Entry]" = OrderedDict()
        self._bytes = 0
        self._lock = threading.RLock()
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.invalidations = 0

    # ------------------------------------------------------------------ lookup
    def get(self, key: Hashable, version: int, loader: Callable[[], Any], nbytes: int,
            pin: bool = False) -> Any:
        """Return the device array for ``key`` (uploading via ``loader`` on a miss).

        Raises :class:`HyperQCMemoryError` if the tile cannot be made to fit
        even after evicting every unpinned entry; the caller then processes
        the tile without caching or on another device.
        """
        with self._lock:
            ent = self._entries.get(key)
            if ent is not None and ent.version == version:
                self._entries.move_to_end(key)
                self.hits += 1
                if pin:
                    ent.pins += 1
                return ent.array
            if ent is not None:
                self._drop(key)
                self.invalidations += 1
            self.misses += 1
            reservation = self._make_room(nbytes)
        try:
            arr = loader()
        except BaseException:
            if reservation is not None:
                reservation.release()
            raise
        with self._lock:
            self._entries[key] = _Entry(arr, nbytes, version, 1 if pin else 0, reservation)
            self._bytes += nbytes
        return arr

    def unpin(self, key: Hashable) -> None:
        with self._lock:
            ent = self._entries.get(key)
            if ent is not None and ent.pins > 0:
                ent.pins -= 1

    def contains(self, key: Hashable, version: int) -> bool:
        with self._lock:
            ent = self._entries.get(key)
            return ent is not None and ent.version == version

    # ---------------------------------------------------------------- eviction
    def _drop(self, key: Hashable) -> None:
        ent = self._entries.pop(key)
        self._bytes -= ent.nbytes
        if ent.reservation is not None:
            ent.reservation.release()

    def _make_room(self, nbytes: int) -> Optional[Reservation]:
        mgr = get_memory_manager()

        def fits() -> bool:
            if self.capacity_bytes is not None and self._bytes + nbytes > self.capacity_bytes:
                return False
            return mgr.can_reserve("vram", nbytes)

        while not fits():
            victim = next((k for k, e in self._entries.items() if e.pins == 0), None)
            if victim is None:
                raise HyperQCMemoryError(
                    f"device cache '{self.name}': cannot place {nbytes / 2**20:.0f} MiB "
                    f"({self._bytes / 2**20:.0f} MiB cached, all pinned or budget exhausted)")
            self._drop(victim)
            self.evictions += 1
        return mgr.reserve("vram", nbytes, f"{self.name} tile")

    def invalidate(self, key: Hashable) -> None:
        with self._lock:
            if key in self._entries:
                self._drop(key)
                self.invalidations += 1

    def clear(self) -> None:
        with self._lock:
            for key in list(self._entries):
                self._drop(key)

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {"entries": len(self._entries), "bytes": self._bytes, "hits": self.hits,
                    "misses": self.misses, "evictions": self.evictions,
                    "invalidations": self.invalidations}


def should_store(recompute_s: float, expected_reuses: float, nbytes: int,
                 tier_available_bytes: int, move_s: float = 0.0) -> bool:
    """Keep an intermediate (True) or recompute it on demand (False)?

    ``recompute_s`` is the measured/estimated cost of producing it once,
    ``move_s`` the cost of each retrieval from where it would be stored
    (0 for same-device storage, a PCIe or disk transfer otherwise).
    """
    if nbytes > tier_available_bytes:
        return False
    if expected_reuses <= 0:
        return False
    return recompute_s * expected_reuses > move_s * expected_reuses + 1e-4
