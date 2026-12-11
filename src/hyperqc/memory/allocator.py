"""Hierarchical memory accounting: VRAM > RAM > pinned RAM > disk.

The :class:`MemoryManager` does not allocate anything itself.  It answers one
question -- *"may I place N bytes on tier T right now?"* -- by combining

* the configured budget of the tier (``Capabilities``),
* HyperQC's own outstanding reservations, and
* what the operating system / CUDA driver report as free **at this moment**
  (other processes and PySCF's own buffers are not under our control).

Every large HyperQC allocation is bracketed by a reservation.  A request that
cannot be satisfied raises :class:`HyperQCMemoryError` *before* the allocation
is attempted, so callers can pick a lower tier (tiling, RAM, disk) instead of
running the machine into swap or a CUDA out-of-memory abort.
"""
from __future__ import annotations

import contextlib
import threading
from dataclasses import dataclass
from typing import Iterator, Optional, Sequence

import psutil

from ..config import Config, get_config, on_change
from ..errors import HyperQCMemoryError
from ..hardware.capabilities import capabilities
from ..hardware.discovery import cupy_or_none

__all__ = ["MemoryManager", "Reservation", "get_memory_manager", "TIERS"]

TIERS = ("vram", "ram", "pinned", "disk")


@dataclass
class Reservation:
    tier: str
    nbytes: int
    what: str
    _mgr: "MemoryManager"
    _released: bool = False

    def release(self) -> None:
        if not self._released:
            self._released = True
            self._mgr._release(self)

    def __enter__(self) -> "Reservation":
        return self

    def __exit__(self, *exc: object) -> None:
        self.release()


class MemoryManager:
    def __init__(self, cfg: Optional[Config] = None) -> None:
        self._cfg = cfg
        self._lock = threading.RLock()
        self._reserved = {t: 0 for t in TIERS}
        self._peak = {t: 0 for t in TIERS}
        self._denied = {t: 0 for t in TIERS}

    # -- budgets -----------------------------------------------------------
    def budget(self, tier: str) -> int:
        caps = capabilities(self._cfg)
        return {"vram": caps.vram_budget_bytes, "ram": caps.ram_budget_bytes,
                "pinned": caps.pinned_budget_bytes, "disk": caps.disk_budget_bytes}[tier]

    def reserved(self, tier: str) -> int:
        return self._reserved[tier]

    def physical_free(self, tier: str) -> Optional[int]:
        """What the OS / driver would let us allocate right now (None = unknown)."""
        if tier in ("ram", "pinned"):
            return int(psutil.virtual_memory().available)
        if tier == "vram":
            cp = cupy_or_none()
            if cp is None:
                return 0
            try:
                free, _total = cp.cuda.Device().mem_info
                return int(free + cp.get_default_memory_pool().free_bytes())
            except Exception:  # noqa: BLE001
                return None
        if tier == "disk":
            import shutil

            from ..config import scratch_dir

            try:
                return int(shutil.disk_usage(scratch_dir(self._cfg or get_config())).free)
            except OSError:
                return None
        raise ValueError(f"unknown memory tier {tier!r}")

    def available(self, tier: str) -> int:
        """Bytes HyperQC may still place on ``tier`` (budget *and* physically free)."""
        with self._lock:
            logical = self.budget(tier) - self._reserved[tier]
        phys = self.physical_free(tier)
        if phys is not None:
            # keep a safety margin: never plan to use the last 8 % (min 128 MiB)
            margin = max(int(0.08 * phys), 128 * 2**20) if tier != "disk" else 2**30
            logical = min(logical, phys - margin)
        return max(0, int(logical))

    def pressure(self, tier: str) -> float:
        """0 = idle, 1 = budget exhausted."""
        b = self.budget(tier)
        if b <= 0:
            return 1.0
        return min(1.0, 1.0 - self.available(tier) / b)

    # -- reservations ------------------------------------------------------
    def can_reserve(self, tier: str, nbytes: int) -> bool:
        return int(nbytes) <= self.available(tier)

    def reserve(self, tier: str, nbytes: int, what: str = "") -> Reservation:
        nbytes = int(nbytes)
        with self._lock:
            if nbytes > self.available(tier):
                self._denied[tier] += 1
                raise HyperQCMemoryError(
                    f"cannot reserve {nbytes / 2**20:.1f} MiB of {tier} for {what or 'tensor'}: "
                    f"{self.available(tier) / 2**20:.1f} MiB available "
                    f"(budget {self.budget(tier) / 2**20:.0f} MiB, "
                    f"reserved {self._reserved[tier] / 2**20:.0f} MiB)")
            self._reserved[tier] += nbytes
            self._peak[tier] = max(self._peak[tier], self._reserved[tier])
            return Reservation(tier, nbytes, what, self)

    def try_reserve(self, tier: str, nbytes: int, what: str = "") -> Optional[Reservation]:
        try:
            return self.reserve(tier, nbytes, what)
        except HyperQCMemoryError:
            return None

    def _release(self, res: Reservation) -> None:
        with self._lock:
            self._reserved[res.tier] = max(0, self._reserved[res.tier] - res.nbytes)

    @contextlib.contextmanager
    def reserving(self, tier: str, nbytes: int, what: str = "") -> Iterator[Reservation]:
        res = self.reserve(tier, nbytes, what)
        try:
            yield res
        finally:
            res.release()

    def choose_tier(self, nbytes: int, prefer: Sequence[str] = ("vram", "ram", "disk"),
                    allow_disk: Optional[bool] = None) -> str:
        """First tier in ``prefer`` that can hold ``nbytes``.

        Raises :class:`HyperQCMemoryError` when nothing fits (or only disk
        would and out-of-core execution is disabled).
        """
        cfg = self._cfg or get_config()
        if allow_disk is None:
            allow_disk = cfg.out_of_core
        for tier in prefer:
            if tier == "disk" and not allow_disk:
                continue
            if self.can_reserve(tier, nbytes):
                return tier
        raise HyperQCMemoryError(
            f"a tensor of {nbytes / 2**30:.2f} GiB fits in none of the tiers {tuple(prefer)} "
            f"(out_of_core={'on' if allow_disk else 'off'})")

    def stats(self) -> dict[str, dict[str, int]]:
        with self._lock:
            return {t: {"budget": self.budget(t), "reserved": self._reserved[t],
                        "peak_reserved": self._peak[t], "denied_requests": self._denied[t],
                        "available_now": self.available(t)} for t in TIERS}

    def release_cached_device_memory(self) -> int:
        """Return CuPy pool blocks that are cached but unused to the driver."""
        cp = cupy_or_none()
        if cp is None:
            return 0
        pool = cp.get_default_memory_pool()
        before = pool.total_bytes()
        pool.free_all_blocks()
        try:
            cp.get_default_pinned_memory_pool().free_all_blocks()
        except Exception:  # noqa: BLE001
            pass
        return int(before - pool.total_bytes())


_manager: Optional[MemoryManager] = None
_manager_lock = threading.Lock()


def get_memory_manager() -> MemoryManager:
    global _manager
    with _manager_lock:
        if _manager is None:
            _manager = MemoryManager()
        return _manager


def _reset(_cfg: Config) -> None:
    # Budgets are read through capabilities() on every query, so a
    # configuration change needs no rebuild -- reservations stay valid.
    return None


on_change(_reset)
