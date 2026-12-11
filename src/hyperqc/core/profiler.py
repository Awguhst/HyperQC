"""Lightweight, thread-safe runtime profiler.

Collects what the performance report and the adaptive cost model need:

* wall-time per named region (optionally attributed to a device),
* host<->device transfer volume and duration,
* scheduler decisions together with the estimates they were based on,
* per-device busy intervals, from which *measured* CPU/GPU overlap is derived
  (the brief explicitly asks to verify concurrency instead of assuming it).

Overhead is two ``perf_counter`` calls and one lock acquisition per region.
"""
from __future__ import annotations

import contextlib
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Iterator, Optional

__all__ = ["Profiler", "get_profiler", "RegionStats"]


@dataclass
class RegionStats:
    count: int = 0
    total: float = 0.0
    min: float = float("inf")
    max: float = 0.0

    def add(self, dt: float) -> None:
        self.count += 1
        self.total += dt
        if dt < self.min:
            self.min = dt
        if dt > self.max:
            self.max = dt

    def as_dict(self) -> dict[str, float]:
        return {"count": self.count, "total_s": self.total,
                "mean_s": self.total / self.count if self.count else 0.0,
                "min_s": self.min if self.count else 0.0, "max_s": self.max}


@dataclass
class _TransferStats:
    count: int = 0
    nbytes: int = 0
    seconds: float = 0.0


def _union_length(intervals: list[tuple[float, float]]) -> float:
    if not intervals:
        return 0.0
    intervals = sorted(intervals)
    total = 0.0
    cur_s, cur_e = intervals[0]
    for s, e in intervals[1:]:
        if s <= cur_e:
            cur_e = max(cur_e, e)
        else:
            total += cur_e - cur_s
            cur_s, cur_e = s, e
    return total + (cur_e - cur_s)


def _intersection_length(a: list[tuple[float, float]], b: list[tuple[float, float]]) -> float:
    """Total time during which at least one interval of ``a`` and one of ``b`` are active."""
    def merged(iv: list[tuple[float, float]]) -> list[tuple[float, float]]:
        out: list[tuple[float, float]] = []
        for s, e in sorted(iv):
            if out and s <= out[-1][1]:
                out[-1] = (out[-1][0], max(out[-1][1], e))
            else:
                out.append((s, e))
        return out

    ma, mb = merged(a), merged(b)
    i = j = 0
    total = 0.0
    while i < len(ma) and j < len(mb):
        lo = max(ma[i][0], mb[j][0])
        hi = min(ma[i][1], mb[j][1])
        if hi > lo:
            total += hi - lo
        if ma[i][1] < mb[j][1]:
            i += 1
        else:
            j += 1
    return total


@dataclass
class Profiler:
    enabled: bool = True
    regions: dict[str, RegionStats] = field(default_factory=dict)
    transfers: dict[str, _TransferStats] = field(default_factory=dict)
    decisions: list[dict[str, Any]] = field(default_factory=list)
    counters: dict[str, float] = field(default_factory=dict)
    fallbacks: list[dict[str, Any]] = field(default_factory=list)
    peak_ram_bytes: int = 0
    peak_vram_bytes: int = 0
    _busy: dict[str, list[tuple[float, float]]] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _t0: float = field(default_factory=time.perf_counter)
    max_decisions: int = 2000
    max_intervals: int = 200_000

    # ------------------------------------------------------------------ regions
    @contextlib.contextmanager
    def region(self, name: str, device: Optional[str] = None,
               sync: bool = False) -> Iterator[None]:
        """Time a block.  ``device`` ("cpu"/"gpu"/"io") attributes the interval
        to a device for the overlap statistics.  ``sync=True`` synchronises the
        current CUDA stream before stopping the clock."""
        if not self.enabled:
            yield
            return
        t0 = time.perf_counter()
        try:
            yield
        finally:
            if sync:
                _sync_current_stream()
            t1 = time.perf_counter()
            with self._lock:
                self.regions.setdefault(name, RegionStats()).add(t1 - t0)
                if device is not None:
                    iv = self._busy.setdefault(device, [])
                    if len(iv) < self.max_intervals:
                        iv.append((t0, t1))

    def add_time(self, name: str, seconds: float, device: Optional[str] = None,
                 start: Optional[float] = None) -> None:
        if not self.enabled:
            return
        with self._lock:
            self.regions.setdefault(name, RegionStats()).add(seconds)
            if device is not None and start is not None:
                iv = self._busy.setdefault(device, [])
                if len(iv) < self.max_intervals:
                    iv.append((start, start + seconds))

    # ---------------------------------------------------------------- transfers
    def record_transfer(self, direction: str, nbytes: int, seconds: float) -> None:
        """``direction`` is ``"h2d"``, ``"d2h"``, ``"disk_read"`` or ``"disk_write"``."""
        if not self.enabled:
            return
        with self._lock:
            st = self.transfers.setdefault(direction, _TransferStats())
            st.count += 1
            st.nbytes += int(nbytes)
            st.seconds += float(seconds)

    # ---------------------------------------------------------------- decisions
    def record_decision(self, op: str, choice: str, **details: Any) -> None:
        if not self.enabled:
            return
        with self._lock:
            if len(self.decisions) < self.max_decisions:
                self.decisions.append({"op": op, "choice": choice,
                                       "t": time.perf_counter() - self._t0, **details})
            key = f"decision:{op}:{choice}"
            self.counters[key] = self.counters.get(key, 0) + 1

    def record_fallback(self, what: str, reason: str, target: str) -> None:
        with self._lock:
            self.fallbacks.append({"what": what, "reason": reason, "target": target})

    def count(self, key: str, value: float = 1.0) -> None:
        if not self.enabled:
            return
        with self._lock:
            self.counters[key] = self.counters.get(key, 0.0) + value

    # ------------------------------------------------------------------- memory
    def sample_memory(self) -> None:
        """Update peak RAM (process RSS) / VRAM high-water marks.

        VRAM is read from the driver (device-wide memory in use), not from
        CuPy's pool: GPU4PySCF installs an allocator that bypasses the pool
        for large blocks, so pool statistics under-report."""
        if not self.enabled:
            return
        try:
            import psutil

            rss = psutil.Process().memory_info().rss
            if rss > self.peak_ram_bytes:
                self.peak_ram_bytes = rss
        except Exception:  # noqa: BLE001
            pass
        try:
            from ..hardware.discovery import cupy_or_none

            cp = cupy_or_none()
            if cp is not None:
                free, total = cp.cuda.Device().mem_info
                used = int(total - free)
                if used > self.peak_vram_bytes:
                    self.peak_vram_bytes = used
        except Exception:  # noqa: BLE001
            pass

    # ------------------------------------------------------------------ results
    def overlap(self) -> dict[str, float]:
        """Measured concurrency between CPU and GPU compute regions."""
        with self._lock:
            cpu = list(self._busy.get("cpu", []))
            gpu = list(self._busy.get("gpu", []))
        cpu_busy = _union_length(cpu)
        gpu_busy = _union_length(gpu)
        both = _intersection_length(cpu, gpu)
        either = cpu_busy + gpu_busy - both
        return {
            "cpu_busy_s": cpu_busy,
            "gpu_busy_s": gpu_busy,
            "both_busy_s": both,
            "either_busy_s": either,
            # 0 = strictly serial, 1 = the shorter device was always overlapped
            "overlap_fraction": both / min(cpu_busy, gpu_busy) if min(cpu_busy, gpu_busy) > 0 else 0.0,
        }

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            regions = {k: v.as_dict() for k, v in sorted(
                self.regions.items(), key=lambda kv: -kv[1].total)}
            transfers = {k: {"count": v.count, "bytes": v.nbytes, "seconds": v.seconds,
                             "gib_per_s": (v.nbytes / 2**30 / v.seconds) if v.seconds > 0 else None}
                         for k, v in self.transfers.items()}
            decisions = list(self.decisions)
            counters = dict(self.counters)
            fallbacks = list(self.fallbacks)
        return {
            "wall_since_reset_s": time.perf_counter() - self._t0,
            "regions": regions,
            "transfers": transfers,
            "overlap": self.overlap(),
            "decisions": decisions,
            "counters": counters,
            "fallbacks": fallbacks,
            "peak_ram_bytes": self.peak_ram_bytes,
            "peak_vram_bytes": self.peak_vram_bytes,
        }

    def reset(self) -> None:
        with self._lock:
            self.regions.clear()
            self.transfers.clear()
            self.decisions.clear()
            self.counters.clear()
            self.fallbacks.clear()
            self._busy.clear()
            self.peak_ram_bytes = 0
            self.peak_vram_bytes = 0
            self._t0 = time.perf_counter()


def _sync_current_stream() -> None:
    try:
        from ..hardware.discovery import cupy_or_none

        cp = cupy_or_none()
        if cp is not None:
            cp.cuda.get_current_stream().synchronize()
    except Exception:  # noqa: BLE001
        pass


_profiler = Profiler()


def get_profiler() -> Profiler:
    """The process-wide profiler instance."""
    return _profiler
