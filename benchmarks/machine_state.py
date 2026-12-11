"""Power state, suspend detection and a CPU speed probe for the benchmark tooling.

A laptop that runs on battery, or that sleeps in the middle of a case, produces timings that
say nothing about the code: while this project was measured, an unplugged charger made
sustained CCSD runs 30-50 % slower and a standby period sat inside one case.  Every record
therefore carries the evidence (``record["machine"]``), and ``run_suite.py`` does not measure
on battery unless it is told to.

Nothing here needs HyperQC or PySCF; a desktop without ``/sys/class/power_supply`` simply
reports ``None`` for the power fields.
"""
from __future__ import annotations

import glob
import os
import threading
import time
from typing import Any, Optional

__all__ = ["power_state", "on_battery", "cpu_probe", "gpu_probe", "StateWatch", "wait_for_ac"]

_SYS = "/sys/class/power_supply"


def _read(path: str) -> Optional[str]:
    try:
        with open(path, encoding="utf-8") as fh:
            return fh.read().strip()
    except OSError:
        return None


def power_state() -> dict[str, Any]:
    """``{"ac_online", "battery_status", "battery_percent"}``; ``None`` where unknown."""
    ac: Optional[bool] = None
    status: Optional[str] = None
    percent: Optional[int] = None
    for dev in sorted(glob.glob(os.path.join(_SYS, "*"))):
        kind = (_read(os.path.join(dev, "type")) or "").lower()
        if kind in ("mains", "usb", "usb_pd", "usb_c") or os.path.basename(dev).upper().startswith("AC"):
            online = _read(os.path.join(dev, "online"))
            if online is not None:
                ac = bool(ac) or online == "1"
        elif kind == "battery" or os.path.basename(dev).upper().startswith("BAT"):
            status = _read(os.path.join(dev, "status")) or status
            cap = _read(os.path.join(dev, "capacity"))
            if cap is not None and cap.isdigit():
                percent = int(cap)
    if ac is None and status is not None:          # no mains entry: infer from the battery
        ac = status.lower() != "discharging"
    return {"ac_online": ac, "battery_status": status, "battery_percent": percent}


def on_battery(state: Optional[dict[str, Any]] = None) -> bool:
    """True only when the machine is known to run on battery."""
    state = power_state() if state is None else state
    return state.get("ac_online") is False


def cpu_probe(threads: Optional[int] = None, loops: int = 80, size: int = 100_000,
              repeats: int = 3) -> float:
    """Throughput of a fixed all-core workload, in million ``sin`` evaluations per second.

    Independent of the BLAS configuration under test (NumPy's elementwise loops, one Python
    thread per hardware thread, arrays that stay in the L2 cache), so the number is comparable
    between engines and environment variants.  The best of ``repeats`` passes is returned (the
    first pass after an idle period still sees the clock ramping up).  It takes about half a
    second and is meant for one purpose: to show whether the machine ran at the same speed
    for every case.
    """
    import numpy as np

    n_thr = threads or os.cpu_count() or 1

    def one_pass() -> float:
        start = threading.Barrier(n_thr + 1)
        done: list[float] = []

        def work() -> None:
            x = np.linspace(0.0, 100.0, size)
            y = np.empty_like(x)
            start.wait()
            for _ in range(loops):
                np.sin(x, out=y)
            done.append(time.perf_counter())

        pool = [threading.Thread(target=work, daemon=True) for _ in range(n_thr)]
        for t in pool:
            t.start()
        start.wait()
        t0 = time.perf_counter()
        for t in pool:
            t.join()
        return n_thr * loops * size / (max(done) - t0) / 1e6

    return max(one_pass() for _ in range(max(1, repeats)))


def gpu_probe(repeats: int = 5) -> Optional[dict[str, float]]:
    """GEMM throughput of the first CUDA device, ``{"sgemm_gflops", "dgemm_gflops"}``.

    The counterpart of :func:`cpu_probe` for the graphics card: a laptop may cap the power
    of its GPU without touching the CPU (low battery while charging, a "quiet" profile), and
    the CPU probe cannot see that.  Returns ``None`` without CuPy or a device.

    Call it in a process of its own (``python machine_state.py --gpu-probe`` prints the
    result as JSON; ``run_suite.py`` does that before every case): creating a CUDA context
    adds several hundred megabytes of resident memory, which would change the block sizes
    PySCF chooses in the case that follows.
    """
    try:
        import cupy as cp

        out: dict[str, float] = {}
        for key, dtype, n in (("sgemm_gflops", cp.float32, 4096), ("dgemm_gflops", cp.float64, 2048)):
            a = cp.random.random((n, n), dtype=dtype)
            stream = cp.cuda.get_current_stream()
            (a @ a).sum().item()                       # library start-up is not what is probed
            best = 0.0
            for _ in range(max(1, repeats)):
                t0 = time.perf_counter()
                c = a @ a
                stream.synchronize()
                best = max(best, 2.0 * n ** 3 / (time.perf_counter() - t0) / 1e9)
                del c
            out[key] = best
        return out
    except Exception:  # noqa: BLE001 - no CuPy, no device, no memory: no probe
        return None


class StateWatch:
    """Samples the power state while a case runs and adds up suspended time.

    A suspended machine (standby, a paused virtual machine) does not advance the monotonic
    clock that the timings use, but the wall clock jumps when it resumes; the difference is
    the time the case spent asleep.  The timings themselves are then not inflated, but
    whatever follows a resume (cold caches, a changed power source) is not a normal run.
    """

    def __init__(self, interval_s: float = 2.0) -> None:
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.samples = 0
        self.battery_samples = 0
        self.suspended_s = 0.0

    def start(self) -> "StateWatch":
        self._thread = threading.Thread(target=self._run, name="benchmark-state-watch",
                                        daemon=True)
        self._thread.start()
        return self

    def _run(self) -> None:
        wall, mono = time.time(), time.monotonic()
        while True:
            stopped = self._stop.wait(self.interval_s)
            wall2, mono2 = time.time(), time.monotonic()
            gap = (wall2 - wall) - (mono2 - mono)
            if gap > 1.0:
                self.suspended_s += gap
            wall, mono = wall2, mono2
            self.samples += 1
            if on_battery():
                self.battery_samples += 1
            if stopped:
                return

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=10)
        frac = self.battery_samples / self.samples if self.samples else 0.0
        return {"power_samples": self.samples, "on_battery_fraction": frac,
                "suspended_s": round(self.suspended_s, 1)}


def wait_for_ac(timeout_s: float, poll_s: float = 30.0, log: Any = print) -> float:
    """Block while the machine runs on battery; returns the seconds waited.

    Raises ``TimeoutError`` when mains power does not return within ``timeout_s``."""
    t0 = time.monotonic()
    announced = False
    while on_battery():
        waited = time.monotonic() - t0
        if waited >= timeout_s:
            raise TimeoutError(f"still on battery after {waited / 60:.0f} min")
        if not announced:
            log("    on battery: waiting for mains power (timings on battery are not "
                "comparable; --allow-battery overrides)")
            announced = True
        time.sleep(poll_s)
    waited = time.monotonic() - t0
    if announced:
        log(f"    mains power is back after {waited / 60:.1f} min; settling for 60 s")
        time.sleep(60.0)
    return waited


if __name__ == "__main__":
    import json
    import sys

    if "--gpu-probe" in sys.argv:
        print(json.dumps(gpu_probe()))
    else:
        print(json.dumps({"power": power_state(), "cpu_probe": cpu_probe()}))
