"""Power state, suspend detection, speed probes and the load of a WSL2 host for the
benchmark tooling.

A laptop that runs on battery, or that sleeps in the middle of a case, produces timings that
say nothing about the code: while this project was measured, an unplugged charger made
sustained CCSD runs 30-50 % slower and a standby period sat inside one case.  Every record
therefore carries the evidence (``record["machine"]``), and ``run_suite.py`` does not measure
on battery unless it is told to.  The same holds for other programs on the machine; under
WSL2 they run on the Windows host, where only ``scripts/host_load.ps1`` can see them.

Nothing here needs HyperQC or PySCF; a desktop without ``/sys/class/power_supply`` simply
reports ``None`` for the power fields.
"""
from __future__ import annotations

import glob
import os
import threading
import time
from typing import Any, Optional

__all__ = ["power_state", "on_battery", "cpu_probe", "gpu_probe", "StateWatch", "wait_for_ac",
           "read_host_load", "host_load_during", "host_quiet", "wait_for_quiet_host",
           "host_load_record"]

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


# ------------------------------------------------------------------ load of the host
# Under WSL2 the programs of the Windows host take processor time from the virtual machine
# without appearing in it, so a case cannot measure them.  scripts/host_load.ps1 does, on
# the host, and appends one line per interval to a file:
#     <unix time at the end of the interval> <interval in s> <percent> <busiest processes>
# where <percent> is the share of all logical processors used by the host's programs.
# In the first run of D-083 a browser took 15 to 21 % of the CPUs for an hour and the
# PySCF baselines of two systems ran in that hour, while their HyperQC rows did not.

HostSample = tuple[float, float, float, str]


def read_host_load(path: str) -> list[HostSample]:
    """``(end, seconds, percent, busiest)`` for every sample in a host-load file, oldest
    first; comment lines and lines that do not parse are skipped."""
    out: list[HostSample] = []
    try:
        with open(path, encoding="ascii", errors="replace") as fh:
            for line in fh:
                parts = line.split()
                if len(parts) < 3 or parts[0].startswith("#"):
                    continue
                try:
                    out.append((float(parts[0]), float(parts[1]), float(parts[2]),
                                parts[3] if len(parts) > 3 else ""))
                except ValueError:
                    continue
    except OSError:
        pass
    return out


def host_load_during(samples: list[HostSample], t0: float, t1: float) -> list[HostSample]:
    """The samples whose interval overlaps ``[t0, t1]``."""
    return [s for s in samples if s[0] > t0 and s[0] - s[1] < t1]


def host_quiet(samples: list[HostSample], now: float, limit: float,
               quiet_s: float) -> tuple[bool, str]:
    """Whether every sample of the last ``quiet_s`` seconds stayed below ``limit`` percent,
    with the newest one no older than two intervals; otherwise ``False`` and why not.
    With ``quiet_s <= 0`` only the monitor has to be alive."""
    if not samples:
        return False, "no host-load samples yet (is scripts/host_load.ps1 running?)"
    end, interval, _, _ = samples[-1]
    if now - end > 2 * interval + 30:
        return False, (f"the newest host-load sample is {now - end:.0f} s old "
                       "(is scripts/host_load.ps1 still running?)")
    if quiet_s <= 0:
        return True, ""
    recent = [s for s in samples if s[0] > now - quiet_s]
    loud = [s for s in recent if s[2] >= limit]
    if loud:
        s = loud[-1]
        return False, f"other programs used {s[2]:.1f} % of the CPUs ({s[3] or '?'})"
    if len(recent) < max(1, int(quiet_s // interval) - 1):
        return False, "fewer host-load samples than the quiet period needs"
    return True, ""


def wait_for_quiet_host(path: str, limit: float, quiet_s: float, timeout_s: float,
                        poll_s: float = 15.0, log: Any = print) -> float:
    """Block until :func:`host_quiet` holds for the samples in ``path``; returns the seconds
    waited.  Raises ``TimeoutError`` after ``timeout_s``."""
    t0 = time.monotonic()
    announced = 0.0
    while True:
        ok, why = host_quiet(read_host_load(path), time.time(), limit, quiet_s)
        if ok:
            break
        waited = time.monotonic() - t0
        if waited >= timeout_s:
            raise TimeoutError(f"the host was not quiet for {waited / 60:.0f} min: {why}")
        if not announced or waited - announced >= 1800:
            log(f"    waiting for a quiet host: {why}")
            announced = waited or 1e-9
        time.sleep(poll_s)
    waited = time.monotonic() - t0
    if announced:
        log(f"    the host is quiet after {waited / 60:.1f} min")
    return waited


def host_load_record(path: str, t0: float, t1: float, limit: float,
                     wait_s: float = 75.0, poll_s: float = 5.0) -> Optional[dict[str, Any]]:
    """Summary of the host load while a case ran from ``t0`` to ``t1`` (unix times), for
    ``record["machine"]["host_load"]``.  Waits up to ``wait_s`` for the sample that covers
    ``t1``; ``None`` when no sample overlaps the case."""
    deadline = time.monotonic() + wait_s
    samples = read_host_load(path)
    while (not samples or samples[-1][0] < t1) and time.monotonic() < deadline:
        time.sleep(poll_s)
        samples = read_host_load(path)
    during = host_load_during(samples, t0, t1)
    if not during:
        return None
    busiest = max(during, key=lambda s: s[2])
    return {"samples": len(during), "max_percent": round(busiest[2], 2),
            "mean_percent": round(sum(s[2] for s in during) / len(during), 2),
            "limit_percent": limit, "busiest": busiest[3],
            "complete": samples[-1][0] >= t1, "source": os.path.basename(path)}


if __name__ == "__main__":
    import json
    import sys

    if "--gpu-probe" in sys.argv:
        print(json.dumps(gpu_probe()))
    else:
        print(json.dumps({"power": power_state(), "cpu_probe": cpu_probe()}))
