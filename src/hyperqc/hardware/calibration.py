"""Measured hardware calibration.

Nothing in HyperQC's cost model is a hard-coded assumption about "GPUs being
fast": every rate used for scheduling comes from the micro-benchmarks in this
module, run on the actual machine and cached per hardware fingerprint.

Measured quantities
-------------------
* GEMM throughput (GFLOP/s) on CPU and GPU, float64 and float32, vs. size
* optional TF32 (Tensor Core) GEMM throughput *and its measured error*
* symmetric eigensolver and Cholesky time vs. size, CPU and GPU
* host->device / device->host bandwidth + latency, pageable and pinned
* host and device memory-copy bandwidth
* GPU kernel-launch and synchronisation overhead
* CPU+GPU *concurrent* GEMM throughput (does running both actually add up?)
* sequential disk throughput of the scratch directory (bounded size)

All measurements are bounded in time and memory; ``quick=True`` finishes in a
few seconds and is what gets run implicitly on first use.
"""
from __future__ import annotations

import dataclasses
import datetime as _dt
import json
import math
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np

from .capabilities import capabilities
from .discovery import cupy_or_none, detect, machine_fingerprint
from .topology import limit_threads, thread_budget

__all__ = ["Calibration", "run_calibration", "load_calibration", "calibration_path",
           "set_calibration", "gpu_wait"]

SCHEMA_VERSION = 4


# --------------------------------------------------------------------------
# data model
# --------------------------------------------------------------------------
@dataclass
class Calibration:
    schema: int = SCHEMA_VERSION
    fingerprint: str = ""
    created: str = ""
    quick: bool = True
    cpu_threads: int = 1
    #: "cpu:float64" -> [[n, gflops], ...] (square n x n x n GEMM, ascending n)
    gemm: dict[str, list[list[float]]] = field(default_factory=dict)
    #: "cpu:float64" -> [[n, seconds], ...]
    eigh: dict[str, list[list[float]]] = field(default_factory=dict)
    cholesky: dict[str, list[list[float]]] = field(default_factory=dict)
    #: "h2d:pinned" -> {"gib_per_s": .., "latency_s": ..}
    transfer: dict[str, dict[str, float]] = field(default_factory=dict)
    host_memcpy_gib_per_s: Optional[float] = None
    gpu_memcpy_gib_per_s: Optional[float] = None
    gpu_launch_overhead_s: Optional[float] = None
    gpu_sync_overhead_s: Optional[float] = None
    #: concurrent CPU+GPU GEMM experiment (see :func:`_measure_concurrent`)
    concurrent: dict[str, float] = field(default_factory=dict)
    tf32: dict[str, float] = field(default_factory=dict)
    disk: dict[str, float] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    # -- interpolation helpers ------------------------------------------------
    def gemm_gflops(self, device: str, dtype: Any, n_eff: float) -> Optional[float]:
        """Interpolated GEMM rate for an effective cube-root dimension."""
        key = f"{device}:{np.dtype(dtype).name}"
        table = self.gemm.get(key)
        if not table:
            return None
        return _interp_loglog(table, n_eff)

    def dense_time(self, kind: str, device: str, dtype: Any, n: float) -> Optional[float]:
        """Interpolated time of an O(n^3) factorisation (``kind`` = eigh/cholesky)."""
        table = getattr(self, kind).get(f"{device}:{np.dtype(dtype).name}")
        if not table:
            return None
        return _interp_loglog(table, n, extrapolate_power=3.0)

    def transfer_time(self, direction: str, nbytes: float, pinned: bool) -> Optional[float]:
        entry = self.transfer.get(f"{direction}:{'pinned' if pinned else 'pageable'}")
        if not entry:
            return None
        return entry["latency_s"] + nbytes / (entry["gib_per_s"] * 2**30)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Calibration":
        names = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in names})

    def summary(self) -> dict[str, Any]:
        """Headline numbers (largest measured size of each table)."""
        out: dict[str, Any] = {}
        for key, table in self.gemm.items():
            out[f"gemm_gflops[{key}]"] = round(max(r for _, r in table), 1)
        for key, entry in self.transfer.items():
            out[f"transfer_gib_per_s[{key}]"] = round(entry["gib_per_s"], 2)
        out["host_memcpy_gib_per_s"] = self.host_memcpy_gib_per_s
        out["gpu_memcpy_gib_per_s"] = self.gpu_memcpy_gib_per_s
        out["gpu_launch_overhead_us"] = (self.gpu_launch_overhead_s or 0) * 1e6 or None
        out.update({f"concurrent.{k}": v for k, v in self.concurrent.items()})
        return out


def _interp_loglog(table: list[list[float]], x: float,
                   extrapolate_power: Optional[float] = None) -> float:
    """Piecewise log-log interpolation.

    Rates (``extrapolate_power=None``) are clamped to the end values outside
    the measured range; times are extrapolated with the given power law.
    """
    xs = [float(r[0]) for r in table]
    ys = [max(float(r[1]), 1e-30) for r in table]
    if x <= xs[0]:
        if extrapolate_power is None:
            # below the smallest measured size the *rate* keeps falling because
            # fixed overheads dominate: scale with the slope of the first segment
            if len(xs) > 1 and ys[1] > ys[0]:
                slope = math.log(ys[1] / ys[0]) / math.log(xs[1] / xs[0])
                return ys[0] * (x / xs[0]) ** min(slope, 3.0)
            return ys[0]
        # times: never extrapolate below the smallest measurement's overhead floor
        return ys[0] * max((x / xs[0]) ** extrapolate_power, 0.05)
    if x >= xs[-1]:
        if extrapolate_power is None:
            return ys[-1]
        return ys[-1] * (x / xs[-1]) ** extrapolate_power
    for i in range(len(xs) - 1):
        if xs[i] <= x <= xs[i + 1]:
            t = math.log(x / xs[i]) / math.log(xs[i + 1] / xs[i])
            return math.exp(math.log(ys[i]) * (1 - t) + math.log(ys[i + 1]) * t)
    return ys[-1]


# --------------------------------------------------------------------------
# timing primitives
# --------------------------------------------------------------------------
def _best_time(fn: Callable[[], None], min_total: float = 0.3, max_reps: int = 5000,
               sync: Optional[Callable[[], None]] = None) -> float:
    """*Sustained* mean wall time of ``fn`` (the name is historical).

    The first call is a warm-up; afterwards ``fn`` is repeated back-to-back
    for at least ``min_total`` seconds (and at least twice) and the mean is
    returned.  A best-of-N estimator is wrong for this purpose on laptops:
    both the CPU (turbo decay) and the GPU (it idles in a low-power state and
    needs tens of milliseconds of load to clock up) deliver burst figures that
    are not representative.  A 0.15 s best-of-N run mis-reported float64 GEMM
    at n=512 on the reference RTX 3050 by a factor of ten (9 instead of
    105 GFLOP/s).
    """
    fn()
    if sync:
        sync()
    t0 = time.perf_counter()
    reps = 0
    while True:
        fn()
        if sync:
            sync()
        reps += 1
        elapsed = time.perf_counter() - t0
        if (elapsed >= min_total and reps >= 2) or reps >= max_reps:
            return elapsed / reps


def _gpu_warm_up(cp: Any, seconds: float = 0.4) -> None:
    """Load the GPU long enough to leave its idle power state."""
    a = cp.random.standard_normal((1024, 1024), dtype=np.float32)
    c = cp.empty_like(a)
    stream = cp.cuda.get_current_stream()
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        cp.matmul(a, a, out=c)
        stream.synchronize()


def gpu_wait(stream: Any, expected_s: float = 0.0) -> None:
    """Wait for a CUDA stream **without spinning**.

    ``stream.synchronize()`` busy-waits on a full hardware thread.  On the
    reference machine that cost the concurrently running 4-thread CPU GEMM
    about 40 % of its throughput (99 -> 59 GFLOP/s); polling
    ``cudaStreamQuery`` with short sleeps kept the CPU at 99-105 GFLOP/s while
    the GPU lost only ~5 %.  ``expected_s`` lets the caller sleep through most
    of a kernel whose duration is predictable.
    """
    if expected_s > 2e-3:
        time.sleep(0.8 * expected_s)
    delay = 5e-5
    while not stream.done:
        time.sleep(delay)
        if delay < 1e-3:
            delay *= 1.5


def _gpu_sync(cp: Any) -> Callable[[], None]:
    return lambda: cp.cuda.get_current_stream().synchronize()


# --------------------------------------------------------------------------
# individual measurements
# --------------------------------------------------------------------------
def _measure_gemm_cpu(sizes: list[int], dtype: Any, threads: int) -> list[list[float]]:
    rng = np.random.default_rng(1234)
    out = []
    with limit_threads(threads):
        for n in sizes:
            a = rng.standard_normal((n, n)).astype(dtype)
            b = rng.standard_normal((n, n)).astype(dtype)
            c = np.empty((n, n), dtype=dtype)
            dt = _best_time(lambda: np.matmul(a, b, out=c))
            out.append([n, 2.0 * n**3 / dt / 1e9])
    return out


def _measure_gemm_gpu(cp: Any, sizes: list[int], dtype: Any) -> list[list[float]]:
    out = []
    sync = _gpu_sync(cp)
    for n in sizes:
        try:
            a = cp.random.standard_normal((n, n), dtype=np.float64).astype(dtype)
            b = cp.random.standard_normal((n, n), dtype=np.float64).astype(dtype)
            c = cp.empty((n, n), dtype=dtype)
            dt = _best_time(lambda: cp.matmul(a, b, out=c), sync=sync)
        except cp.cuda.memory.OutOfMemoryError:
            break
        out.append([n, 2.0 * n**3 / dt / 1e9])
        del a, b, c
    return out


def _measure_dense_cpu(kind: str, sizes: list[int], dtype: Any, threads: int) -> list[list[float]]:
    import scipy.linalg as sla

    rng = np.random.default_rng(99)
    out = []
    with limit_threads(threads):
        for n in sizes:
            m = rng.standard_normal((n, n))
            a = (m @ m.T / n + np.eye(n)).astype(dtype)
            if kind == "eigh":
                fn = lambda: sla.eigh(a, check_finite=False)  # noqa: E731
            else:
                fn = lambda: sla.cholesky(a, lower=True, check_finite=False)  # noqa: E731
            out.append([n, _best_time(fn, min_total=0.2)])
    return out


def _measure_dense_gpu(cp: Any, kind: str, sizes: list[int], dtype: Any) -> list[list[float]]:
    out = []
    sync = _gpu_sync(cp)
    for n in sizes:
        try:
            m = cp.random.standard_normal((n, n), dtype=np.float64)
            a = (m @ m.T / n + cp.eye(n)).astype(dtype)
            del m
            if kind == "eigh":
                fn = lambda: cp.linalg.eigh(a)  # noqa: E731
            else:
                fn = lambda: cp.linalg.cholesky(a)  # noqa: E731
            out.append([n, _best_time(fn, min_total=0.2, sync=sync)])
        except cp.cuda.memory.OutOfMemoryError:
            break
    return out


def _fit_transfer(points: list[tuple[int, float]]) -> dict[str, float]:
    """Fit ``t = latency + bytes / bandwidth`` through smallest/largest point."""
    points = sorted(points)
    (b0, t0), (b1, t1) = points[0], points[-1]
    bw = (b1 - b0) / max(t1 - t0, 1e-9)
    latency = max(t0 - b0 / bw, 0.0)
    return {"gib_per_s": bw / 2**30, "latency_s": latency,
            "points": [[int(b), float(t)] for b, t in points]}  # type: ignore[dict-item]


def _measure_transfers(cp: Any, sizes: list[int]) -> dict[str, dict[str, float]]:
    import cupyx

    sync = _gpu_sync(cp)
    res: dict[str, list[tuple[int, float]]] = {
        "h2d:pageable": [], "h2d:pinned": [], "d2h:pageable": [], "d2h:pinned": []}
    for nbytes in sizes:
        n = nbytes // 8
        host = np.random.default_rng(0).random(n)
        pinned = cupyx.empty_pinned((n,), dtype=np.float64)
        pinned[:] = host
        dev = cp.empty((n,), dtype=np.float64)
        res["h2d:pageable"].append((nbytes, _best_time(lambda: dev.set(host), sync=sync,
                                                       min_total=0.1)))
        res["h2d:pinned"].append((nbytes, _best_time(lambda: dev.set(pinned), sync=sync,
                                                     min_total=0.1)))
        out = np.empty_like(host)
        res["d2h:pageable"].append((nbytes, _best_time(lambda: dev.get(out=out), sync=sync,
                                                       min_total=0.1)))
        res["d2h:pinned"].append((nbytes, _best_time(lambda: dev.get(out=pinned), sync=sync,
                                                     min_total=0.1)))
        del dev, pinned
    return {k: _fit_transfer(v) for k, v in res.items()}


def _measure_host_memcpy(nbytes: int) -> float:
    a = np.ones(nbytes // 8)
    b = np.empty_like(a)
    dt = _best_time(lambda: np.copyto(b, a), min_total=0.2)
    return nbytes / dt / 2**30


def _measure_gpu_memcpy(cp: Any, nbytes: int) -> float:
    a = cp.ones(nbytes // 8)
    b = cp.empty_like(a)
    dt = _best_time(lambda: cp.copyto(b, a), sync=_gpu_sync(cp), min_total=0.1)
    return nbytes / dt / 2**30


def _measure_gpu_overheads(cp: Any) -> tuple[float, float]:
    """(asynchronous kernel-launch cost, cost of a stream synchronisation)."""
    x = cp.zeros(16, dtype=np.float64)
    stream = cp.cuda.get_current_stream()
    for _ in range(50):
        x += 1.0
    stream.synchronize()
    n = 400
    t0 = time.perf_counter()
    for _ in range(n):
        x += 1.0
    stream.synchronize()
    launch = (time.perf_counter() - t0) / n
    t0 = time.perf_counter()
    for _ in range(n):
        x += 1.0
        stream.synchronize()
    with_sync = (time.perf_counter() - t0) / n
    return launch, max(with_sync - launch, 0.0)


def _measure_tf32(cp: Any, n: int) -> dict[str, float]:
    """Throughput and *measured* relative error of TF32 Tensor-Core GEMM.

    TF32 rounds the mantissa of the inputs to 10 bits, so it is only ever
    considered in ``experimental_fast`` mode; the error is recorded so the
    precision policy can reason about it instead of trusting a rule of thumb.
    """
    from cupy import cublas as _cpblas  # noqa: F401  (ensures handle exists)
    from cupy_backends.cuda.libs import cublas

    handle = cp.cuda.device.get_cublas_handle()
    a = cp.random.standard_normal((n, n), dtype=np.float32)
    b = cp.random.standard_normal((n, n), dtype=np.float32)
    ref = (a.astype(np.float64) @ b.astype(np.float64))
    c = cp.empty((n, n), dtype=np.float32)
    sync = _gpu_sync(cp)
    old = cublas.getMathMode(handle)
    out: dict[str, float] = {}
    try:
        t_fp32 = _best_time(lambda: cp.matmul(a, b, out=c), sync=sync)
        err32 = float(cp.linalg.norm(c - ref) / cp.linalg.norm(ref))
        cublas.setMathMode(handle, 3)  # CUBLAS_TF32_TENSOR_OP_MATH
        t_tf32 = _best_time(lambda: cp.matmul(a, b, out=c), sync=sync)
        err_tf32 = float(cp.linalg.norm(c - ref) / cp.linalg.norm(ref))
        out = {"n": float(n), "fp32_gflops": 2.0 * n**3 / t_fp32 / 1e9,
               "tf32_gflops": 2.0 * n**3 / t_tf32 / 1e9,
               "fp32_rel_error": err32, "tf32_rel_error": err_tf32}
    finally:
        cublas.setMathMode(handle, old)
    return out


def _measure_concurrent(cp: Any, n_cpu: int, n_gpu: int, threads_alone: int,
                        duration: float = 1.2) -> dict[str, float]:
    """Run float64 GEMM loops on CPU and GPU alone, then simultaneously.

    The ratio ``combined / max(alone)`` is the honest upper bound for what a
    hybrid split of a GEMM-bound float64 workload can gain on this machine --
    it already includes the CPU core that CUDA's synchronisation spin-wait
    takes away from BLAS and any memory-bandwidth contention.
    """
    rng = np.random.default_rng(7)
    a_c = rng.standard_normal((n_cpu, n_cpu))
    b_c = rng.standard_normal((n_cpu, n_cpu))
    c_c = np.empty((n_cpu, n_cpu))
    a_g = cp.random.standard_normal((n_gpu, n_gpu), dtype=np.float64)
    b_g = cp.random.standard_normal((n_gpu, n_gpu), dtype=np.float64)
    c_g = cp.empty((n_gpu, n_gpu), dtype=np.float64)
    flop_c = 2.0 * n_cpu**3
    flop_g = 2.0 * n_gpu**3

    def cpu_loop(stop: threading.Event, threads: int, result: list[float]) -> None:
        with limit_threads(threads):
            np.matmul(a_c, b_c, out=c_c)
            t0 = time.perf_counter()
            reps = 0
            while not stop.is_set():
                np.matmul(a_c, b_c, out=c_c)
                reps += 1
            result.append(reps * flop_c / (time.perf_counter() - t0) / 1e9)

    def gpu_loop(stop: threading.Event, result: list[float], spin: bool) -> None:
        stream = cp.cuda.Stream(non_blocking=True)
        with stream:
            cp.matmul(a_g, b_g, out=c_g)
            stream.synchronize()
            t0 = time.perf_counter()
            reps = 0
            while not stop.is_set():
                cp.matmul(a_g, b_g, out=c_g)
                if spin:
                    stream.synchronize()
                else:
                    gpu_wait(stream)
                reps += 1
            result.append(reps * flop_g / (time.perf_counter() - t0) / 1e9)

    def run(with_cpu: bool, with_gpu: bool, threads: int, spin: bool = False) -> tuple[float, float]:
        stop = threading.Event()
        rc: list[float] = []
        rg: list[float] = []
        ths = []
        if with_cpu:
            ths.append(threading.Thread(target=cpu_loop, args=(stop, threads, rc)))
        if with_gpu:
            ths.append(threading.Thread(target=gpu_loop, args=(stop, rg, spin)))
        for t in ths:
            t.start()
        time.sleep(duration)
        stop.set()
        for t in ths:
            t.join()
        return (rc[0] if rc else 0.0, rg[0] if rg else 0.0)

    cpu_alone, _ = run(True, False, threads_alone)
    _, gpu_alone = run(False, True, threads_alone, spin=True)
    out = {"cpu_alone_gflops": cpu_alone, "gpu_alone_gflops": gpu_alone,
           "n_cpu": float(n_cpu), "n_gpu": float(n_gpu)}
    # reference point: the default CUDA behaviour (spin-wait in synchronize)
    c, g = run(True, True, threads_alone, spin=True)
    out["cpu_concurrent_gflops[spin-wait]"] = c
    out["gpu_concurrent_gflops[spin-wait]"] = g
    best_sum, best_threads = 0.0, threads_alone
    for threads in sorted({threads_alone, max(1, threads_alone - 1)}, reverse=True):
        c, g = run(True, True, threads, spin=False)
        out[f"cpu_concurrent_gflops[t={threads}]"] = c
        out[f"gpu_concurrent_gflops[t={threads}]"] = g
        if c + g > best_sum:
            best_sum, best_threads = c + g, threads
            out["cpu_concurrent_gflops"] = c
            out["gpu_concurrent_gflops"] = g
    out["best_cpu_threads_when_hybrid"] = float(best_threads)
    out["combined_gflops"] = best_sum
    out["hybrid_gain_over_best_single"] = best_sum / max(cpu_alone, gpu_alone, 1e-9)
    # fraction of its stand-alone rate each device keeps while the other runs
    out["cpu_retention"] = out["cpu_concurrent_gflops"] / max(cpu_alone, 1e-9)
    out["gpu_retention"] = out["gpu_concurrent_gflops"] / max(gpu_alone, 1e-9)
    return out


def _measure_disk(path: str, nbytes: int) -> dict[str, float]:
    fname = os.path.join(path, f"hyperqc_calib_{os.getpid()}.bin")
    data = np.random.default_rng(3).integers(0, 255, size=nbytes, dtype=np.uint8)
    out: dict[str, float] = {"bytes": float(nbytes)}
    try:
        t0 = time.perf_counter()
        with open(fname, "wb", buffering=0) as fh:
            fh.write(data.data)
            fh.flush()
            os.fsync(fh.fileno())
        out["write_mib_per_s"] = nbytes / 2**20 / (time.perf_counter() - t0)
        cold = False
        if hasattr(os, "posix_fadvise"):
            fd = os.open(fname, os.O_RDONLY)
            try:  # drop only this file's pages from the page cache
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                cold = True
            finally:
                os.close(fd)
        t0 = time.perf_counter()
        with open(fname, "rb", buffering=0) as fh:
            buf = bytearray(nbytes)
            fh.readinto(buf)
        out["read_mib_per_s"] = nbytes / 2**20 / (time.perf_counter() - t0)
        out["read_was_cold"] = 1.0 if cold else 0.0
    finally:
        try:
            os.remove(fname)
        except OSError:
            pass
    return out


# --------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------
def run_calibration(quick: bool = True, save: bool = True, verbose: bool = False,
                    include_disk: Optional[bool] = None) -> Calibration:
    """Run the micro-benchmarks and return (and cache) a :class:`Calibration`."""
    from ..config import scratch_dir

    prof = detect()
    caps = capabilities(refresh=True)
    cp = cupy_or_none() if caps.has_cuda else None
    threads = caps.cpu_threads
    cal = Calibration(fingerprint=machine_fingerprint(), quick=quick, cpu_threads=threads,
                      created=_dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"))

    def log(msg: str) -> None:
        if verbose:
            print(f"[calibrate] {msg}", flush=True)

    def step(label: str, fn: Callable[[], None]) -> None:
        t0 = time.perf_counter()
        try:
            fn()
            log(f"{label}: {time.perf_counter() - t0:.1f}s")
        except Exception as exc:  # noqa: BLE001 - a failed probe must not kill the run
            cal.notes.append(f"{label} failed: {type(exc).__name__}: {exc}")
            log(f"{label}: FAILED ({exc})")

    avail = __import__("psutil").virtual_memory().available
    cpu_sizes = [128, 384, 1024, 2048] if quick else [64, 128, 256, 512, 1024, 2048, 3072]
    cpu_sizes = [n for n in cpu_sizes if 3 * 8 * n * n < 0.25 * avail]
    for dtype in (np.float64, np.float32):
        step(f"cpu gemm {np.dtype(dtype).name}",
             lambda d=dtype: cal.gemm.__setitem__(
                 f"cpu:{np.dtype(d).name}", _measure_gemm_cpu(cpu_sizes, d, threads)))
    dense_sizes = [256, 768] if quick else [128, 256, 512, 1024, 2048]
    for kind in ("eigh", "cholesky"):
        step(f"cpu {kind}", lambda k=kind: getattr(cal, k).__setitem__(
            "cpu:float64", _measure_dense_cpu(k, dense_sizes, np.float64, threads)))
    step("host memcpy", lambda: setattr(
        cal, "host_memcpy_gib_per_s", _measure_host_memcpy(2**26 if quick else 2**28)))

    if cp is not None:
        vram = caps.vram_budget_bytes
        step("gpu warm-up", lambda: _gpu_warm_up(cp))
        gpu_sizes = [128, 384, 1024, 2048] if quick else [64, 128, 256, 512, 1024, 2048, 4096]
        gpu_sizes = [n for n in gpu_sizes if 3 * 8 * n * n < 0.5 * vram]
        for dtype in (np.float64, np.float32):
            step(f"gpu gemm {np.dtype(dtype).name}",
                 lambda d=dtype: cal.gemm.__setitem__(
                     f"gpu:{np.dtype(d).name}", _measure_gemm_gpu(cp, gpu_sizes, d)))
        for kind in ("eigh", "cholesky"):
            step(f"gpu {kind}", lambda k=kind: getattr(cal, k).__setitem__(
                "gpu:float64", _measure_dense_gpu(cp, k, dense_sizes, np.float64)))
        tsizes = [2**16, 2**24, 2**26] if quick else [2**16, 2**20, 2**24, 2**28]
        step("transfers", lambda: cal.transfer.update(_measure_transfers(cp, tsizes)))
        step("gpu memcpy", lambda: setattr(
            cal, "gpu_memcpy_gib_per_s", _measure_gpu_memcpy(cp, 2**26 if quick else 2**28)))

        def _over() -> None:
            cal.gpu_launch_overhead_s, cal.gpu_sync_overhead_s = _measure_gpu_overheads(cp)
        step("gpu overheads", _over)
        step("concurrent cpu+gpu gemm", lambda: cal.concurrent.update(
            _measure_concurrent(cp, 1024, 1536 if quick else 2048,
                                thread_budget(True).cpu_compute,
                                duration=0.8 if quick else 2.0)))
        if caps.tf32_capable:
            step("tf32", lambda: cal.tf32.update(_measure_tf32(cp, 2048)))
        try:
            cp.get_default_memory_pool().free_all_blocks()
        except Exception:  # noqa: BLE001
            pass
    else:
        cal.notes.append("no usable CUDA device: GPU calibration skipped")

    if include_disk is None:
        include_disk = not quick
    if include_disk:
        step("disk", lambda: cal.disk.update(
            _measure_disk(scratch_dir(), 2**26 if quick else 2**28)))

    if save:
        path = calibration_path(cal.fingerprint)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(cal.to_dict(), fh, indent=2)
        log(f"saved {path}")
    global _active
    _active = cal
    return cal


def calibration_path(fingerprint: Optional[str] = None) -> str:
    base = os.environ.get("HYPERQC_CACHE_DIR") or os.path.join(
        os.path.expanduser("~"), ".cache", "hyperqc")
    fingerprint = fingerprint or machine_fingerprint()
    return os.path.join(base, f"calibration_{fingerprint}.json")


_active: Optional[Calibration] = None
_load_lock = threading.Lock()


def set_calibration(cal: Optional[Calibration]) -> None:
    """Install a calibration object (tests use synthetic ones)."""
    global _active
    _active = cal


def load_calibration(auto_run: bool = True) -> Optional[Calibration]:
    """Return the cached calibration for this machine.

    If none exists and ``auto_run`` is true a *quick* calibration (a few
    seconds) is run once and cached.  A full calibration (``hyperqc
    calibrate``) replaces it.
    """
    global _active
    with _load_lock:
        if _active is not None:
            return _active
        path = calibration_path()
        if os.path.exists(path):
            try:
                with open(path, encoding="utf-8") as fh:
                    data = json.load(fh)
                if data.get("schema") == SCHEMA_VERSION:
                    cal = Calibration.from_dict(data)
                    # A calibration made without a GPU is stale once one is usable.
                    # The device is only asked when the file has no GPU entries:
                    # the usual case must not create a CUDA context (a job that
                    # turns out to be too small for the GPU would pay for it).
                    if any(k.startswith("gpu:") for k in cal.gemm) or not capabilities().has_cuda:
                        _active = cal
                        return cal
            except (OSError, ValueError, TypeError):
                pass
        if not auto_run:
            return None
    return run_calibration(quick=True, save=True)
