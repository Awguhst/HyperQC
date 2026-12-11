"""Dynamic CPU/GPU workload partitioning.

A partitionable operation is presented as a list of independent :class:`Job`
objects (GEMM slices, occupied-orbital batches, auxiliary-basis blocks ...).
Two workers pull from one shared queue:

* the **GPU worker** (its own Python thread and CUDA stream) takes jobs from
  the *front*,
* the **CPU worker** (the calling thread, multithreaded BLAS inside) takes
  jobs from the *back*.

The split is therefore not a hard-coded percentage but the outcome of measured
progress: each worker's rate is re-estimated after every job.  One guard makes
the tail behave: a worker does not take a job if the other device is predicted
to finish *everything that is left* sooner than this worker would finish that
single job -- this is what prevents a slow CPU from grabbing the last block
and delaying the result (and what makes the CPU share collapse to ~0 % when
the GPU is far faster, e.g. in float32).

GPU out-of-memory is handled gracefully: the failed job is returned to the
queue, the GPU worker retires, and the CPU finishes the workload.
"""
from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

from ..errors import HyperQCMemoryError
from ..hardware.calibration import gpu_wait
from ..hardware.discovery import cupy_or_none
from ..hardware.topology import limit_threads, thread_budget
from .profiler import get_profiler

__all__ = ["Job", "PartitionResult", "WorkQueue", "run_partitioned", "make_row_jobs"]


@dataclass
class Job:
    index: int
    cost: float                 # work units (usually FLOPs)
    payload: Any = None


@dataclass
class PartitionResult:
    name: str = ""
    cpu_jobs: int = 0
    gpu_jobs: int = 0
    cpu_work: float = 0.0
    gpu_work: float = 0.0
    cpu_busy_s: float = 0.0
    gpu_busy_s: float = 0.0
    wall_s: float = 0.0
    gpu_failed: bool = False
    gpu_error: Optional[str] = None
    predicted_gpu_fraction: Optional[float] = None
    rates: dict[str, float] = field(default_factory=dict)

    @property
    def gpu_fraction(self) -> float:
        total = self.cpu_work + self.gpu_work
        return self.gpu_work / total if total > 0 else 0.0

    @property
    def cpu_fraction(self) -> float:
        total = self.cpu_work + self.gpu_work
        return self.cpu_work / total if total > 0 else 0.0

    def as_dict(self) -> dict[str, Any]:
        return {"name": self.name, "cpu_jobs": self.cpu_jobs, "gpu_jobs": self.gpu_jobs,
                "cpu_fraction": self.cpu_fraction, "gpu_fraction": self.gpu_fraction,
                "predicted_gpu_fraction": self.predicted_gpu_fraction,
                "cpu_busy_s": self.cpu_busy_s, "gpu_busy_s": self.gpu_busy_s,
                "wall_s": self.wall_s, "gpu_failed": self.gpu_failed,
                "gpu_error": self.gpu_error, "rates": dict(self.rates)}


class WorkQueue:
    """Double-ended job queue with rate-aware pulling."""

    def __init__(self, jobs: Sequence[Job], rates: dict[str, float],
                 devices: Sequence[str] = ("cpu", "gpu")) -> None:
        self._jobs: deque[Job] = deque(jobs)
        self._lock = threading.Lock()
        self._rate = {d: max(float(rates.get(d, 0.0)), 1e-30) for d in devices}
        self._alive = {d: True for d in devices}
        self._inflight: dict[str, tuple[float, float]] = {}   # device -> (start, cost)
        self._remaining_work = float(sum(j.cost for j in jobs))
        self._measured = {d: 0 for d in devices}

    def _other(self, device: str) -> Optional[str]:
        for d in self._alive:
            if d != device and self._alive[d]:
                return d
        return None

    def take(self, device: str) -> Optional[Job]:
        with self._lock:
            if not self._jobs:
                return None
            job = self._jobs[0] if device == "gpu" else self._jobs[-1]
            other = self._other(device)
            if other is not None:
                t_me = job.cost / self._rate[device]
                t_other = self._remaining_work / self._rate[other]
                if other in self._inflight:
                    start, cost = self._inflight[other]
                    t_other += max(0.0, cost / self._rate[other] - (time.perf_counter() - start))
                if t_me > t_other:
                    # the other device finishes all of it before I finish one job
                    self._alive[device] = False
                    return None
            if device == "gpu":
                self._jobs.popleft()
            else:
                self._jobs.pop()
            self._remaining_work -= job.cost
            self._inflight[device] = (time.perf_counter(), job.cost)
            return job

    def done(self, device: str, job: Job, seconds: float) -> None:
        with self._lock:
            self._inflight.pop(device, None)
            if seconds > 0 and job.cost > 0:
                measured = job.cost / seconds
                n = self._measured[device]
                # first measurement replaces the model estimate, later ones smooth
                self._rate[device] = measured if n == 0 else 0.5 * self._rate[device] + 0.5 * measured
                self._measured[device] = n + 1

    def requeue(self, device: str, job: Job) -> None:
        with self._lock:
            self._inflight.pop(device, None)
            self._jobs.appendleft(job)
            self._remaining_work += job.cost

    def retire(self, device: str) -> None:
        with self._lock:
            self._alive[device] = False
            self._inflight.pop(device, None)

    def revive(self, device: str) -> None:
        with self._lock:
            self._alive[device] = True

    @property
    def empty(self) -> bool:
        with self._lock:
            return not self._jobs

    def rates(self) -> dict[str, float]:
        with self._lock:
            return dict(self._rate)


def make_row_jobs(n_rows: int, work_per_row: float, n_jobs: int, min_rows: int = 1) -> list[Job]:
    """Cut ``n_rows`` into about ``n_jobs`` contiguous ``(lo, hi)`` blocks."""
    if n_rows <= 0:
        return []
    step = max(min_rows, -(-n_rows // max(1, n_jobs)))
    jobs = []
    for i, lo in enumerate(range(0, n_rows, step)):
        hi = min(n_rows, lo + step)
        jobs.append(Job(i, work_per_row * (hi - lo), (lo, hi)))
    return jobs


def run_partitioned(jobs: Sequence[Job],
                    cpu_fn: Optional[Callable[[Job], None]],
                    gpu_fn: Optional[Callable[[Job], None]],
                    rates: dict[str, float],
                    name: str = "partitioned",
                    cpu_threads: Optional[int] = None,
                    predicted_gpu_fraction: Optional[float] = None,
                    gpu_setup: Optional[Callable[[], None]] = None,
                    gpu_teardown: Optional[Callable[[], None]] = None) -> PartitionResult:
    """Execute ``jobs`` on CPU and GPU concurrently (either may be ``None``).

    ``cpu_fn(job)`` runs in the calling thread under the CPU thread budget;
    ``gpu_fn(job)`` runs in a dedicated thread with its own CUDA stream and
    must only *enqueue* work (it is synchronised with a non-spinning wait
    after each job).  ``gpu_setup``/``gpu_teardown`` run on the GPU thread
    (uploading / releasing shared operands).
    """
    prof = get_profiler()
    cp = cupy_or_none() if gpu_fn is not None else None
    use_gpu = cp is not None and gpu_fn is not None
    use_cpu = cpu_fn is not None
    if not use_gpu and not use_cpu:
        raise ValueError("run_partitioned needs at least one executor")
    devices = [d for d, on in (("cpu", use_cpu), ("gpu", use_gpu)) if on]
    wq = WorkQueue(jobs, rates, devices)
    res = PartitionResult(name=name, predicted_gpu_fraction=predicted_gpu_fraction)
    errors: list[BaseException] = []
    t_start = time.perf_counter()

    def gpu_worker() -> None:
        assert cp is not None and gpu_fn is not None
        stream = cp.cuda.Stream(non_blocking=True)
        job: Optional[Job] = None
        try:
            with stream:
                if gpu_setup is not None:
                    gpu_setup()
                while True:
                    job = wq.take("gpu")
                    if job is None:
                        break
                    t0 = time.perf_counter()
                    gpu_fn(job)
                    gpu_wait(stream, 0.0)
                    dt = time.perf_counter() - t0
                    wq.done("gpu", job, dt)
                    res.gpu_jobs += 1
                    res.gpu_work += job.cost
                    res.gpu_busy_s += dt
                    prof.add_time(f"{name}:gpu", dt, device="gpu", start=t0)
                    job = None
        except (HyperQCMemoryError, MemoryError) as exc:
            res.gpu_failed = True
            res.gpu_error = f"{type(exc).__name__}: {exc}"
            if job is not None:
                wq.requeue("gpu", job)
        except BaseException as exc:  # noqa: BLE001
            if cp is not None and isinstance(exc, cp.cuda.memory.OutOfMemoryError):
                res.gpu_failed = True
                res.gpu_error = f"OutOfMemoryError: {exc}"
                if job is not None:
                    wq.requeue("gpu", job)
            else:
                errors.append(exc)
                if job is not None:
                    wq.requeue("gpu", job)
        finally:
            wq.retire("gpu")
            if gpu_teardown is not None:
                try:
                    with stream:
                        gpu_teardown()
                except Exception:  # noqa: BLE001
                    pass

    def cpu_worker() -> None:
        assert cpu_fn is not None
        while True:
            job = wq.take("cpu")
            if job is None:
                break
            t0 = time.perf_counter()
            cpu_fn(job)
            dt = time.perf_counter() - t0
            wq.done("cpu", job, dt)
            res.cpu_jobs += 1
            res.cpu_work += job.cost
            res.cpu_busy_s += dt
            prof.add_time(f"{name}:cpu", dt, device="cpu", start=t0)

    thread: Optional[threading.Thread] = None
    if use_gpu:
        thread = threading.Thread(target=gpu_worker, name=f"hyperqc-gpu-{name}", daemon=True)
        thread.start()
    if use_cpu:
        budget = thread_budget(gpu_active=use_gpu)
        with limit_threads(cpu_threads or budget.cpu_compute):
            cpu_worker()
            if thread is not None:
                thread.join()
                thread = None
            # whatever is left (GPU retired early, or the CPU declined the
            # tail and the GPU then failed) is finished here: the CPU path
            # always exists
            if not wq.empty and not errors:
                wq.revive("cpu")
                cpu_worker()
    if thread is not None:
        thread.join()
    if errors:
        raise errors[0]
    if not wq.empty:
        raise HyperQCMemoryError(
            f"{name}: GPU execution failed ({res.gpu_error}) and no CPU executor was provided")
    res.wall_s = time.perf_counter() - t_start
    res.rates = wq.rates()
    prof.record_decision(name, "partition", **{k: v for k, v in res.as_dict().items()
                                               if k not in ("name",)})
    return res
