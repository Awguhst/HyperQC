"""Work queue, dynamic partitioning, cost model."""
from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from hyperqc.core.cost_model import CostModel
from hyperqc.core.scheduler import Job, WorkQueue, make_row_jobs, run_partitioned
from hyperqc.errors import HyperQCMemoryError
from hyperqc.hardware.calibration import Calibration


def synthetic_calibration(cpu64=100.0, gpu64=120.0, gpu32=4000.0, cpu32=200.0,
                          keep_cpu=1.0, keep_gpu=0.95) -> Calibration:
    sizes = [64, 256, 1024, 4096]
    cal = Calibration(fingerprint="synthetic", cpu_threads=4)
    cal.gemm = {"cpu:float64": [[n, cpu64] for n in sizes],
                "cpu:float32": [[n, cpu32] for n in sizes],
                "gpu:float64": [[n, gpu64] for n in sizes],
                "gpu:float32": [[n, gpu32] for n in sizes]}
    cal.transfer = {f"{d}:{p}": {"gib_per_s": bw, "latency_s": 5e-5}
                    for d in ("h2d", "d2h") for p, bw in (("pinned", 12.0), ("pageable", 6.0))}
    cal.eigh = {"cpu:float64": [[256, 0.008], [2048, 1.6]], "gpu:float64": [[256, 0.009], [2048, 0.5]]}
    cal.cholesky = {"cpu:float64": [[256, 2e-4], [2048, 0.05]], "gpu:float64": [[256, 7e-4], [2048, 0.036]]}
    cal.host_memcpy_gib_per_s = 14.0
    cal.gpu_memcpy_gib_per_s = 60.0
    cal.gpu_launch_overhead_s = 2.5e-5
    cal.gpu_sync_overhead_s = 4e-5
    cal.concurrent = {"cpu_retention": keep_cpu, "gpu_retention": keep_gpu}
    return cal


# ------------------------------------------------------------------ queue
def test_make_row_jobs_covers_range():
    jobs = make_row_jobs(103, 2.0, 10)
    assert jobs[0].payload[0] == 0 and jobs[-1].payload[1] == 103
    assert sum(hi - lo for lo, hi in (j.payload for j in jobs)) == 103
    assert all(a.payload[1] == b.payload[0] for a, b in zip(jobs, jobs[1:]))
    assert abs(sum(j.cost for j in jobs) - 206.0) < 1e-9
    assert make_row_jobs(0, 1.0, 4) == []


def test_slow_device_declines_tail():
    jobs = [Job(i, 100.0) for i in range(4)]
    wq = WorkQueue(jobs, {"cpu": 1.0, "gpu": 1000.0})
    # CPU would need 100 s for one job; the GPU finishes all four in 0.4 s
    assert wq.take("cpu") is None
    assert wq.take("gpu") is not None


def test_comparable_devices_both_take():
    jobs = [Job(i, 100.0) for i in range(10)]
    wq = WorkQueue(jobs, {"cpu": 90.0, "gpu": 110.0})
    g = wq.take("gpu")
    c = wq.take("cpu")
    assert g.index == 0 and c.index == 9     # opposite ends of the queue


def test_rates_are_learned_from_measurements():
    jobs = [Job(i, 100.0) for i in range(6)]
    wq = WorkQueue(jobs, {"cpu": 1.0, "gpu": 1.0})
    j = wq.take("gpu")
    wq.done("gpu", j, 0.01)                  # measured 10_000 units/s
    assert wq.rates()["gpu"] == pytest.approx(10_000.0)


def test_run_partitioned_executes_every_job_once():
    n = 40
    hits = np.zeros(n, dtype=int)
    lock = threading.Lock()

    def work(delay):
        def fn(job):
            time.sleep(delay)
            with lock:
                hits[job.index] += 1
        return fn

    jobs = [Job(i, 1.0) for i in range(n)]
    # the "GPU" executor is only used when CUDA exists; CPU-only must also work
    res = run_partitioned(jobs, work(0.002), None, {"cpu": 500.0}, name="t-cpu")
    assert hits.tolist() == [1] * n and res.cpu_jobs == n and res.gpu_jobs == 0


@pytest.mark.gpu
def test_run_partitioned_split_tracks_relative_speed(cp):
    n = 60
    hits = np.zeros(n, dtype=int)
    lock = threading.Lock()

    def make(delay):
        def fn(job):
            time.sleep(delay)
            with lock:
                hits[job.index] += 1
        return fn

    jobs = [Job(i, 1.0) for i in range(n)]
    # "GPU" 3x faster than "CPU": expect roughly a 75/25 split, measured not assumed
    res = run_partitioned(jobs, make(0.009), make(0.003), {"cpu": 100.0, "gpu": 100.0},
                          name="t-split", predicted_gpu_fraction=0.5)
    assert hits.tolist() == [1] * n
    assert res.cpu_jobs + res.gpu_jobs == n
    assert 0.6 < res.gpu_fraction < 0.9
    # and the two workers really overlapped in time
    assert res.wall_s < 0.85 * (res.cpu_busy_s + res.gpu_busy_s)


@pytest.mark.gpu
def test_gpu_oom_is_finished_on_cpu(cp):
    n = 12
    done = []

    def gpu_fn(job):
        if job.index >= 2:
            raise HyperQCMemoryError("simulated device OOM")
        done.append(("gpu", job.index))

    def cpu_fn(job):
        done.append(("cpu", job.index))

    res = run_partitioned([Job(i, 1.0) for i in range(n)], cpu_fn, gpu_fn,
                          {"cpu": 1.0, "gpu": 1.0}, name="t-oom")
    assert res.gpu_failed and "simulated" in res.gpu_error
    assert sorted(i for _, i in done) == list(range(n))      # nothing lost, nothing doubled


@pytest.mark.gpu
def test_gpu_failure_without_cpu_executor_raises(cp):
    def gpu_fn(job):
        raise HyperQCMemoryError("simulated device OOM")

    with pytest.raises(HyperQCMemoryError):
        run_partitioned([Job(0, 1.0)], None, gpu_fn, {"gpu": 1.0}, name="t-oom2")


@pytest.mark.gpu
def test_non_memory_gpu_errors_propagate(cp):
    def gpu_fn(job):
        raise ZeroDivisionError("bug")

    with pytest.raises(ZeroDivisionError):
        run_partitioned([Job(i, 1.0) for i in range(4)], lambda j: None, gpu_fn,
                        {"cpu": 1.0, "gpu": 1.0}, name="t-err")


# -------------------------------------------------------------- cost model
def test_cost_model_basic_predictions():
    m = CostModel(synthetic_calibration())
    assert m.gemm_time("cpu", np.float64, 1000, 1000, 1000) == pytest.approx(2e9 / 100e9, rel=0.01)
    assert m.gemm_time("gpu", np.float32, 1000, 1000, 1000) < m.gemm_time("gpu", np.float64, 1000, 1000, 1000) / 20
    assert m.transfer_time("h2d", 6 * 2**30, pinned=False) == pytest.approx(1.0, rel=0.01)
    assert m.transfer_time("h2d", 0) == 0.0
    assert m.dense_time("eigh", "gpu", np.float64, 2048) == pytest.approx(0.5, rel=0.01)
    # power-law extrapolation beyond the measured range
    assert m.dense_time("eigh", "cpu", np.float64, 4096) == pytest.approx(1.6 * 8, rel=0.01)


def test_pipeline_rate_is_the_slowest_stage():
    assert CostModel.pipeline_rate(10.0, 3.0, 7.0) == 3.0
    assert CostModel.pipeline_rate() == 0.0


def test_observe_corrects_predictions():
    m = CostModel(synthetic_calibration())
    before = m.gemm_time("cpu", np.float64, 2000, 2000, 2000)
    for _ in range(30):
        m.observe("gemm", "cpu", np.float64, predicted_s=m.gemm_time("cpu", np.float64, 2000, 2000, 2000),
                  actual_s=2.0 * before)
    after = m.gemm_time("cpu", np.float64, 2000, 2000, 2000)
    assert after == pytest.approx(2.0 * before, rel=0.05)
    assert m.corrections()["gemm/cpu/float64"]["samples"] == 30


def test_observe_ignores_overhead_dominated_operations():
    """Tiny operations (first-call compilation, launch latency) must not teach
    the model anything about throughput -- they once slowed it 3000-fold."""
    m = CostModel(synthetic_calibration())
    before = m.gemm_rate("gpu", np.float64, 2000, 2000, 2000)
    for _ in range(50):
        m.observe("gemm", "gpu", np.float64, predicted_s=1e-4, actual_s=5.0)
    assert m.gemm_rate("gpu", np.float64, 2000, 2000, 2000) == before
    assert m.corrections() == {}


def test_observe_is_bounded():
    m = CostModel(synthetic_calibration())
    before = m.gemm_rate("gpu", np.float64, 2000, 2000, 2000)
    for _ in range(200):
        m.observe("gemm", "gpu", np.float64, predicted_s=0.1, actual_s=1e6)
    lo, hi = m.correction_bounds
    assert m.gemm_rate("gpu", np.float64, 2000, 2000, 2000) == pytest.approx(before / hi)
    for _ in range(200):
        m.observe("gemm", "gpu", np.float64, predicted_s=0.1, actual_s=1e-9)
    assert m.gemm_rate("gpu", np.float64, 2000, 2000, 2000) == pytest.approx(before / lo)


@pytest.mark.gpu
def test_partition_plan_fp64_is_hybrid_and_fp32_is_gpu():
    m = CostModel(synthetic_calibration())
    p64 = m.plan_gemm_partition(np.float64, 4000, 4000, 4000, sliced=4000)
    assert p64.choice == "hybrid"
    assert 0.45 < p64.gpu_fraction < 0.65            # 120 : 100 GFLOP/s
    assert p64.t_hybrid < min(p64.t_cpu, p64.t_gpu)
    p32 = m.plan_gemm_partition(np.float32, 4000, 4000, 4000, sliced=4000)
    assert p32.choice == "cuda"                      # CPU share would be ~5 %: not worth it
    assert p32.gpu_fraction > 0.9


@pytest.mark.gpu
def test_partition_plan_accounts_for_transfers():
    m = CostModel(synthetic_calibration(gpu64=150.0))
    # tiny inner dimension: the product is transfer-bound, not FLOP-bound,
    # so shipping operands and result across PCIe must make the GPU lose
    p = m.plan_gemm_partition(np.float64, 20000, 4, 20000, sliced=20000,
                              gpu_fixed_bytes_h2d=4 * 20000 * 8,
                              gpu_bytes_h2d_per_unit=4 * 8,
                              gpu_bytes_d2h_per_unit=20000 * 8, pinned=False)
    assert p.choice == "cpu"
    assert p.details["gpu_effective_rate_gflops"] < p.details["gpu_rate_gflops"]


def test_partition_plan_without_gpu(monkeypatch):
    import hyperqc

    hyperqc.configure(device="cpu")
    m = CostModel(synthetic_calibration())
    p = m.plan_gemm_partition(np.float64, 1000, 1000, 1000, sliced=1000)
    assert p.choice == "cpu" and p.gpu_fraction == 0.0
