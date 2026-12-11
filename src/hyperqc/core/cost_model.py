"""Hardware-aware cost model.

Every prediction is derived from the measured :class:`Calibration` of this
machine and continuously corrected with what actually happened
(:meth:`CostModel.observe`): for each *(operation kind, device, dtype)* an
exponentially weighted ratio ``actual / predicted`` is kept and applied to
later predictions.  Theoretical FLOP counts only enter as the *work* measure;
the rates they are divided by are always measured.

Conceptually::

    total = compute + unavoidable transfers + allocation + sync + scheduling

but stages that overlap are *not* summed: in a streaming pipeline the
steady-state throughput is the minimum of the stage rates
(:meth:`CostModel.pipeline_rate`), and when CPU and GPU work concurrently each
keeps only the measured fraction of its stand-alone rate
(``Calibration.concurrent``).
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

from ..hardware.calibration import Calibration, load_calibration
from ..hardware.capabilities import capabilities

__all__ = ["CostModel", "Partition", "get_cost_model", "set_cost_model"]

#: conservative rates used only if calibration could not measure something
_FALLBACK_GFLOPS = {("cpu", "float64"): 20.0, ("cpu", "float32"): 40.0,
                    ("gpu", "float64"): 50.0, ("gpu", "float32"): 500.0}


@dataclass
class Partition:
    """Predicted outcome of running a divisible workload in the three modes."""
    t_cpu: float
    t_gpu: float
    t_hybrid: float
    gpu_fraction: float          # share of the work the GPU gets in hybrid mode
    choice: str                  # "cpu" | "cuda" | "hybrid"
    details: dict[str, float] = field(default_factory=dict)

    @property
    def cpu_fraction(self) -> float:
        return 1.0 - self.gpu_fraction

    @property
    def best_time(self) -> float:
        return {"cpu": self.t_cpu, "cuda": self.t_gpu, "hybrid": self.t_hybrid}[self.choice]


class CostModel:
    def __init__(self, calibration: Optional[Calibration] = None) -> None:
        self.cal = calibration
        self._lock = threading.Lock()
        self._correction: dict[tuple[str, str, str], float] = {}
        self._samples: dict[tuple[str, str, str], int] = {}
        #: hybrid execution must beat the best single device by this factor,
        #: otherwise the extra complexity/variance is not worth it
        self.hybrid_min_gain = 1.08
        #: online learning guards, see :meth:`observe`
        self.observe_min_s = 0.02
        self.correction_bounds = (0.25, 4.0)

    # ------------------------------------------------------------- primitives
    def _corr(self, kind: str, device: str, dtype: Any) -> float:
        return self._correction.get((kind, device, np.dtype(dtype).name), 1.0)

    def gemm_rate(self, device: str, dtype: Any, m: float, k: float, n: float,
                  corrected: bool = True) -> float:
        """GEMM throughput in FLOP/s for an ``m x k @ k x n`` product.

        ``corrected=False`` returns the calibrated value without the factor
        learned from this process' own timings: use it for decisions that
        must not change from one call to the next.
        """
        n_eff = max(1.0, (float(m) * float(k) * float(n)) ** (1.0 / 3.0))
        name = np.dtype(dtype).name
        if name.startswith("complex"):
            name = "float64" if name == "complex128" else "float32"
        g = self.cal.gemm_gflops(device, name, n_eff) if self.cal else None
        if g is None:
            g = _FALLBACK_GFLOPS.get((device, name), 10.0)
        return g * 1e9 / (self._corr("gemm", device, name) if corrected else 1.0)

    def gemm_time(self, device: str, dtype: Any, m: float, k: float, n: float) -> float:
        flops = 2.0 * m * k * n * (4.0 if np.dtype(dtype).kind == "c" else 1.0)
        return flops / self.gemm_rate(device, dtype, m, k, n) + self.launch_overhead(device)

    def launch_overhead(self, device: str) -> float:
        if device == "gpu" and self.cal:
            return (self.cal.gpu_launch_overhead_s or 2.5e-5) + (self.cal.gpu_sync_overhead_s or 4e-5)
        return 2e-6

    def dense_time(self, kind: str, device: str, dtype: Any, n: float) -> float:
        """Time of an O(n^3) factorisation (``kind``: "eigh" | "cholesky")."""
        t = self.cal.dense_time(kind, device, np.float64, n) if self.cal else None
        if t is None:
            coeff = {"eigh": 9.0, "cholesky": 1.0 / 3.0}.get(kind, 2.0)
            t = coeff * n**3 * 2.0 / (self.gemm_rate(device, np.float64, n, n, n) * 0.5)
        if np.dtype(dtype) == np.float32:
            t *= 0.6 if device == "cpu" else 0.5
        return t * self._corr(kind, device, np.float64)

    def transfer_time(self, direction: str, nbytes: float, pinned: bool = False) -> float:
        """``direction``: "h2d" | "d2h"."""
        if nbytes <= 0:
            return 0.0
        t = self.cal.transfer_time(direction, nbytes, pinned) if self.cal else None
        if t is None:
            t = 5e-5 + nbytes / (3.0 * 2**30)
        return t

    def transfer_bandwidth(self, direction: str, pinned: bool = False) -> float:
        """Sustained transfer bandwidth in bytes/s."""
        entry = self.cal.transfer.get(
            f"{direction}:{'pinned' if pinned else 'pageable'}") if self.cal else None
        return (entry["gib_per_s"] if entry else 3.0) * 2**30

    def memcpy_time(self, device: str, nbytes: float) -> float:
        """Time to stream ``nbytes`` through memory once (transpose, elementwise)."""
        if device == "gpu":
            bw = (self.cal.gpu_memcpy_gib_per_s if self.cal else None) or 20.0
        else:
            bw = (self.cal.host_memcpy_gib_per_s if self.cal else None) or 5.0
        return nbytes / (bw * 2**30)

    def disk_time(self, nbytes: float, write: bool = False) -> float:
        key = "write_mib_per_s" if write else "read_mib_per_s"
        rate = (self.cal.disk.get(key) if self.cal and self.cal.disk else None) or 200.0
        return nbytes / (rate * 2**20)

    # ----------------------------------------------------------- concurrency
    def retention(self) -> tuple[float, float]:
        """(cpu, gpu) fraction of stand-alone throughput kept when both run."""
        c = self.cal.concurrent if self.cal else {}
        return (min(1.0, c.get("cpu_retention", 0.85)), min(1.0, c.get("gpu_retention", 0.9)))

    @staticmethod
    def pipeline_rate(*stage_rates: float) -> float:
        """Steady-state rate of overlapped pipeline stages (work units / s)."""
        rates = [r for r in stage_rates if r and r > 0]
        return min(rates) if rates else 0.0

    # --------------------------------------------------------------- planning
    def plan_gemm_partition(self, dtype: Any, m: int, k: int, n: int, *,
                            sliced: int,
                            gpu_fixed_bytes_h2d: float = 0.0,
                            gpu_bytes_h2d_per_unit: float = 0.0,
                            gpu_bytes_d2h_per_unit: float = 0.0,
                            cpu_fixed_bytes_d2h: float = 0.0,
                            cpu_bytes_d2h_per_unit: float = 0.0,
                            cpu_bytes_h2d_per_unit: float = 0.0,
                            pinned: bool = True,
                            allow: tuple[str, ...] = ("cpu", "cuda", "hybrid")) -> Partition:
        """Predict CPU-only / GPU-only / hybrid time for a sliceable GEMM.

        The product is split along an output dimension of extent ``sliced``
        (rows of A or columns of B).  ``*_per_unit`` are bytes moved per slice
        on the respective device; ``*_fixed`` are one-off transfers (e.g. the
        shared operand).  Per-slice transfers are assumed to overlap compute
        (pipeline rule); fixed transfers are added.
        """
        flops = 2.0 * m * k * n * (4.0 if np.dtype(dtype).kind == "c" else 1.0)
        unit_flops = flops / max(1, sliced)
        r_c = self.gemm_rate("cpu", dtype, m, k, n)
        # CPU-side transfers (operands that currently live on the GPU) are
        # blocking host copies: they add to the CPU time rather than overlap
        t_cpu = flops / r_c + self.transfer_time("d2h", cpu_fixed_bytes_d2h) \
            + self.transfer_time("d2h", sliced * cpu_bytes_d2h_per_unit) \
            + self.transfer_time("h2d", sliced * cpu_bytes_h2d_per_unit)
        details = {"flops": flops, "cpu_rate_gflops": r_c / 1e9}
        has_gpu = capabilities().has_cuda
        if not has_gpu:
            return Partition(t_cpu, float("inf"), float("inf"), 0.0, "cpu", details)
        r_g = self.gemm_rate("gpu", dtype, m, k, n)
        details["gpu_rate_gflops"] = r_g / 1e9

        def eff_rate(rate: float, bytes_per_unit: float, direction: str) -> float:
            """Compute rate limited by an overlapped per-slice transfer.

            Units are single rows but are moved in large blocks, so only the
            bandwidth term applies (the per-call latency is amortised).
            """
            if bytes_per_unit <= 0:
                return rate
            t_unit = bytes_per_unit / self.transfer_bandwidth(direction, pinned)
            return self.pipeline_rate(rate, unit_flops / t_unit)

        g_eff = eff_rate(eff_rate(r_g, gpu_bytes_h2d_per_unit, "h2d"), gpu_bytes_d2h_per_unit, "d2h")
        f_g = self.transfer_time("h2d", gpu_fixed_bytes_h2d, pinned)
        t_gpu = flops / g_eff + f_g + self.launch_overhead("gpu")
        keep_c, keep_g = self.retention()
        rc_h = r_c * keep_c
        rg_h = g_eff * keep_g
        f_c = self.transfer_time("d2h", cpu_fixed_bytes_d2h)
        # balance:  x*W/rg + Fg = (1-x)*W/rc + Fc
        x = (flops / rc_h + f_c - f_g) / (flops / rg_h + flops / rc_h)
        x = min(1.0, max(0.0, x))
        t_hybrid = max(x * flops / rg_h + f_g, (1.0 - x) * flops / rc_h + f_c) if 0 < x < 1 \
            else float("inf")
        details.update(gpu_effective_rate_gflops=g_eff / 1e9, cpu_retention=keep_c,
                       gpu_retention=keep_g, gpu_fixed_s=f_g)
        cands = {"cpu": t_cpu, "cuda": t_gpu, "hybrid": t_hybrid}
        cands = {k_: v for k_, v in cands.items() if k_ in allow}
        best_single = min((v for k_, v in cands.items() if k_ != "hybrid"), default=float("inf"))
        choice = min(cands, key=cands.get)  # type: ignore[arg-type]
        if choice == "hybrid" and best_single < float("inf") \
                and best_single / t_hybrid < self.hybrid_min_gain:
            choice = min((k_ for k_ in cands if k_ != "hybrid"), key=cands.get)  # type: ignore[arg-type]
        return Partition(t_cpu, t_gpu, t_hybrid, x, choice, details)

    # ---------------------------------------------------------------- learning
    def observe(self, kind: str, device: str, dtype: Any, predicted_s: float,
                actual_s: float, weight: float = 0.3) -> None:
        """Feed back a measurement (bounded EWMA of actual/predicted).

        Three guards keep one-off effects out of the model -- an unguarded
        version of this learner once slowed the modelled GPU rate by 3000x
        after a handful of tiny contractions whose wall time was all first-call
        kernel compilation and launch latency:

        * operations predicted to take less than ``observe_min_s`` teach
          nothing about throughput and are ignored;
        * a single observation moves the factor by at most 2x;
        * the accumulated factor stays within ``correction_bounds`` of the
          calibration (a larger discrepancy means the calibration is stale and
          should be re-run, not papered over).
        """
        if predicted_s < self.observe_min_s or actual_s <= 0:
            return
        key = (kind, device, np.dtype(dtype).name)
        ratio = min(2.0, max(0.5, actual_s / predicted_s))
        lo, hi = self.correction_bounds
        with self._lock:
            old = self._correction.get(key, 1.0)
            # the stored value multiplies *uncorrected* predictions
            target = old * ratio
            self._correction[key] = min(hi, max(lo, (1.0 - weight) * old + weight * target))
            self._samples[key] = self._samples.get(key, 0) + 1

    def corrections(self) -> dict[str, dict[str, float]]:
        with self._lock:
            return {"/".join(k): {"factor": v, "samples": self._samples.get(k, 0)}
                    for k, v in self._correction.items()}


_model: Optional[CostModel] = None
_model_lock = threading.Lock()


def get_cost_model() -> CostModel:
    """Process-wide cost model (runs a quick calibration on first use)."""
    global _model
    with _model_lock:
        if _model is None:
            _model = CostModel(load_calibration(auto_run=True))
        return _model


def set_cost_model(model: Optional[CostModel]) -> None:
    global _model
    with _model_lock:
        _model = model
