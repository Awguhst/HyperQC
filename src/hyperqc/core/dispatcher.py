"""The universal tensor backend: per-operation device selection.

:class:`Dispatcher` exposes the array operations of a backend but decides for
every call, from the cost model and the *current residency of the operands*,
whether to run on the CPU, on the GPU, or split across both::

    be = hyperqc.get_backend("auto")
    c = be.einsum("ijab,abkl->ijkl", a, b, device="auto", partition="auto",
                  memory="auto", precision="float64")

Results follow the operands: host inputs give a NumPy result, device inputs a
CuPy result (override with ``out="host"`` / ``out="device"``).  Reduced
precision is never chosen here on its own -- ``precision`` must be requested.
"""
from __future__ import annotations

import threading
import time
from typing import Any, Optional

import numpy as np

from ..backends import array_device, get_cpu_backend, get_cuda_backend
from ..config import get_config
from ..errors import HyperQCMemoryError
from ..kernels import contractions as ctr
from ..memory.allocator import get_memory_manager
from ..memory.transfers import to_device, to_host
from .cost_model import Partition, get_cost_model
from .profiler import get_profiler
from .scheduler import Job, PartitionResult, make_row_jobs, run_partitioned

__all__ = ["Dispatcher", "get_dispatcher"]

_DEVICE_POLICIES = ("auto", "cpu", "cuda", "hybrid")


class Dispatcher:
    name = "auto"

    def __init__(self, default_device: str = "auto") -> None:
        if default_device not in _DEVICE_POLICIES:
            raise ValueError(f"unknown device policy {default_device!r}")
        self.default_device = default_device
        self.cpu = get_cpu_backend()
        self.last_partition: Optional[PartitionResult] = None
        self.last_plan: Optional[Partition] = None

    # ------------------------------------------------------------------ helpers
    @property
    def cuda(self) -> Any:
        return get_cuda_backend()

    def _policy(self, device: Optional[str]) -> str:
        device = device or self.default_device
        if device == "auto" and get_config().device != "auto":
            device = get_config().device
        if device not in _DEVICE_POLICIES:
            raise ValueError(f"unknown device policy {device!r}")
        if device in ("cuda", "hybrid") and self.cuda is None:
            raise RuntimeError(f"device={device!r} requested but no usable CUDA device exists")
        if device == "auto" and self.cuda is None:
            return "cpu"
        return device

    @staticmethod
    def _out_location(operands: tuple[Any, ...], out: str) -> str:
        if out in ("host", "device"):
            return out
        return "device" if any(array_device(o) == "gpu" for o in operands) else "host"

    def _cast(self, operands: tuple[Any, ...], precision: Optional[str]) -> tuple[Any, ...]:
        if precision in (None, "auto", "native"):
            return operands
        dt = np.dtype(precision)
        res = []
        for o in operands:
            if o.dtype.kind == "c":
                tgt = np.dtype("complex64") if dt == np.float32 else np.dtype("complex128")
            else:
                tgt = dt
            res.append(o if o.dtype == tgt else o.astype(tgt))
        return tuple(res)

    def _finish(self, result: Any, where: str) -> Any:
        if where == "host":
            return self.cpu.to_numpy(result)
        return self.cuda.asarray(result) if self.cuda is not None else result

    # ------------------------------------------------------------------- einsum
    def einsum(self, subscripts: str, *operands: Any, device: Optional[str] = None,
               partition: str = "auto", memory: str = "auto",
               precision: Optional[str] = None, out: str = "auto") -> Any:
        """Einstein summation with adaptive placement.

        ``partition``: ``"auto"`` (split across CPU+GPU when predicted to
        help), ``"none"`` (single device), or ``"force"`` (always split, for
        testing).  ``memory``: ``"auto"`` tiles GPU work to the VRAM budget and
        falls back to the CPU when even that does not fit; ``"incore"`` skips
        the pre-checks.
        """
        policy = self._policy(device)
        # describes the split of *this* call only (None when nothing was split)
        self.last_partition = None
        operands = self._cast(tuple(operands), precision)
        where = self._out_location(operands, out)
        shapes = [o.shape for o in operands]
        inputs, out_idx, sizes = ctr.parse_subscripts(subscripts, shapes)
        prof = get_profiler()
        if policy == "cpu":
            with prof.region("einsum:cpu", device="cpu"):
                return self._finish(self.cpu.einsum(subscripts, *operands), where)
        if len(operands) != 2:
            return self._einsum_multi(subscripts, operands, inputs, out_idx, sizes, policy,
                                      partition, memory, where)
        return self._contract_pair(operands[0], inputs[0], operands[1], inputs[1], out_idx,
                                   sizes, policy, partition, memory, where)

    def _einsum_multi(self, subscripts: str, operands: tuple[Any, ...], inputs: list[str],
                      out_idx: str, sizes: dict[str, int], policy: str, partition: str,
                      memory: str, where: str) -> Any:
        if len(operands) == 1:
            be = self.cuda if array_device(operands[0]) == "gpu" else self.cpu
            return self._finish(be.einsum(subscripts, *operands), where)
        # the pre-reduction of lone indices is done by the single-device path;
        # here every pairwise step is dispatched on its own
        plan = ctr.plan_path(inputs, out_idx, sizes)
        ops = list(operands)
        terms = list(inputs)
        for step, (i, j, a_idx, b_idx, r_idx) in enumerate(plan.steps):
            last = step == len(plan.steps) - 1
            res = self._contract_pair(ops[i], a_idx, ops[j], b_idx, r_idx, sizes, policy,
                                      partition, memory, where if last else "auto")
            ops = [o for k, o in enumerate(ops) if k not in (i, j)] + [res]
            terms = [t for k, t in enumerate(terms) if k not in (i, j)] + [r_idx]
        res = ops[0]
        if terms[0] != out_idx:
            be = self.cuda if array_device(res) == "gpu" else self.cpu
            res = be.einsum(f"{terms[0]}->{out_idx}", res)
        return self._finish(res, where)

    # -------------------------------------------------------- pairwise dispatch
    def _contract_pair(self, a: Any, a_idx: str, b: Any, b_idx: str, out_idx: str,
                       sizes: dict[str, int], policy: str, partition: str, memory: str,
                       where: str) -> Any:
        prof = get_profiler()
        spec = ctr.pair_spec(a_idx, b_idx, out_idx, sizes)
        cuda = self.cuda
        dtype = np.result_type(a.dtype, b.dtype)
        if not spec.simple or cuda is None:
            be = cuda if (policy == "cuda" and cuda is not None) else self.cpu
            if policy in ("auto", "hybrid") and cuda is not None \
                    and array_device(a) == "gpu" and array_device(b) == "gpu":
                be = cuda
            with prof.region(f"einsum:{be.name}", device=be.device, sync=be is cuda):
                return self._finish(be.einsum(f"{a_idx},{b_idx}->{out_idx}", a, b), where)

        m, k, n = spec.gemm_dims()
        item = dtype.itemsize
        a_gpu, b_gpu = array_device(a) == "gpu", array_device(b) == "gpu"
        out_bytes = m * n * item
        a_bytes, b_bytes = m * k * item, k * n * item
        # slice along the rows of the larger operand, keep the smaller one resident
        slice_a = a_bytes >= b_bytes
        rows = m if slice_a else n
        shared_bytes = b_bytes if slice_a else a_bytes
        sliced_host = not (a_gpu if slice_a else b_gpu)
        shared_host = not (b_gpu if slice_a else a_gpu)
        per_row_in = (k if slice_a else k) * item
        per_row_out = (n if slice_a else m) * item
        model = get_cost_model()
        allow: tuple[str, ...] = {"auto": ("cpu", "cuda", "hybrid"), "cuda": ("cuda",),
                                  "hybrid": ("hybrid", "cuda", "cpu")}[policy]
        if partition == "none":
            allow = tuple(x for x in allow if x != "hybrid") or ("cuda",)
        plan = model.plan_gemm_partition(
            dtype, m, k, n, sliced=rows,
            gpu_fixed_bytes_h2d=shared_bytes if shared_host else 0.0,
            gpu_bytes_h2d_per_unit=per_row_in if sliced_host else 0.0,
            gpu_bytes_d2h_per_unit=per_row_out if where == "host" else 0.0,
            cpu_fixed_bytes_d2h=0.0 if shared_host else shared_bytes,
            cpu_bytes_d2h_per_unit=0.0 if sliced_host else per_row_in,
            cpu_bytes_h2d_per_unit=per_row_out if where == "device" else 0.0,
            pinned=False, allow=allow)
        choice = plan.choice
        if policy == "hybrid" or partition == "force":
            choice = "hybrid"
        # memory pre-check for whole-operand GPU execution
        mgr = get_memory_manager()
        need_gpu = (0 if a_gpu else a_bytes) + (0 if b_gpu else b_bytes) + out_bytes
        fits_gpu = memory == "incore" or mgr.can_reserve("vram", int(1.15 * need_gpu))
        if choice == "cuda" and not fits_gpu:
            # tile through the GPU (hybrid machinery with the CPU switched off)
            choice = "cuda-tiled"
        self.last_plan = plan
        prof.record_decision("einsum", choice, expr=f"{a_idx},{b_idx}->{out_idx}",
                             gemm=(m, k, n), dtype=dtype.name, t_cpu=plan.t_cpu,
                             t_gpu=plan.t_gpu, t_hybrid=plan.t_hybrid,
                             predicted_gpu_fraction=plan.gpu_fraction)
        t0 = time.perf_counter()
        try:
            if choice == "cpu":
                with prof.region("einsum:cpu", device="cpu"):
                    res = ctr.contract_pair(np, self.cpu.asarray(a), a_idx, self.cpu.asarray(b),
                                            b_idx, out_idx, sizes)
                model.observe("gemm", "cpu", dtype, plan.t_cpu, time.perf_counter() - t0)
                return self._finish(res, where)
            if choice == "cuda":
                with prof.region("einsum:cuda", device="gpu"):
                    res = cuda.contract_pair(cuda.asarray(a), a_idx, cuda.asarray(b), b_idx,
                                             out_idx)
                    res = self._finish(res, where)
                    cuda.synchronize()
                model.observe("gemm", "gpu", dtype, plan.t_gpu, time.perf_counter() - t0)
                return res
        except HyperQCMemoryError:
            prof.record_decision("einsum", "oom-retry-tiled", expr=f"{a_idx},{b_idx}->{out_idx}")
            choice = "cuda-tiled"
        return self._contract_sliced(a, b, spec, slice_a, with_cpu=(choice == "hybrid"),
                                     plan=plan, where=where)

    # ------------------------------------------------------- sliced execution
    def _contract_sliced(self, a: Any, b: Any, spec: ctr.PairSpec, slice_a: bool,
                         with_cpu: bool, plan: Partition, where: str) -> Any:
        """Row-sliced GEMM shared between a CPU and a GPU worker.

        The contraction is brought to matrix form ``C = A @ B``.  If B is the
        larger operand the transposed problem ``C^T = B^T @ A^T`` is used so
        that the *larger* matrix is always the one cut into row blocks and the
        smaller one stays resident on both devices.
        """
        cuda = self.cuda
        cp = cuda.cp
        cpu = self.cpu
        model = get_cost_model()
        mgr = get_memory_manager()
        dtype = np.result_type(a.dtype, b.dtype)
        m, k, n = spec.gemm_dims()
        # host matrix views (the host copy is the authoritative one here)
        am = ctr.as_matrix_a(np, cpu.asarray(a).astype(dtype, copy=False), spec)   # (m, k)
        bm = ctr.as_matrix_b(np, cpu.asarray(b).astype(dtype, copy=False), spec)   # (k, n)
        cm = np.empty((m, n), dtype=dtype)
        if slice_a:
            big, small, out_view = am, bm, cm                 # C[r] = A[r] @ B
        else:
            big, small, out_view = bm.T, am.T, cm.T           # C^T[r] = B^T[r] @ A^T
        rows, inner = big.shape
        cols = small.shape[1]
        item = dtype.itemsize
        # block size: bounded by VRAM (block in + block out + shared), and small
        # enough that the queue can balance (>= 12 jobs when the work allows)
        shared_bytes = small.nbytes
        avail = mgr.available("vram")
        per_row = (inner + cols) * item
        budget_rows = int(max(1, (0.6 * avail - shared_bytes) // max(1, 2 * per_row)))
        if shared_bytes > 0.5 * avail:
            raise HyperQCMemoryError(
                f"sliced contraction: the resident operand ({shared_bytes / 2**20:.0f} MiB) does "
                f"not fit the VRAM budget ({avail / 2**20:.0f} MiB available)")
        unit = 2.0 * inner * cols
        # aim for jobs of >= ~25 ms on the faster device so launch/transfer
        # latency stays negligible, but keep at least 12 jobs for balancing
        rate = max(model.gemm_rate("gpu", dtype, m, k, n), model.gemm_rate("cpu", dtype, m, k, n))
        min_rows = int(max(1, 0.025 * rate / max(unit, 1.0)))
        n_jobs = max(1, min(64, rows // max(1, min_rows)))
        if n_jobs >= 12:
            n_jobs = max(12, n_jobs // 2 * 2)
        step_rows = min(budget_rows, max(min_rows, -(-rows // n_jobs)))
        jobs = make_row_jobs(rows, unit, max(1, -(-rows // step_rows)))
        if with_cpu and len(jobs) < 4:
            # too little work to balance: a split would only add overhead
            with_cpu = False
            if plan.t_cpu < plan.t_gpu:
                get_profiler().record_decision("einsum", "cpu-too-small-for-hybrid")
                np.matmul(am, bm, out=cm)
                return self._finish(ctr.matrix_to_output(np, cm, spec), where)
            get_profiler().record_decision("einsum", "cuda-too-small-for-hybrid")
        state: dict[str, Any] = {}

        def gpu_setup() -> None:
            state["small"] = to_device(np.ascontiguousarray(small))

        def gpu_teardown() -> None:
            state.pop("small", None)

        def gpu_fn(job: Job) -> None:
            lo, hi = job.payload
            blk = to_device(np.ascontiguousarray(big[lo:hi]))
            res = cuda.guard(lambda: cp.matmul(blk, state["small"]), "sliced GEMM block")
            out_view[lo:hi] = to_host(res)

        def cpu_fn(job: Job) -> None:
            lo, hi = job.payload
            np.matmul(big[lo:hi], small, out=out_view[lo:hi])

        rates = {"cpu": model.gemm_rate("cpu", dtype, m, k, n) * (model.retention()[0] if with_cpu else 1.0),
                 "gpu": model.gemm_rate("gpu", dtype, m, k, n)}
        res = run_partitioned(jobs, cpu_fn if with_cpu else None, gpu_fn, rates,
                              name="einsum:hybrid" if with_cpu else "einsum:cuda-tiled",
                              predicted_gpu_fraction=plan.gpu_fraction if with_cpu else 1.0,
                              gpu_setup=gpu_setup, gpu_teardown=gpu_teardown)
        if res.gpu_failed and not with_cpu:
            # nothing ran on the CPU and the GPU gave up: finish on the CPU
            get_profiler().record_decision("einsum", "cpu-after-gpu-oom", error=res.gpu_error)
            np.matmul(am, bm, out=cm)
        elif res.gpu_failed:
            get_profiler().record_decision("einsum", "cpu-finished-after-gpu-oom",
                                           error=res.gpu_error)
        self.last_partition = res
        out = ctr.matrix_to_output(np, cm, spec)
        return self._finish(out, where)

    # ------------------------------------------------------------------- matmul
    def matmul(self, a: Any, b: Any, device: Optional[str] = None, partition: str = "auto",
               memory: str = "auto", precision: Optional[str] = None, out: str = "auto") -> Any:
        if a.ndim != 2 or b.ndim != 2:
            be = self.cuda if (array_device(a) == "gpu" and self.cuda is not None) else self.cpu
            return be.matmul(a, b)
        return self.einsum("ij,jk->ik", a, b, device=device, partition=partition, memory=memory,
                           precision=precision, out=out)

    def tensordot(self, a: Any, b: Any, axes: Any = 2, **kw: Any) -> Any:
        if isinstance(axes, int):
            ax_a = list(range(a.ndim - axes, a.ndim))
            ax_b = list(range(axes))
        else:
            ax_a, ax_b = axes
            ax_a = [ax_a] if isinstance(ax_a, int) else list(ax_a)
            ax_b = [ax_b] if isinstance(ax_b, int) else list(ax_b)
        sym = iter("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ")
        ia = [next(sym) for _ in range(a.ndim)]
        ib = [next(sym) for _ in range(b.ndim)]
        for x, y in zip(ax_a, ax_b):
            ib[y] = ia[x]
        out_idx = [c for i, c in enumerate(ia) if i not in [x % a.ndim for x in ax_a]] + \
                  [c for i, c in enumerate(ib) if i not in [y % b.ndim for y in ax_b]]
        return self.einsum(f"{''.join(ia)},{''.join(ib)}->{''.join(out_idx)}", a, b, **kw)

    # ------------------------------------------------------ dense factorisations
    def _dense_backend(self, kind: str, a: Any, device: Optional[str], extra_bytes: int = 0) -> Any:
        policy = self._policy(device)
        cuda = self.cuda
        if policy == "cpu" or cuda is None:
            return self.cpu
        if policy == "cuda":
            return cuda
        n = a.shape[-1]
        model = get_cost_model()
        on_gpu = array_device(a) == "gpu"
        t_cpu = model.dense_time(kind, "cpu", a.dtype, n) + (
            model.transfer_time("d2h", a.nbytes) if on_gpu else 0.0)
        t_gpu = model.dense_time(kind, "gpu", a.dtype, n) + (
            0.0 if on_gpu else model.transfer_time("h2d", a.nbytes) + model.transfer_time(
                "d2h", a.nbytes + extra_bytes))
        # cuSOLVER needs workspace of a few matrix sizes
        fits = get_memory_manager().can_reserve("vram", 4 * a.nbytes)
        choice = cuda if (t_gpu < t_cpu and fits) else self.cpu
        get_profiler().record_decision(kind, choice.name, n=int(n), t_cpu=t_cpu, t_gpu=t_gpu,
                                       fits_vram=bool(fits))
        return choice

    def _run_dense(self, kind: str, a: Any, device: Optional[str], fn: Any) -> Any:
        be = self._dense_backend(kind, a, device)
        prof = get_profiler()
        where = "device" if array_device(a) == "gpu" else "host"
        t0 = time.perf_counter()
        try:
            with prof.region(f"{kind}:{be.name}", device=be.device, sync=be.device == "gpu"):
                res = fn(be)
        except HyperQCMemoryError:
            prof.record_decision(kind, "cpu-after-gpu-oom")
            be = self.cpu
            with prof.region(f"{kind}:cpu", device="cpu"):
                res = fn(be)
        get_cost_model().observe(kind, be.device, a.dtype,
                                 get_cost_model().dense_time(kind, be.device, a.dtype, a.shape[-1]),
                                 time.perf_counter() - t0)
        if isinstance(res, tuple):
            return tuple(self._finish(r, where) for r in res)
        return self._finish(res, where)

    def eigh(self, a: Any, b: Optional[Any] = None, device: Optional[str] = None) -> tuple[Any, Any]:
        return self._run_dense("eigh", a, device, lambda be: be.eigh(a, b))

    def cholesky(self, a: Any, device: Optional[str] = None) -> Any:
        return self._run_dense("cholesky", a, device, lambda be: be.cholesky(a))

    def solve(self, a: Any, b: Any, assume_a: str = "gen", device: Optional[str] = None) -> Any:
        return self._run_dense("cholesky" if assume_a == "pos" else "eigh", a, device,
                               lambda be: be.solve(a, b, assume_a=assume_a))

    def solve_triangular(self, l: Any, b: Any, lower: bool = True, trans: int = 0,
                         device: Optional[str] = None) -> Any:
        return self._run_dense("cholesky", l, device,
                               lambda be: be.solve_triangular(l, b, lower=lower, trans=trans))

    def svd(self, a: Any, full_matrices: bool = False, device: Optional[str] = None) -> Any:
        return self._run_dense("eigh", a, device, lambda be: be.svd(a, full_matrices=full_matrices))

    # ---------------------------------------------------------------- utilities
    def asarray(self, a: Any, device: str = "host", dtype: Any = None) -> Any:
        if device == "device":
            return self.cuda.asarray(a, dtype=dtype)
        return self.cpu.asarray(a, dtype=dtype)

    def to_numpy(self, a: Any) -> np.ndarray:
        return self.cpu.to_numpy(a)

    def synchronize(self) -> None:
        if self.cuda is not None:
            self.cuda.synchronize()


_dispatchers: dict[str, Dispatcher] = {}
_lock = threading.Lock()


def get_dispatcher(default_device: str = "auto") -> Dispatcher:
    with _lock:
        d = _dispatchers.get(default_device)
        if d is None:
            d = _dispatchers[default_device] = Dispatcher(default_device)
        return d
