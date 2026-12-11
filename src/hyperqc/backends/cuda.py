"""CUDA backend: CuPy on top of cuBLAS / cuSOLVER / cuTENSOR.

This module is only imported when a usable device exists; nothing here fakes
GPU execution -- if CuPy cannot run, :func:`hyperqc.backends.get_cuda_backend`
returns ``None`` and callers must use another backend.
"""
from __future__ import annotations

import threading
from typing import Any, Callable, Optional, TypeVar

import numpy as np

from ..errors import HyperQCMemoryError
from ..hardware.calibration import gpu_wait
from ..hardware.discovery import cupy_or_none
from ..kernels import contractions
from .base import Backend

__all__ = ["CUDABackend"]

T = TypeVar("T")


class CUDABackend(Backend):
    name = "cuda"
    device = "gpu"

    def __init__(self) -> None:
        cp = cupy_or_none()
        if cp is None:
            raise RuntimeError("no usable CUDA device / CuPy installation")
        self.xp = cp
        self.cp = cp
        self._cutensor_mod: Any = None
        self._cutensor_checked = False
        self._cutensor_lock = threading.Lock()

    @property
    def _cutensor(self) -> Any:
        """``cupyx.cutensor`` once it has passed a self-test, otherwise ``None``.

        Probed on first use, not when the backend is created: the first
        cuTENSOR call adds about 0.7 GB of resident host memory (measured:
        0.50 -> 1.21 GB), and the MP2 and CCSD kernels never call it.  PySCF
        sizes its work blocks from ``max_memory`` minus the resident set, so
        memory that HyperQC makes resident slows PySCF's CPU code down.
        """
        if not self._cutensor_checked:
            with self._cutensor_lock:
                if not self._cutensor_checked:
                    self._cutensor_mod = self._probe_cutensor()
                    self._cutensor_checked = True
        return self._cutensor_mod

    def _probe_cutensor(self) -> Any:
        cp = self.cp
        try:
            from cupyx import cutensor as _ct

            # a broken cuTENSOR install must not surface in the middle of a contraction
            a = cp.ones((2, 3), dtype=np.float64)
            b = cp.ones((3, 2), dtype=np.float64)
            out = cp.empty((2, 2), dtype=np.float64)
            _ct.contraction(1.0, a, "ij", b, "jk", 0.0, out, "ik")
            if abs(float(out[0, 0]) - 3.0) < 1e-12:
                return _ct
        except Exception:  # noqa: BLE001
            pass
        return None

    @property
    def has_cutensor(self) -> bool:
        """Whether cuTENSOR is usable (runs the self-test on first call)."""
        return self._cutensor is not None

    # -- data movement -----------------------------------------------------
    def is_native(self, a: Any) -> bool:
        return isinstance(a, self.cp.ndarray)

    def asarray(self, a: Any, dtype: Any = None) -> Any:
        if isinstance(a, self.cp.ndarray):
            return a if dtype is None or a.dtype == dtype else a.astype(dtype)
        from ..memory.transfers import to_device

        return to_device(np.asarray(a), dtype=dtype)

    def to_numpy(self, a: Any) -> np.ndarray:
        if isinstance(a, self.cp.ndarray):
            from ..memory.transfers import to_host

            return to_host(a)
        return np.asarray(a)

    # -- OOM handling ------------------------------------------------------
    def guard(self, fn: Callable[[], T], what: str = "operation") -> T:
        """Run ``fn``; on device OOM release cached pool blocks and retry once.

        A second failure raises :class:`HyperQCMemoryError`, which the
        dispatcher turns into tiling or a CPU fallback -- never a crash.
        """
        cp = self.cp
        try:
            return fn()
        except cp.cuda.memory.OutOfMemoryError:
            cp.get_default_memory_pool().free_all_blocks()
            try:
                return fn()
            except cp.cuda.memory.OutOfMemoryError as exc:
                cp.get_default_memory_pool().free_all_blocks()
                raise HyperQCMemoryError(f"GPU out of memory during {what}: {exc}") from exc

    # -- algebra -----------------------------------------------------------
    def einsum(self, subscripts: str, *operands: Any) -> Any:
        ops = [self.asarray(op) for op in operands]
        return self.guard(lambda: contractions.contract(
            self.cp, subscripts, *ops, cutensor=self._cutensor), f"einsum '{subscripts}'")

    def contract_pair(self, a: Any, a_idx: str, b: Any, b_idx: str, out_idx: str) -> Any:
        return self.guard(lambda: contractions.contract_pair(
            self.cp, a, a_idx, b, b_idx, out_idx, cutensor=self._cutensor), "contraction")

    def eigh(self, a: Any, b: Optional[Any] = None) -> tuple[Any, Any]:
        cp = self.cp
        a = self.asarray(a)
        if b is None:
            return self.guard(lambda: cp.linalg.eigh(a), "eigh")
        b = self.asarray(b)

        def _gen() -> tuple[Any, Any]:
            # reduce A x = e B x to standard form with the Cholesky factor of B
            from cupyx.scipy.linalg import solve_triangular

            l = cp.linalg.cholesky(b)
            tmp = solve_triangular(l, a, lower=True)              # L^-1 A
            a_std = solve_triangular(l, tmp.T, lower=True).T      # L^-1 A L^-T
            a_std = 0.5 * (a_std + a_std.T)
            w, y = cp.linalg.eigh(a_std)
            x = solve_triangular(l, y, lower=True, trans="T")     # L^-T y
            return w, x
        return self.guard(_gen, "generalised eigh")

    def cholesky(self, a: Any) -> Any:
        a = self.asarray(a)
        return self.guard(lambda: self.cp.linalg.cholesky(a), "cholesky")

    def solve_triangular(self, l: Any, b: Any, lower: bool = True, trans: int = 0) -> Any:
        from cupyx.scipy.linalg import solve_triangular

        l, b = self.asarray(l), self.asarray(b)
        return self.guard(lambda: solve_triangular(l, b, lower=lower, trans=trans),
                          "triangular solve")

    def solve(self, a: Any, b: Any, assume_a: str = "gen") -> Any:
        cp = self.cp
        a, b = self.asarray(a), self.asarray(b)
        if assume_a == "pos":
            def _pos() -> Any:
                from cupyx.scipy.linalg import solve_triangular

                l = cp.linalg.cholesky(a)
                y = solve_triangular(l, b, lower=True)
                return solve_triangular(l, y, lower=True, trans="T")
            return self.guard(_pos, "solve(pos)")
        return self.guard(lambda: cp.linalg.solve(a, b), "solve")

    def svd(self, a: Any, full_matrices: bool = False) -> tuple[Any, Any, Any]:
        a = self.asarray(a)
        return self.guard(lambda: self.cp.linalg.svd(a, full_matrices=full_matrices), "svd")

    # -- execution control -------------------------------------------------
    def synchronize(self, expected_s: float = 0.0) -> None:
        gpu_wait(self.cp.cuda.get_current_stream(), expected_s)

    def free_bytes(self) -> int:
        from ..memory.allocator import get_memory_manager

        return get_memory_manager().available("vram")
