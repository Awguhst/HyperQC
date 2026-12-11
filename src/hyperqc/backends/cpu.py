"""CPU backend: NumPy + SciPy (multithreaded BLAS/LAPACK)."""
from __future__ import annotations

from typing import Any, Optional

import numpy as np
import scipy.linalg as sla

from ..kernels import contractions
from .base import Backend

__all__ = ["CPUBackend"]


def _is_cupy(a: Any) -> bool:
    return type(a).__module__.split(".")[0] == "cupy"


class CPUBackend(Backend):
    name = "cpu"
    device = "cpu"
    xp = np

    def is_native(self, a: Any) -> bool:
        return isinstance(a, np.ndarray)

    def asarray(self, a: Any, dtype: Any = None) -> np.ndarray:
        if _is_cupy(a):
            a = self.to_numpy(a)
        return np.asarray(a, dtype=dtype)

    def to_numpy(self, a: Any) -> np.ndarray:
        if _is_cupy(a):
            from ..memory.transfers import to_host

            return to_host(a)
        return np.asarray(a)

    def einsum(self, subscripts: str, *operands: Any) -> np.ndarray:
        ops = [self.asarray(op) for op in operands]
        return contractions.contract(np, subscripts, *ops)

    def eigh(self, a: Any, b: Optional[Any] = None) -> tuple[np.ndarray, np.ndarray]:
        a = self.asarray(a)
        if b is None:
            return sla.eigh(a, check_finite=False)
        return sla.eigh(a, self.asarray(b), check_finite=False)

    def cholesky(self, a: Any) -> np.ndarray:
        return sla.cholesky(self.asarray(a), lower=True, check_finite=False)

    def solve_triangular(self, l: Any, b: Any, lower: bool = True, trans: int = 0) -> np.ndarray:
        return sla.solve_triangular(self.asarray(l), self.asarray(b), lower=lower, trans=trans,
                                    check_finite=False)

    def solve(self, a: Any, b: Any, assume_a: str = "gen") -> np.ndarray:
        return sla.solve(self.asarray(a), self.asarray(b), assume_a=assume_a, check_finite=False)

    def svd(self, a: Any, full_matrices: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return sla.svd(self.asarray(a), full_matrices=full_matrices, check_finite=False)

    def free_bytes(self) -> int:
        from ..memory.allocator import get_memory_manager

        return get_memory_manager().available("ram")
