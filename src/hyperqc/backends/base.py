"""Backend abstraction.

A backend is a thin, explicit adapter around one array library on one device.
It carries no scheduling logic -- that lives in :mod:`hyperqc.core` -- and it
is deliberately small: only the operations the method adapters need.
"""
from __future__ import annotations

import abc
from typing import Any, Optional, Sequence

import numpy as np

__all__ = ["Backend"]


class Backend(abc.ABC):
    #: "cpu" or "cuda"
    name: str = "base"
    #: device label used by the profiler ("cpu" / "gpu")
    device: str = "cpu"
    #: the array module (``numpy`` or ``cupy``)
    xp: Any = np

    # -- data movement -----------------------------------------------------
    @abc.abstractmethod
    def is_native(self, a: Any) -> bool:
        """True if ``a`` already lives on this backend's device."""

    @abc.abstractmethod
    def asarray(self, a: Any, dtype: Any = None) -> Any:
        """Return ``a`` on this backend's device (no copy if already there)."""

    @abc.abstractmethod
    def to_numpy(self, a: Any) -> np.ndarray:
        """Return ``a`` as a host NumPy array."""

    def empty(self, shape: Sequence[int], dtype: Any = np.float64) -> Any:
        return self.xp.empty(tuple(shape), dtype=dtype)

    def zeros(self, shape: Sequence[int], dtype: Any = np.float64) -> Any:
        return self.xp.zeros(tuple(shape), dtype=dtype)

    # -- BLAS-3 / tensor algebra ------------------------------------------
    def matmul(self, a: Any, b: Any, out: Any = None) -> Any:
        if out is None:
            return self.xp.matmul(a, b)
        return self.xp.matmul(a, b, out=out)

    @abc.abstractmethod
    def einsum(self, subscripts: str, *operands: Any) -> Any:
        ...

    def tensordot(self, a: Any, b: Any, axes: Any = 2) -> Any:
        return self.xp.tensordot(a, b, axes=axes)

    # -- dense factorisations ---------------------------------------------
    @abc.abstractmethod
    def eigh(self, a: Any, b: Optional[Any] = None) -> tuple[Any, Any]:
        """Symmetric (generalised if ``b`` is given) eigen-decomposition."""

    @abc.abstractmethod
    def cholesky(self, a: Any) -> Any:
        """Lower Cholesky factor."""

    @abc.abstractmethod
    def solve_triangular(self, l: Any, b: Any, lower: bool = True, trans: int = 0) -> Any:
        ...

    @abc.abstractmethod
    def solve(self, a: Any, b: Any, assume_a: str = "gen") -> Any:
        ...

    @abc.abstractmethod
    def svd(self, a: Any, full_matrices: bool = False) -> tuple[Any, Any, Any]:
        ...

    # -- execution control -------------------------------------------------
    def synchronize(self, expected_s: float = 0.0) -> None:
        """Block until all queued work on this device has finished."""

    def free_bytes(self) -> int:
        """Memory currently obtainable on this device without exceeding the budget."""
        return 0
