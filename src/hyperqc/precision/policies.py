"""Numerical precision policies.

A policy states which parts of a calculation may leave float64 and how the
resulting error is controlled.  The rules that never change:

* ``strict`` is the default and is float64 end to end.
* Reduced precision is only ever applied to *bulk* tensor arithmetic (large
  GEMMs).  Integrals, metric decompositions, orbital energies, energy
  denominators and every accumulation into an energy stay float64.
* Reduced precision is never silent: the result records what was done, the
  error is measured against float64 on a sample, and ``balanced`` reverts to
  float64 automatically when the measured error exceeds its tolerance.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

from ..config import get_config

__all__ = ["PrecisionPolicy", "get_policy", "POLICIES"]


@dataclass(frozen=True)
class PrecisionPolicy:
    name: str
    #: element type of large GPU GEMMs
    gpu_gemm_dtype: Any
    #: element type of large CPU GEMMs
    cpu_gemm_dtype: Any
    #: compare a sample of the reduced-precision results with float64
    verify: bool
    #: absolute tolerance (Hartree) on the estimated error of a total energy
    energy_tol: float
    #: recompute in float64 when the estimate exceeds ``energy_tol``
    auto_revert: bool
    #: iterative methods: converge in reduced precision, then polish in float64
    final_fp64_iterations: int = 1

    @property
    def reduced(self) -> bool:
        return np.dtype(self.gpu_gemm_dtype) != np.float64 \
            or np.dtype(self.cpu_gemm_dtype) != np.float64


POLICIES: dict[str, PrecisionPolicy] = {
    # reference behaviour
    "strict": PrecisionPolicy("strict", np.float64, np.float64, verify=False,
                              energy_tol=0.0, auto_revert=False, final_fp64_iterations=0),
    # float32 bulk GEMMs on the GPU, float64 everywhere else, sampled float64
    # verification, automatic revert
    "balanced": PrecisionPolicy("balanced", np.float32, np.float64, verify=True,
                                energy_tol=1e-6, auto_revert=True, final_fp64_iterations=1),
    # as balanced but with a looser tolerance and no automatic revert: the
    # measured error is reported (and warned about) but accepted
    "experimental_fast": PrecisionPolicy("experimental_fast", np.float32, np.float64, verify=True,
                                         energy_tol=1e-4, auto_revert=False,
                                         final_fp64_iterations=0),
}


def get_policy(mode: Optional[str] = None) -> PrecisionPolicy:
    """Policy for ``mode`` (default: the configured mode, honouring the
    ``mixed_precision`` shorthand).  ``tuning['energy_tol']`` overrides the
    tolerance of the reduced-precision policies."""
    cfg = get_config()
    name = mode or cfg.effective_precision
    try:
        pol = POLICIES[name]
    except KeyError:
        raise ValueError(f"unknown precision mode {name!r}; choose from {sorted(POLICIES)}") from None
    tol = cfg.tuning.get("energy_tol")
    if tol is not None and pol.reduced:
        from dataclasses import replace

        pol = replace(pol, energy_tol=float(tol))
    return pol
