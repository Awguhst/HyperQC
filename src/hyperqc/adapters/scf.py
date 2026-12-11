"""Mean-field adapter: measured delegation to GPU4PySCF.

GPU4PySCF already contains a mature GPU implementation of the HF/DFT
integral and exchange-correlation kernels.  HyperQC does not rewrite it;
instead the SCF adapter

* decides per calculation whether the GPU implementation or stock PySCF is
  expected to be faster (small systems are faster on the CPU: every GPU SCF
  pays a fixed kernel-launch and transfer cost),
* runs the chosen implementation,
* copies the converged quantities back into a PySCF-compatible object with
  NumPy attributes, so that any post-HF method -- accelerated or not -- can be
  started from it unchanged.

Status in the compatibility matrix: "GPU4PySCF delegated" (or "CPU fallback"
when GPU4PySCF / a GPU is not available).
"""
from __future__ import annotations

import threading
import time
import warnings
from typing import Any, Optional

from ..config import get_config
from ..core.profiler import get_profiler
from ..errors import HyperQCFallbackWarning
from ..hardware.discovery import cupy_or_none

__all__ = ["wrap", "gpu4pyscf_available", "DELEGATE_MIN_NAO"]

#: Below this number of basis functions ``device="auto"`` keeps the SCF on the
#: CPU.  Measured on the reference machine (see BENCHMARK_RESULTS.md, "SCF
#: delegation crossover"); override with ``configure(tuning={"scf_delegate_min_nao": n})``.
DELEGATE_MIN_NAO = 150

_COPY_BACK = ("converged", "e_tot", "mo_energy", "mo_coeff", "mo_occ", "cycles", "scf_summary")
_OWN_KEYS = ("hyperqc_device", "hyperqc_precision", "hyperqc_info")

_g4_state: Optional[bool] = None
_cls_cache: dict[type, type] = {}
_cls_lock = threading.Lock()


def gpu4pyscf_available() -> bool:
    """True if GPU4PySCF imports and a CUDA device is usable (probed once)."""
    global _g4_state
    if _g4_state is None:
        ok = False
        if cupy_or_none() is not None:
            try:
                import gpu4pyscf  # noqa: F401

                ok = True
            except Exception:  # noqa: BLE001 - missing wheel, missing CUDA libraries, ...
                ok = False
        _g4_state = ok
    return _g4_state


class _DelegatingSCF:
    """Mixin placed in front of a PySCF SCF class."""

    _hyperqc_adapter = True
    _hyperqc_base: type = object

    def _hyperqc_plain(self) -> Any:
        plain = self.view(self._hyperqc_base)       # type: ignore[attr-defined]
        for key in _OWN_KEYS:
            plain.__dict__.pop(key, None)
        return plain

    def _hyperqc_decide(self) -> tuple[str, str]:
        cfg = get_config()
        device = self.hyperqc_device or cfg.device   # type: ignore[attr-defined]
        if device == "cpu":
            return "pyscf", "device='cpu'"
        if not cfg.allow_gpu4pyscf:
            return "pyscf", "allow_gpu4pyscf=False"
        if not gpu4pyscf_available():
            return "pyscf", "GPU4PySCF or a CUDA device is not available"
        nao = self.mol.nao_nr()                      # type: ignore[attr-defined]
        if device == "auto":
            min_nao = int(cfg.tuning.get("scf_delegate_min_nao", DELEGATE_MIN_NAO))
            if nao < min_nao:
                return "pyscf", f"{nao} basis functions < measured GPU crossover ({min_nao})"
        return "gpu4pyscf", f"{nao} basis functions"

    def scf(self, dm0: Any = None, **kwargs: Any) -> Any:
        prof = get_profiler()
        choice, why = self._hyperqc_decide()
        gmf = None
        if choice == "gpu4pyscf":
            try:
                gmf = self._hyperqc_plain().to_gpu()
            except Exception as exc:  # noqa: BLE001 - method not implemented by GPU4PySCF
                choice, why = "pyscf", f"GPU4PySCF cannot run this object ({type(exc).__name__}: {exc})"
        prof.record_decision("scf", choice, reason=why)
        self.hyperqc_info = {"engine": choice, "reason": why}   # type: ignore[attr-defined]
        if gmf is None:
            requested = self.hyperqc_device or get_config().device   # type: ignore[attr-defined]
            if requested in ("cuda", "hybrid"):
                prof.record_fallback(type(self).__name__, why, "pyscf")
                if get_config().warn_on_fallback:
                    warnings.warn(f"HyperQC: SCF runs on stock PySCF ({why}).",
                                  HyperQCFallbackWarning, stacklevel=3)
            t0 = time.perf_counter()
            with prof.region("scf:pyscf", device="cpu"):
                out = super().scf(dm0, **kwargs)     # type: ignore[misc]
            self.hyperqc_info["seconds"] = time.perf_counter() - t0   # type: ignore[attr-defined]
            return out
        cp = cupy_or_none()
        t0 = time.perf_counter()
        with prof.region("scf:gpu4pyscf", device="gpu"):
            if dm0 is not None:
                gmf.kernel(dm0=cp.asarray(dm0), **kwargs)
            else:
                gmf.kernel(**kwargs)
            cmf = gmf.to_cpu()
        for key in _COPY_BACK:
            if key in cmf.__dict__:
                setattr(self, key, cmf.__dict__[key])
        self.hyperqc_info["seconds"] = time.perf_counter() - t0       # type: ignore[attr-defined]
        return self.e_tot                             # type: ignore[attr-defined]

    def kernel(self, dm0: Any = None, **kwargs: Any) -> Any:
        return self.scf(dm0, **kwargs)

    def to_gpu(self) -> Any:
        return self._hyperqc_plain().to_gpu()

    def to_pyscf(self) -> Any:
        """The equivalent stock PySCF object."""
        return self._hyperqc_plain()


def wrap(obj: Any, device: Optional[str], precision: Optional[str]) -> Any:
    """Return ``obj`` viewed through a delegating subclass of its own class."""
    if isinstance(obj, _DelegatingSCF):
        if device is not None:
            obj.hyperqc_device = device               # type: ignore[attr-defined]
        if precision is not None:
            obj.hyperqc_precision = precision         # type: ignore[attr-defined]
        return obj
    base = type(obj)
    with _cls_lock:
        cls = _cls_cache.get(base)
        if cls is None:
            cls = type(f"HyperQC{base.__name__}", (_DelegatingSCF, base),
                       {"__module__": __name__, "_hyperqc_base": base,
                        "_keys": set(getattr(base, "_keys", ())) | set(_OWN_KEYS)})
            _cls_cache[base] = cls
    new = obj.view(cls)
    new.hyperqc_device = device
    new.hyperqc_precision = precision
    new.hyperqc_info = {}
    return new
