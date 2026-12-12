"""Coupled-cluster adapters.

:class:`CCSD` and :class:`DFCCSD` are drop-in subclasses of PySCF's
closed-shell ``ccsd.CCSD`` and ``dfccsd.RCCSD``.  One term is replaced: the
particle-particle ladder ``sum_cd tau_ij^cd (ac|bd)``, which is evaluated on
the GPU by :class:`hyperqc.kernels.ccsd.LadderEngine`.  All other terms, the
DIIS driver, (T), the lambda equations and the density matrices are PySCF's
code operating on PySCF's data.

The division of labour is by *term*: while the GPU evaluates the ladder, the
CPU evaluates every other contribution of the same iteration, and the two are
combined at the end (``tuning['ccsd_overlap']``, default on).  The ladder
enters the amplitude update linearly, so adding it after PySCF's update is
exact.
"""
from __future__ import annotations

import contextlib
import warnings
import weakref
from typing import Any, Optional

import numpy as np
from pyscf.cc import ccsd as _ccsd
from pyscf.cc import dfccsd as _dfccsd

from ..backends import get_cuda_backend
from ..config import get_config
from ..core.profiler import get_profiler
from ..errors import HyperQCFallbackWarning, HyperQCMemoryError, HyperQCPerformanceWarning
from ..hardware.topology import limit_blas_threads
from ..kernels.ccsd import LadderEngine, small_ladder

__all__ = ["CCSD", "RCCSD", "DFCCSD", "DFRCCSD", "cpu_blas_threads"]

#: NumPy/SciPy BLAS threads during a CCSD step whose route HyperQC chose
#: (``None``: leave the pools alone).  See :func:`cpu_blas_threads`.
STEP_BLAS_THREADS: Optional[int] = 1


def cpu_blas_threads() -> Optional[int]:
    """BLAS threads for a CCSD step routed by HyperQC, or ``None``.

    NumPy and SciPy bring pthread BLAS pools that run next to PySCF's OpenMP
    kernels and oversubscribe the cores (D-064).  In CCSD the cost is not in
    the amplitude equations but around them (integral transformation, DIIS,
    the driver): limiting the pools to one thread for the whole step made the
    step 1.07 to 3 times faster with the ladder on the GPU, and PySCF's own
    code up to 2.6 times faster on problems small enough to stay there
    (D-079).  It does *not* hold for a large density-fitted CCSD run by PySCF
    alone, whose ladder is a NumPy product and needs the threads, so the limit
    is applied only where HyperQC decided the route: the ladder is on the GPU,
    or the problem was handed to PySCF as small.  Nor does it hold once
    ``max_memory`` has squeezed PySCF's blocks; the limit is lifted then.
    ``tuning['ccsd_blas_threads']`` overrides the number (0: no limit).
    """
    forced = get_config().tuning.get("ccsd_blas_threads")
    if forced is None:
        return STEP_BLAS_THREADS
    return int(forced) if int(forced) > 0 else None


def tau_tril(t1: np.ndarray, t2: np.ndarray) -> np.ndarray:
    """``tau[ij] = t2[i,j] + t1[i] (x) t1[j]`` for ``i >= j`` (PySCF's packed order)."""
    nocc, nvir = t1.shape
    tau = np.empty((nocc * (nocc + 1) // 2, nvir, nvir), dtype=t2.dtype)
    p1 = 0
    for i in range(nocc):
        p0, p1 = p1, p1 + i + 1
        tau[p0:p1] = np.einsum("a,jb->jab", t1[i], t1[:i + 1])
        tau[p0:p1] += t2[i, :i + 1]
    return tau


def add_ladder_to_update(t2new: np.ndarray, h_tril: np.ndarray, eia: np.ndarray) -> None:
    """Add the ladder term to an amplitude update that PySCF computed without it.

    ``update_amps`` forms ``(R[i,j] + R[j,i]^T) / D`` with half of the ladder
    in ``R``; the ladder of a ``t2[ijab] = t2[jiba]`` symmetric ``tau`` has the
    same symmetry, so its contribution is ``H[ij] / D_ij`` for ``i >= j`` and
    the transpose for ``j > i``.  ``eia[i, a] = e_i - e_a`` (level shift
    included), as in PySCF."""
    nocc = eia.shape[0]
    p1 = 0
    for i in range(nocc):
        p0, p1 = p1, p1 + i + 1
        blk = h_tril[p0:p1] / (eia[i][None, :, None] + eia[:i + 1][:, None, :])
        blk[i] = 0.5 * (blk[i] + blk[i].T)
        t2new[i, :i + 1] += blk
        if i > 0:
            t2new[:i, i] += blk[:i].transpose(0, 2, 1)


class _LazyLadder:
    """Builds the GPU ladder engine of one ``eris`` object on first use.

    ``ao2mo`` is also called by (T), the lambda equations and the density
    matrices, most of which never evaluate a ladder; the device integrals are
    therefore only constructed when a ladder is actually requested.  The
    holder is owned by ``eris`` and refers back to it weakly, so the device
    memory is released as soon as ``eris`` goes away."""

    def __init__(self, mycc: Any, eris: Any, nocc: int, nvir: int,
                 precision: Optional[str]) -> None:
        self._cc = weakref.ref(mycc)
        self._eris = weakref.ref(eris)
        self._original = type(eris)._contract_vvvv_t2
        self.nocc = nocc
        self.nvir = nvir
        self.precision = precision
        self.engine: Optional[LadderEngine] = None
        self.failed = False

    def get(self) -> Optional[LadderEngine]:
        if self.engine is None and not self.failed:
            eris = self._eris()
            mycc = self._cc()
            vvl = getattr(eris, "vvL", None)
            vvvv = getattr(eris, "vvvv", None) if vvl is None else None
            original, eris_ref, cc_ref = self._original, self._eris, self._cc

            def reference(tau: np.ndarray) -> np.ndarray:
                # PySCF's CPU routine; only weak references, so that the
                # engine (and its device memory) dies with ``eris``
                return original(eris_ref(), cc_ref(), tau, False, None, 0)

            try:
                self.engine = LadderEngine(self.nocc, self.nvir, vvvv=vvvv, vvL=vvl,
                                           reference=reference, precision=self.precision)
            except HyperQCMemoryError as exc:
                self.failed = True
                if mycc is not None:
                    mycc.hyperqc_info.update(route="pyscf", reason=str(exc))
                    mycc._hyperqc_release_blas()
                    mycc._hyperqc_fallback("CCSD particle-particle ladder", str(exc))
            else:
                get_profiler().record_decision(
                    "ccsd-ladder", "gpu", scheme=self.engine.mode,
                    plans={k: p.kind for k, p in self.engine.plans.items()})
        return self.engine

    def contract(self, mycc: Any, t2: np.ndarray, direct: bool = False, out: Any = None,
                 verbose: Any = None) -> np.ndarray:
        engine = None
        if (not direct and t2.dtype == np.float64 and t2.shape[-1] == self.nvir
                and t2.shape[-2] == self.nvir):
            engine = self.get()
        if engine is None:
            return self._original(self._eris(), mycc, t2, direct, out, verbose)
        return engine.contract(t2, out)

    def close(self) -> None:
        if self.engine is not None:
            self.engine.close()
            self.engine = None


class _LadderMixin:
    """Shared implementation of the two closed-shell CCSD adapters."""

    _hyperqc_adapter = True
    _hyperqc_skip_ladder = False

    def _hyperqc_fallback(self, what: str, reason: str) -> None:
        get_profiler().record_fallback(what, reason, "pyscf")
        if get_config().warn_on_fallback:
            warnings.warn(f"HyperQC: {what} runs on stock PySCF ({reason}).",
                          HyperQCFallbackWarning, stacklevel=4)

    # -- integrals -----------------------------------------------------------
    def ao2mo(self, mo_coeff: Any = None) -> Any:
        eris = super().ao2mo(mo_coeff)                                  # type: ignore[misc]
        self._hyperqc_attach(eris)
        return eris

    def _hyperqc_attach(self, eris: Any) -> None:
        """Bind a GPU ladder engine to ``eris`` when that is possible and useful."""
        cfg = get_config()
        device = self.hyperqc_device or cfg.device                       # type: ignore[attr-defined]
        nocc = int(self.nocc)                                           # type: ignore[attr-defined]
        nvir = int(self.nmo) - nocc                                     # type: ignore[attr-defined]
        info: dict[str, Any] = {"route": "pyscf", "nocc": nocc, "nvir": nvir}
        self.hyperqc_info = info
        prof = get_profiler()
        vvl = getattr(eris, "vvL", None)
        vvvv = getattr(eris, "vvvv", None) if vvl is None else None
        if device == "cpu":
            info["reason"] = "device='cpu': PySCF's CPU implementation is the CPU path"
            prof.record_decision("ccsd-ladder", "pyscf", reason=info["reason"])
            return
        reason = None
        if getattr(self, "direct", False):
            reason = "AO-direct CCSD"
        elif getattr(self, "cc2", False):
            reason = "CC2"
        elif nvir == 0 or nocc == 0:
            reason = "no correlated orbitals"
        elif vvl is None and (vvvv is None or len(getattr(vvvv, "shape", ())) != 2):
            reason = "the (vv|vv) integrals are not available in 4-fold packed form"
        if reason is None and device == "auto":
            # decided from the calibrated CPU rate alone: a small job never
            # pays for initialising CUDA
            small = small_ladder(nocc, nvir, int(vvl.shape[-1]) if vvl is not None else None)
            if small is not None:
                info.update(small)
                prof.record_decision("ccsd-ladder", "pyscf", **small)
                return
        cuda = get_cuda_backend()
        if cuda is None:
            if device == "cuda":
                raise RuntimeError("device='cuda' requested but no usable CUDA device is available")
            info["reason"] = "no usable CUDA device"
            prof.record_decision("ccsd-ladder", "pyscf", reason=info["reason"])
            return
        if reason is not None:
            info["reason"] = reason
            self._hyperqc_fallback("CCSD particle-particle ladder", reason)
            return
        holder = _LazyLadder(self, eris, nocc, nvir, self.hyperqc_precision)  # type: ignore[attr-defined]
        eris._contract_vvvv_t2 = holder.contract   # instance attribute: this object only
        eris._hyperqc_ladder = holder
        info.update(route="hyperqc", device="cuda",
                    overlap=bool(cfg.tuning.get("ccsd_overlap", True)))

    # -- memory left for PySCF's terms ----------------------------------------
    def _hyperqc_note_memory(self, nocc: int, nvir: int) -> None:
        """Record what is left of ``max_memory`` for the terms PySCF evaluates.

        PySCF sizes the work blocks of those terms from ``max_memory`` minus
        the resident set of the process, and here the resident set includes
        the CUDA runtime (about 0.7 GB).  The block size below repeats the
        formula of ``pyscf.cc.ccsd.update_amps``; it is used for this report
        only.  Nothing is changed on the user's behalf: when the blocks fall
        below an eighth of the virtual space (measured: iterations take
        1.2 to 2 times as long from there on, D-078) a warning is emitted,
        once per calculation.
        """
        from pyscf import lib

        resident = float(lib.current_memory()[0])
        limit = float(self.max_memory)                                   # type: ignore[attr-defined]
        headroom = limit - resident
        unit = nocc * nvir ** 2 * 3 + nocc ** 2 * nvir + 2
        words = max(0.0, headroom) * .95e6 / 8 - nocc ** 2 * nvir ** 2
        block = int(min(nvir, max(_ccsd.BLKMIN, int(words / unit))))
        info = self.hyperqc_info                                         # type: ignore[attr-defined]
        mem = info.get("memory")
        if mem is None:
            mem = info["memory"] = {"max_memory_mb": limit, "min_headroom_mb": headroom,
                                    "resident_peak_mb": resident, "min_block": block,
                                    "nvir": nvir, "limited": False}
        mem["min_headroom_mb"] = min(mem["min_headroom_mb"], headroom)
        mem["resident_peak_mb"] = max(mem["resident_peak_mb"], resident)
        mem["min_block"] = min(mem["min_block"], block)
        if block < max(_ccsd.BLKMIN + 1, nvir // 8) and not mem["limited"]:
            mem["limited"] = True
            # With blocks this small PySCF's terms need the BLAS threads (measured: 33 s per
            # iteration with one thread against 22 s at blocks of 5 of 146, D-079).
            self._hyperqc_release_blas()
            get_profiler().record_decision("ccsd-cpu-terms", "small blocks", block=block, nvir=nvir,
                                           resident_mb=round(resident), max_memory_mb=round(limit))
            if get_config().warn_on_fallback:
                warnings.warn(
                    f"HyperQC: only {max(0.0, headroom):.0f} MB of max_memory ({limit:.0f} MB) "
                    f"are left next to {resident:.0f} MB of resident memory, of which the GPU "
                    f"runtime is about 700 MB. PySCF therefore evaluates its CCSD terms in blocks "
                    f"of {block} of {nvir} virtual orbitals, which makes an iteration "
                    "considerably slower; raise max_memory if the machine has the memory.",
                    HyperQCPerformanceWarning, stacklevel=3)

    # -- one iteration -------------------------------------------------------
    def _add_vvvv(self, t1: Any, t2: Any, eris: Any, out: Any = None, with_ovvv: Any = None,
                  t2sym: Any = None) -> Any:
        if self._hyperqc_skip_ladder and t2sym == "jiba" and not with_ovvv:
            # the ladder of this iteration is being evaluated on the GPU and
            # is added by update_amps below
            if out is None:
                return np.zeros(t2.shape)
            res = np.ndarray(t2.shape, buffer=out)
            res[...] = 0.0
            return res
        return super()._add_vvvv(t1, t2, eris, out, with_ovvv, t2sym)   # type: ignore[misc]

    def update_amps(self, t1: Any, t2: Any, eris: Any) -> Any:
        holder = getattr(eris, "_hyperqc_ladder", None)
        engine = None
        if (holder is not None and get_config().tuning.get("ccsd_overlap", True)
                and t2.dtype == np.float64):
            engine = holder.get()
        if engine is None:
            return super().update_amps(t1, t2, eris)                    # type: ignore[misc]
        nocc = t1.shape[0]
        future = engine.submit(tau_tril(t1, t2))
        self._hyperqc_note_memory(nocc, t1.shape[1])
        self._hyperqc_skip_ladder = True
        try:
            t1new, t2new = super().update_amps(t1, t2, eris)            # type: ignore[misc]
        finally:
            self._hyperqc_skip_ladder = False
        h = future.result()
        mo_e_o = eris.mo_energy[:nocc]
        mo_e_v = eris.mo_energy[nocc:] + self.level_shift                # type: ignore[attr-defined]
        add_ladder_to_update(t2new, h, mo_e_o[:, None] - mo_e_v)
        return t1new, t2new

    # -- driver --------------------------------------------------------------
    def ccsd(self, t1: Any = None, t2: Any = None, eris: Any = None) -> Any:
        # One BLAS thread for the step when HyperQC chooses its route (see
        # cpu_blas_threads).  The integral transformation comes before the
        # route is known, so it is covered whenever a route will be chosen.
        device = self.hyperqc_device or get_config().device              # type: ignore[attr-defined]
        n_blas = cpu_blas_threads() if device != "cpu" else None
        if eris is None:
            with limit_blas_threads(n_blas) if n_blas else contextlib.nullcontext():
                eris = self.ao2mo(self.mo_coeff)                         # type: ignore[attr-defined]
        info = self.hyperqc_info                                         # type: ignore[attr-defined]
        routed = info.get("route") == "hyperqc" or info.get("ideal_ladder_seconds") is not None
        if not routed:
            n_blas = None            # PySCF alone, not as a small problem: its own configuration
        info["blas_threads"] = n_blas
        try:
            with contextlib.ExitStack() as pools:
                if n_blas:
                    pools.enter_context(limit_blas_threads(n_blas))
                    self._hyperqc_blas_release = pools.close
                return super().ccsd(t1, t2, eris)                       # type: ignore[misc]
        finally:
            self.__dict__.pop("_hyperqc_blas_release", None)
            holder = getattr(eris, "_hyperqc_ladder", None)
            if holder is not None and holder.engine is not None:
                self.hyperqc_info["ladder"] = holder.engine.info()

    def _hyperqc_release_blas(self) -> None:
        """Give the BLAS pools back in mid-step: the ladder has fallen back to
        PySCF, which then runs alone and keeps its own thread configuration,
        or ``max_memory`` has squeezed PySCF's blocks."""
        release = self.__dict__.pop("_hyperqc_blas_release", None)
        if release is not None:
            release()
            self.hyperqc_info["blas_threads"] = None                     # type: ignore[attr-defined]

    # -- interoperability ----------------------------------------------------
    def to_pyscf(self) -> Any:
        """The equivalent stock PySCF object (same attributes, PySCF kernels)."""
        plain = self.view(self._hyperqc_base)                            # type: ignore[attr-defined]
        for key in ("hyperqc_device", "hyperqc_precision", "hyperqc_info"):
            plain.__dict__.pop(key, None)
        return plain


class CCSD(_LadderMixin, _ccsd.CCSD):
    """HyperQC-accelerated closed-shell CCSD (conventional integrals).

    Use exactly like :class:`pyscf.cc.ccsd.CCSD`.  ``device`` and ``precision``
    select the placement and the numerical policy of the particle-particle
    ladder; ``hyperqc_info`` reports what was done after ``kernel()``.
    """

    _keys = {"hyperqc_device", "hyperqc_precision", "hyperqc_info"}
    _hyperqc_base = _ccsd.CCSD

    def __init__(self, mf: Any, frozen: Any = None, mo_coeff: Any = None, mo_occ: Any = None,
                 *, device: Optional[str] = None, precision: Optional[str] = None) -> None:
        super().__init__(mf, frozen, mo_coeff, mo_occ)
        self.hyperqc_device = device
        self.hyperqc_precision = precision
        self.hyperqc_info: dict[str, Any] = {}


class DFCCSD(_LadderMixin, _dfccsd.RCCSD):
    """HyperQC-accelerated closed-shell DF-CCSD; see :class:`CCSD`."""

    _keys = {"hyperqc_device", "hyperqc_precision", "hyperqc_info"}
    _hyperqc_base = _dfccsd.RCCSD

    def __init__(self, mf: Any, frozen: Any = None, mo_coeff: Any = None, mo_occ: Any = None,
                 *, device: Optional[str] = None, precision: Optional[str] = None) -> None:
        super().__init__(mf, frozen, mo_coeff, mo_occ)
        self.hyperqc_device = device
        self.hyperqc_precision = precision
        self.hyperqc_info: dict[str, Any] = {}


RCCSD = CCSD
DFRCCSD = DFCCSD
