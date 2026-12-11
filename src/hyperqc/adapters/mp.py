"""Møller–Plesset adapters.

:class:`DFRMP2` is a drop-in subclass of :class:`pyscf.mp.dfmp2.DFRMP2`.  Only
the two expensive steps are replaced -- the construction of the three-index
integrals (``ao2mo``) and the canonical pair-energy evaluation
(``init_amps``); everything else (frozen orbitals, density matrices,
non-canonical iterations, attribute names, return values) is PySCF's own code
operating on PySCF-shaped data.
"""
from __future__ import annotations

import warnings
from typing import Any, Optional

import numpy as np
from pyscf import df as _df
from pyscf import lib
from pyscf.mp import dfmp2 as _dfmp2

from ..config import get_config
from ..core.profiler import get_profiler
from ..errors import HyperQCFallbackWarning
from ..hardware.topology import limit_blas_threads
from ..kernels.integrals import OvLInfo, build_ovL, build_ovL_from_cderi
from ..kernels.mp2 import rmp2_energy, small_problem
from ..memory.allocator import get_memory_manager
from ..memory.tensor import TiledTensor

__all__ = ["DFRMP2", "DFMP2"]


class _HyperDFERIs:
    """Integral container following the attribute protocol of PySCF's DF-MP2
    ``eris`` objects (``nocc``, ``nvir``, ``naux``, ``ovL``, ``get_occ_blk`` ...)
    while keeping the tensor in a :class:`TiledTensor` (VRAM, RAM or disk)."""

    def __init__(self, b: TiledTensor, occ_coeff: np.ndarray, vir_coeff: np.ndarray,
                 info: OvLInfo) -> None:
        self.B = b
        self.occ_coeff = occ_coeff
        self.vir_coeff = vir_coeff
        self.info = info
        self.dtype = np.dtype(np.float64)
        self.dsize = 8
        self.fock = None            # cache slot used by PySCF's non-canonical code
        self._ovL: Optional[np.ndarray] = None

    @property
    def nocc(self) -> int:
        return self.B.shape[0]

    @property
    def nvir(self) -> int:
        return self.B.shape[1]

    @property
    def naux(self) -> int:
        return self.B.shape[2]

    @property
    def ovL(self) -> np.ndarray:
        """Host ``(nocc*nvir, naux)`` array, materialised on first access
        (needed only by PySCF code paths that HyperQC does not replace)."""
        if self._ovL is None:
            get_profiler().count("mp2:ovL-materialised-on-host")
            self._ovL = self.B.to_numpy().reshape(self.nocc * self.nvir, self.naux)
        return self._ovL

    def get_occ_blk(self, i0: int, i1: int) -> np.ndarray:
        nvir, naux = self.nvir, self.naux
        return np.asarray(self.ovL[i0 * nvir:i1 * nvir], order="C").reshape(i1 - i0, nvir, naux)

    def get_ov_blk(self, ia0: int, ia1: int) -> np.ndarray:
        return np.asarray(self.ovL[ia0:ia1], order="C")

    def close(self) -> None:
        self.B.close()


class DFRMP2(_dfmp2.DFRMP2):
    """HyperQC-accelerated closed-shell density-fitted MP2.

    Use exactly like :class:`pyscf.mp.dfmp2.DFRMP2`; ``hyperqc.accelerate``
    converts an existing PySCF object.  Extra keyword arguments:

    device : ``"auto"`` | ``"cpu"`` | ``"cuda"`` | ``"hybrid"`` | None
        Placement policy (``None``: the configured default).
    precision : ``"strict"`` | ``"balanced"`` | ``"experimental_fast"`` | None
        Numerical policy (``None``: the configured default, i.e. ``strict``).

    After ``kernel()`` the attribute ``hyperqc_info`` holds what was done:
    device choice, CPU/GPU split, integral pipeline statistics, precision
    verification.
    """

    _keys = {"hyperqc_device", "hyperqc_precision", "hyperqc_info"}

    def __init__(self, mf: Any, frozen: Any = None, mo_coeff: Any = None, mo_occ: Any = None,
                 mo_energy: Any = None, *, device: Optional[str] = None,
                 precision: Optional[str] = None) -> None:
        super().__init__(mf, frozen, mo_coeff, mo_occ, mo_energy)
        self.hyperqc_device = device
        self.hyperqc_precision = precision
        self.hyperqc_info: dict[str, Any] = {}

    # -- helpers -----------------------------------------------------------
    def _fallback(self, what: str, reason: str) -> None:
        get_profiler().record_fallback(what, reason, "pyscf")
        if get_config().warn_on_fallback:
            warnings.warn(f"HyperQC: {what} runs on stock PySCF ({reason}).",
                          HyperQCFallbackWarning, stacklevel=3)

    # -- integrals ---------------------------------------------------------
    def ao2mo(self, mo_coeff: Any = None, ovL: Any = None, ovL_to_save: Any = None) -> Any:
        with_df = self.with_df
        reason = None
        if ovL is not None or ovL_to_save is not None:
            reason = "user-supplied / saved ovL integrals"
        elif self.force_outcore:
            reason = "force_outcore requests PySCF's HDF5 integral file"
        elif getattr(with_df, "cell", None) is not None:
            reason = "periodic density fitting"
        else:
            occ_coeff, vir_coeff = self.split_mo_coeff(mo_coeff)[1:3]
            if np.iscomplexobj(occ_coeff) or np.iscomplexobj(vir_coeff):
                reason = "complex orbitals"
        if reason is not None:
            self._fallback("DF-MP2 integral transformation", reason)
            return super().ao2mo(mo_coeff, ovL, ovL_to_save)
        device = self.hyperqc_device or get_config().device
        if device == "auto":
            if with_df._cderi is None:
                if with_df.auxmol is None:
                    with_df.auxmol = _df.addons.make_auxmol(with_df.mol, with_df.auxbasis)
                naux = int(with_df.auxmol.nao_nr())
            else:
                naux = int(with_df.get_naoaux())
            small = small_problem(occ_coeff.shape[1], vir_coeff.shape[1], naux)
            if small is not None:
                # a scheduling decision, not a missing feature: no warning
                get_profiler().record_decision("df-mp2", "pyscf", **small)
                self.hyperqc_info = {"route": "pyscf", **small}
                return super().ao2mo(mo_coeff, ovL, ovL_to_save)
        build_device = "auto" if device == "hybrid" else device
        with limit_blas_threads():
            if with_df._cderi is None:
                if with_df.auxmol is None:
                    with_df.auxmol = _df.addons.make_auxmol(with_df.mol, with_df.auxbasis)
                b, info = build_ovL(with_df.mol, with_df.auxmol, occ_coeff, vir_coeff,
                                    device=build_device, lindep=_dfmp2.THRESH_LINDEP)
            else:
                b, info = build_ovL_from_cderi(with_df, occ_coeff, vir_coeff, device=build_device)
        return _HyperDFERIs(b, occ_coeff, vir_coeff, info)

    # -- energy ------------------------------------------------------------
    def init_amps(self, mo_energy: Any = None, mo_coeff: Any = None, eris: Any = None,
                  with_t2: bool = True) -> tuple[Any, Any]:
        if eris is None:
            eris = self.ao2mo(mo_coeff)
        if not isinstance(eris, _HyperDFERIs):
            return super().init_amps(mo_energy, mo_coeff, eris, with_t2)
        occ_energy, vir_energy = self.split_mo_energy(mo_energy)[1:3]
        nocc, nvir = eris.nocc, eris.nvir
        if with_t2:
            need = nocc * nocc * nvir * nvir * 8
            if need > get_memory_manager().available("ram"):
                lib.logger.error(self, "Insufficient memory for holding t2 incore (%.1f GiB). "
                                 "Please rerun with `with_t2 = False`.", need / 2**30)
                raise MemoryError("t2 amplitudes do not fit in the host memory budget")
        with limit_blas_threads():
            res = rmp2_energy(eris.B, occ_energy, vir_energy, device=self.hyperqc_device,
                              precision=self.hyperqc_precision, with_t2=with_t2)
        self.hyperqc_info = {"route": "hyperqc", "integrals": eris.info.as_dict(),
                             "pairs": res.info}
        emp2 = lib.tag_array(res.e_ss + res.e_os, e_corr_ss=res.e_ss, e_corr_os=res.e_os)
        if with_t2:
            self.t1 = np.zeros((nocc, nvir))
        return emp2, res.t2

    # -- interoperability --------------------------------------------------
    def to_gpu(self) -> Any:
        """GPU4PySCF object for the same calculation (PySCF resolves the GPU
        class from the module name, so go through a plain PySCF view)."""
        plain = self.view(_dfmp2.DFRMP2)
        for key in self._keys:
            plain.__dict__.pop(key, None)
        return plain.to_gpu()

    def to_pyscf(self) -> Any:
        """The equivalent stock PySCF object (same attributes, PySCF kernels)."""
        plain = self.view(_dfmp2.DFRMP2)
        for key in self._keys:
            plain.__dict__.pop(key, None)
        return plain


DFMP2 = DFRMP2
