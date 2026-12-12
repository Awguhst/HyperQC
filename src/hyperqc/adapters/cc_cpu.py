"""The CPU side of a split closed-shell CCSD amplitude update.

When :class:`hyperqc.kernels.ccsd_terms.DeviceTerms` evaluates the ``(ov|vv)``
terms and the ``wVooV`` chain of an iteration on the GPU, and the ladder
engine the particle-particle ladder, the CPU is left with the rest:

* the one-particle intermediates ``foo``, ``fov``, ``fvv`` (without the
  ``(ov|vv)`` part of ``fvv``) and the ``woooo`` intermediate,
* the ``wVOov`` chain (two contractions of order ``o^3 v^3``), without the
  parts of ``wVOov`` that come from the ``(ov|vv)`` integrals,
* the terms that are linear or quadratic in ``t1`` with ``(ov|oo)``,
  ``(oo|vv)`` and ``(ov|vo)`` integrals.

:func:`cpu_residuals` evaluates those and returns *residuals*: the arrays that
PySCF's ``update_amps`` holds just before it divides by the orbital energy
differences.  The device results are added to them and
:func:`amplitudes_from_residuals` finishes the update.

Origin of the code
------------------
:func:`cpu_residuals` and :func:`amplitudes_from_residuals` are adapted from
the function ``update_amps`` in ``pyscf/cc/ccsd.py`` of PySCF 2.x (Copyright
2014-2021 The PySCF Developers, author Qiming Sun; Apache License, Version
2.0, the licence of this package too).  The block structure, the block size
rule and the formulation of every term kept here are PySCF's, so that the
memory use and the speed of the remaining CPU work follow ``max_memory``
exactly as they do in PySCF.  Changes: the call of ``_add_ovvv_``, the swap
file for its intermediates, the ``wVooV`` chain and the ladder are removed;
``wVOov`` starts from zero, takes only the part of ``wVooV / 2`` that does
not come from ``(ov|vv)`` and receives the ``(ov|vv)`` parts from the caller
before its last contraction; the division by the denominators is a separate
function.
"""
from __future__ import annotations

from typing import Any, Callable, Optional

import numpy
from pyscf import lib
from pyscf.cc import ccsd as _ccsd
from pyscf.lib import logger

__all__ = ["cpu_residuals", "amplitudes_from_residuals", "voov_block_size"]


def voov_block_size(nocc: int, nvir: int, headroom_mb: float) -> int:
    """Virtual orbitals per block of the ``(vo|ov)`` loop for ``headroom_mb``
    of memory: the rule of ``pyscf.cc.ccsd.update_amps``."""
    unit = nocc ** 2 * nvir * 7 + nocc ** 3 + nocc * nvir ** 2
    words = max(0.0, headroom_mb) * .9e6 / 8 - nocc ** 4
    return int(min(nvir, max(_ccsd.BLKMIN, int(words / unit))))


def cpu_residuals(mycc: Any, t1: numpy.ndarray, t2: numpy.ndarray, eris: Any,
                  wvoov: Optional[Callable[[], numpy.ndarray]] = None,
                  ) -> tuple[numpy.ndarray, numpy.ndarray]:
    """Singles and doubles residuals of the terms listed in the module
    docstring, ``(r1, r2)`` with the shapes of ``t1`` and ``t2``.

    ``wvoov()`` returns the array ``(nvir, nocc, nocc, nvir)`` that is added to
    ``wVOov`` before the last contraction of the chain (the ``(ov|vv)`` parts,
    from the device).  It is called as late as possible and may block.

    ``r2`` is the unsymmetrised array of PySCF's ``update_amps``: the full
    doubles residual is ``r2[i,j,a,b] + r2[j,i,b,a]``."""
    log = logger.Logger(mycc.stdout, mycc.verbose)
    time0 = time1 = logger.process_clock(), logger.perf_counter()
    nocc, nvir = t1.shape
    fock = eris.fock
    mo_e_o = eris.mo_energy[:nocc]
    mo_e_v = eris.mo_energy[nocc:] + mycc.level_shift

    t1new = numpy.zeros_like(t1)
    t2new = numpy.zeros_like(t2)

    fov = fock[:nocc, nocc:].copy()
    t1new += fov

    foo = fock[:nocc, :nocc] - numpy.diag(mo_e_o)
    foo += .5 * numpy.einsum('ia,ja->ij', fock[:nocc, nocc:], t1)

    fvv = fock[nocc:, nocc:] - numpy.diag(mo_e_v)
    fvv -= .5 * numpy.einsum('ia,ib->ab', t1, fock[:nocc, nocc:])

    woooo = numpy.asarray(eris.oooo).transpose(0, 2, 1, 3).copy()

    blksize = voov_block_size(nocc, nvir, mycc.max_memory - lib.current_memory()[0])
    log.debug1('HyperQC cpu terms: nocc,nvir = %d,%d  blksize = %d', nocc, nvir, blksize)

    for p0, p1 in lib.prange(0, nvir, blksize):
        eris_ovoo = eris.ovoo[:, p0:p1]
        eris_oovv = numpy.empty((nocc, nocc, p1 - p0, nvir))

        def load_oovv(p0: int, p1: int) -> None:
            eris_oovv[:] = eris.oovv[:, :, p0:p1]
        with lib.call_in_background(load_oovv, sync=not mycc.async_io) as prefetch_oovv:
            prefetch_oovv(p0, p1)
            foo += numpy.einsum('kc,kcji->ij', 2 * t1[:, p0:p1], eris_ovoo)
            foo += numpy.einsum('kc,icjk->ij', -t1[:, p0:p1], eris_ovoo)
            tmp = lib.einsum('la,jaik->lkji', t1[:, p0:p1], eris_ovoo)
            woooo += tmp + tmp.transpose(1, 0, 3, 2)
            tmp = None

            wVOov = lib.einsum('jbik,ka->bjia', eris_ovoo, t1)
            numpy.negative(wVOov, out=wVOov)
            t2new[:, :, p0:p1] += wVOov.transpose(1, 2, 0, 3)

            # the part of wVooV / 2 that does not come from (ov|vv)
            tmp = lib.einsum('kbij,ka->bija', eris_ovoo, t1)
            tmp *= .5
            wVOov += tmp
            eris_ovoo = tmp = None
        load_oovv = prefetch_oovv = None

        eris_ovvo = numpy.empty((nocc, p1 - p0, nvir, nocc))

        def load_ovvo(p0: int, p1: int) -> None:
            eris_ovvo[:] = eris.ovvo[:, p0:p1]
        with lib.call_in_background(load_ovvo, sync=not mycc.async_io) as prefetch_ovvo:
            prefetch_ovvo(p0, p1)
            t1new[:, p0:p1] -= numpy.einsum('jb,jiab->ia', t1, eris_oovv)
            wVOov -= eris_oovv.transpose(2, 0, 1, 3) * .5
        load_ovvo = prefetch_ovvo = None

        t2new[:, :, p0:p1] += (eris_ovvo * 0.5).transpose(0, 3, 1, 2)
        eris_voov = eris_ovvo.conj().transpose(1, 0, 3, 2)
        t1new[:, p0:p1] += 2 * numpy.einsum('jb,aijb->ia', t1, eris_voov)
        eris_ovvo = None

        tmp = lib.einsum('ic,kjbc->ibkj', t1, eris_oovv)
        tmp += lib.einsum('bjkc,ic->jbki', eris_voov, t1)
        t2new[:, :, p0:p1] -= lib.einsum('ka,jbki->jiba', t1, tmp)
        eris_oovv = tmp = None

        fov[:, p0:p1] += numpy.einsum('kc,aikc->ia', t1, eris_voov) * 2
        fov[:, p0:p1] -= numpy.einsum('kc,akic->ia', t1, eris_voov)

        tau = numpy.einsum('ia,jb->ijab', t1[:, p0:p1] * .5, t1)
        tau += t2[:, :, p0:p1]
        theta = tau.transpose(1, 0, 2, 3) * 2
        theta -= tau
        fvv -= lib.einsum('cjia,cjib->ab', theta.transpose(2, 1, 0, 3), eris_voov)
        foo += lib.einsum('aikb,kjab->ij', eris_voov, theta)
        tau = theta = None

        tau = t2[:, :, p0:p1] + numpy.einsum('ia,jb->ijab', t1[:, p0:p1], t1)
        woooo += lib.einsum('ijab,aklb->ijkl', tau, eris_voov)
        tau = None

        wVOov += eris_voov
        eris_VOov = -.5 * eris_voov.transpose(0, 2, 1, 3)
        eris_VOov += eris_voov
        eris_voov = None

        def update_wVOov(q0: int, q1: int, tau: numpy.ndarray) -> None:
            wVOov[:, :, :, q0:q1] += .5 * lib.einsum('aikc,kcjb->aijb', eris_VOov, tau)
        with lib.call_in_background(update_wVOov, sync=not mycc.async_io) as update_wVOov:
            for q0, q1 in lib.prange(0, nvir, blksize):
                tau = t2[:, :, q0:q1].transpose(1, 3, 0, 2) * 2
                tau -= t2[:, :, q0:q1].transpose(0, 3, 1, 2)
                tau -= numpy.einsum('ia,jb->ibja', t1[:, q0:q1] * 2, t1)
                update_wVOov(q0, q1, tau)
                tau = None
        if wvoov is not None:
            wVOov += wvoov()[p0:p1]

        def update_t2(q0: int, q1: int, theta: numpy.ndarray) -> None:
            t2new[:, :, q0:q1] += lib.einsum('kica,ckjb->ijab', theta, wVOov)
        with lib.call_in_background(update_t2, sync=not mycc.async_io) as update_t2:
            for q0, q1 in lib.prange(0, nvir, blksize):
                theta = t2[:, :, p0:p1, q0:q1] * 2
                theta -= t2[:, :, p0:p1, q0:q1].transpose(1, 0, 2, 3)
                update_t2(q0, q1, theta)
                theta = None
        eris_VOov = wVOov = update_wVOov = update_t2 = None
        time1 = log.timer_debug1('voov [%d:%d]' % (p0, p1), *time1)

    for p0, p1 in lib.prange(0, nvir, blksize):
        theta = t2[:, :, p0:p1].transpose(1, 0, 2, 3) * 2 - t2[:, :, p0:p1]
        t1new += numpy.einsum('jb,ijba->ia', fov[:, p0:p1], theta)
        t1new -= lib.einsum('jbki,kjba->ia', eris.ovoo[:, p0:p1], theta)

        tau = numpy.einsum('ia,jb->ijab', t1[:, p0:p1], t1)
        tau += t2[:, :, p0:p1]
        t2new[:, :, p0:p1] += .5 * lib.einsum('ijkl,klab->ijab', woooo, tau)
        theta = tau = None

    ft_ij = foo + numpy.einsum('ja,ia->ij', .5 * t1, fov)
    ft_ab = fvv - numpy.einsum('ia,ib->ab', .5 * t1, fov)
    t2new += lib.einsum('ijac,bc->ijab', t2, ft_ab)
    t2new -= lib.einsum('ki,kjab->ijab', ft_ij, t2)

    t1new += numpy.einsum('ib,ab->ia', t1, fvv)
    t1new -= numpy.einsum('ja,ji->ia', t1, foo)
    log.timer_debug1('cpu terms', *time0)
    return t1new, t2new


def amplitudes_from_residuals(r1: numpy.ndarray, r2: numpy.ndarray,
                              eia: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray]:
    """New amplitudes from complete residuals, in place: ``r1 / D`` and
    ``(r2[i,j] + r2[j,i]^T) / D``.  ``eia[i, a] = e_i - e_a`` (level shift
    included), as in PySCF."""
    nocc = eia.shape[0]
    r1 /= eia
    for i in range(nocc):
        if i > 0:
            r2[i, :i] += r2[:i, i].transpose(0, 2, 1)
            r2[i, :i] /= lib.direct_sum('a,jb->jab', eia[i], eia[:i])
            r2[:i, i] = r2[i, :i].transpose(0, 2, 1)
        r2[i, i] = r2[i, i] + r2[i, i].T
        r2[i, i] /= lib.direct_sum('a,b->ab', eia[i], eia[i])
    return r1, r2
