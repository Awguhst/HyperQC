"""Terms of a closed-shell CCSD iteration that run on the GPU next to the ladder.

PySCF's ``update_amps`` spends its time, once the particle-particle ladder is
elsewhere, in two places:

* ``_add_ovvv_``: the terms with the ``(ov|vv)`` integrals.  Their operation
  count is small (one contraction of order ``o^3 v^3``), but on the CPU they
  read, unpack and transpose ``o v^3`` numbers in every iteration.
* the loop over ``(vo|ov)``: four contractions of order ``o^3 v^3`` that come
  in two independent chains, one through the intermediate ``wVooV`` and one
  through ``wVOov``.

Measured on the reference machine these are 35 to 46 % and 43 to 57 % of an
amplitude update (D-080).  This module evaluates, on the device,

    (a) everything ``_add_ovvv_`` computes,
    (b) what that contributes to the rest of the update, and
    (c) the whole ``wVooV`` chain,

so that the CPU is left with the ``wVOov`` chain and the small terms.  All of
(a) to (c) enters the new amplitudes linearly: the result is one array ``C``
that is added to the doubles residual before it is symmetrised and divided by
the denominators, and one array ``r1`` for the singles residual.

One piece of (b) is handed to the CPU instead: the two intermediates of (a)
enter the last contraction of the ``wVOov`` chain, which the CPU performs
anyway, so the device sends ``wVOov0 + wVooV0 / 2`` to the host as soon as (a)
is done and the CPU adds it to its own ``wVOov``.  That costs one transfer and
saves a contraction of order ``o^3 v^3``.

Notation: ``o``/``v`` occupied/virtual; ``(ic|ab)`` are the packed integrals
``ovvv[i, c, pair(a, b)]``; ``voov[a,i,j,b] = (ai|jb)``; indices as in PySCF.

(a) the ``(ov|vv)`` terms, with ``tau = t2 + t1 t1``:

    wVooV0[b,i,j,a] = - sum_c  t1[j,c] (ic|ba)
    wVOov0[b,i,j,a] =   sum_c  (ib|ac) t1[j,c]
    fvv0[a,b]       =   sum_kc t1[k,c] (2 (kc|ab) - (kb|ca))
    r1[i,a]         =   sum_cjb (2 t2[j,i,c,b] - t2[i,j,c,b]) (jc|ba)
    C[i,j,a,b]      = - sum_k  t1[k,a] sum_cd tau[i,j,c,d] (kc|db)

(b) their linear effects on the rest of ``update_amps``:

    C[j,i,b,a] += wVOov0[b,j,i,a]
    C[i,j,a,b] += sum_c  t2[i,j,a,c] fvv0[b,c]
    r1[i,a]    += sum_b  t1[i,b] fvv0[a,b]
    host:  wVOov[b,i,j,a] += wVOov0[b,i,j,a] + wVooV0[b,i,j,a] / 2

(c) the ``wVooV`` chain:

    W[b,i,j,a]  = wVooV0[b,i,j,a] + sum_k (kb|ij) t1[k,a] - (ij|ba)
                  + sum_kc voov[b,k,i,c] (t2[j,k,c,a] / 2 + t1[j,c] t1[k,a])
    X[j,a,i,b]  = sum_kc t2[j,k,c,a] W[c,k,i,b]
    C[i,j,a,b] += X[j,a,i,b] + X[i,a,j,b] / 2

Everything is float64: the precision mode of the calculation does not apply
to these terms.
"""
from __future__ import annotations

import time
from concurrent.futures import Future
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..backends import get_cuda_backend
from ..config import get_config
from ..core.profiler import get_profiler
from ..errors import HyperQCMemoryError
from ..hardware.calibration import gpu_wait
from ..memory.allocator import get_memory_manager
from ..memory.transfers import to_device, to_host
from .ccsd import LadderEngine, pair_tables

__all__ = ["DeviceTerms", "TermsJob", "TermsResult", "batch_size"]

_MIB = 2**20


def _sizes(nocc: int, nvir: int) -> tuple[int, int, int]:
    """Device bytes of the integrals, of the work arrays that do not depend on
    the batch, and of one occupied index of a batch."""
    o, v = int(nocc), int(nvir)
    npair = v * (v + 1) // 2
    # resident: packed (ov|vv), (vo|ov), (oo|vv), (ov|oo)
    device = (o * v * npair + 2 * o * o * v * v + o ** 3 * v) * 8
    # work arrays of one call: at most six of the size of t2 at a time, the
    # packed wooVV, two intermediates of size o^3 v, and per occupied index of
    # a batch one unpacked (v, v, v) block (two more while it is gathered)
    fixed = (6 * o * o * v * v + o * o * npair + 2 * o ** 3 * v) * 8
    return device, fixed, v ** 3 * 8


def batch_size(nocc: int, nvir: int, worker: LadderEngine, extra_bytes: int = 0) -> int:
    """Occupied indices per batch of the ``(ov|vv)`` contraction that the VRAM
    budget allows next to the ladder of ``worker``.  Below 1 the device terms
    do not fit.

    ``extra_bytes`` is device memory that would become available in addition:
    the adapter asks with what the ladder could give up before it lets the
    ladder give it up."""
    device, fixed, per_k = _sizes(nocc, nvir)
    cfg = get_config()
    frac = float(cfg.tuning.get("ccsd_vram_fraction", 0.92))
    available = get_memory_manager().available("vram") + int(extra_bytes)
    room = frac * available - device - worker.transient_bytes() - fixed
    cap = int(cfg.tuning.get("ccsd_terms_batch_bytes", 512 * _MIB))
    return int(min(int(nocc), (min(room, cap) // per_k) - 2))


@dataclass
class TermsResult:
    """Host arrays of one evaluation."""

    c: np.ndarray          # (nocc, nocc, nvir, nvir): doubles residual, before symmetrisation
    r1: np.ndarray         # (nocc, nvir): singles residual
    seconds: float


@dataclass
class TermsJob:
    """One evaluation in progress.  ``wvoov`` arrives first: the array
    ``(wVOov0 + wVooV0 / 2)[b,i,j,a]`` that the CPU adds to its ``wVOov``.  A
    failed evaluation raises from both futures."""

    wvoov: "Future[np.ndarray]"
    result: "Future[TermsResult]"


class DeviceTerms:
    """Evaluates the terms described in the module docstring for one set of
    integrals.

    Parameters
    ----------
    nocc, nvir:
        correlated occupied / virtual orbitals.
    ovvv, ovvo, oovv, ovoo:
        the integral blocks of PySCF's ``eris`` object (NumPy arrays or HDF5
        datasets): ``ovvv`` packed as ``(nocc, nvir, nvir (nvir + 1) / 2)``, the
        others with four indices.
    worker:
        the ladder engine of the same integrals.  Its worker thread and CUDA
        stream run the jobs of this object too, one after the other, so the
        two never compete for the device.

    Raises :class:`HyperQCMemoryError` when the integrals and the work arrays
    do not fit in the VRAM budget next to what the ladder holds.
    """

    def __init__(self, nocc: int, nvir: int, *, ovvv: Any, ovvo: Any, oovv: Any, ovoo: Any,
                 worker: LadderEngine) -> None:
        cuda = get_cuda_backend()
        if cuda is None:
            raise RuntimeError("the CCSD device terms need a usable CUDA device")
        self.cp = cuda.cp
        o = self.nocc = int(nocc)
        v = self.nvir = int(nvir)
        npair = self.npair = v * (v + 1) // 2
        for name, arr, shape in (("ovvv", ovvv, (o, v, npair)), ("ovvo", ovvo, (o, v, v, o)),
                                 ("oovv", oovv, (o, o, v, v)), ("ovoo", ovoo, (o, v, o, o))):
            if tuple(getattr(arr, "shape", ())) != shape:
                raise ValueError(f"integrals {name} of shape {tuple(getattr(arr, 'shape', ()))} "
                                 f"do not match nocc = {o}, nvir = {v}")
        self._worker = worker
        self._closed = False
        self._reservation: Any = None
        self._d: dict[str, Any] = {}
        self.stats: dict[str, Any] = {"calls": 0, "seconds": 0.0, "seconds_first": 0.0}
        self.device_bytes, fixed, per_k = _sizes(o, v)
        mgr = get_memory_manager()
        available = mgr.available("vram")
        k_batch = batch_size(o, v, worker)
        if k_batch < 1:
            raise HyperQCMemoryError(
                f"the integrals of the CCSD device terms ({self.device_bytes / _MIB:.0f} MiB) and "
                f"their work arrays ({(fixed + 3 * per_k) / _MIB:.0f} MiB) do not fit in the VRAM "
                f"budget next to the ladder ({available / _MIB:.0f} MiB available)")
        self.k_batch = k_batch
        self.transient_bytes = fixed + (k_batch + 2) * per_k
        self._reservation = mgr.try_reserve("vram", self.device_bytes, "CCSD device terms: integrals")
        if self._reservation is None:
            raise HyperQCMemoryError("the integrals of the CCSD device terms do not fit in the "
                                     "VRAM budget")
        t0 = time.perf_counter()
        try:
            worker.run_on_worker(self._upload, ovvv, ovvo, oovv, ovoo).result()
        except BaseException:
            self.close()
            raise
        self.setup_seconds = time.perf_counter() - t0
        get_profiler().add_time("ccsd:terms:setup", self.setup_seconds, device="gpu", start=t0)

    # -- construction --------------------------------------------------------
    def _upload(self, ovvv: Any, ovvo: Any, oovv: Any, ovoo: Any) -> None:
        cp = self.cp
        o, v, npair = self.nocc, self.nvir, self.npair
        d: dict[str, Any] = {}
        try:
            ov = cp.empty((o, v, npair), dtype=np.float64)
            step = max(1, (64 * _MIB) // (v * npair * 8))
            for i0 in range(0, o, step):
                i1 = min(o, i0 + step)
                ov[i0:i1] = to_device(np.asarray(ovvv[i0:i1]), np.float64)
            d["ovvv"] = ov
            # the layouts in which the chain uses them (one host transpose each, once)
            d["voov"] = to_device(np.asarray(ovvo).transpose(1, 3, 0, 2), np.float64)  # [b,i,k,c] = (bk|ic)
            d["oovv"] = to_device(np.asarray(oovv).transpose(2, 0, 1, 3), np.float64)  # [b,i,j,a] = (ij|ba)
            d["ovoo"] = to_device(np.asarray(ovoo).transpose(1, 2, 3, 0), np.float64)  # [b,i,j,k] = (kb|ij)
            d["pfull"] = cp.asarray(pair_tables(v)[2].ravel())
            gpu_wait(cp.cuda.get_current_stream())
        except cp.cuda.memory.OutOfMemoryError as exc:
            d.clear()
            ov = None
            cp.get_default_memory_pool().free_all_blocks()
            raise HyperQCMemoryError(
                f"the integrals of the CCSD device terms do not fit on the GPU: {exc}") from exc
        self._d = d

    # -- evaluation ----------------------------------------------------------
    def _ovvv_terms(self, t1d: Any, t2d: Any) -> tuple[Any, Any, Any, Any, Any]:
        """Part (a): ``(C, r1, fvv0, wVOov0, wVooV0)`` on the device."""
        cp = self.cp
        o, v, npair = self.nocc, self.nvir, self.npair
        d_ov, pfull = self._d["ovvv"], self._d["pfull"]
        t2m = t2d.reshape(o * o, v * v)
        woo = cp.empty((o, o, npair))
        wvo = cp.empty((v, o, o, v))
        m = cp.empty((o, o * o, v))
        fp = cp.zeros(npair)
        fm = cp.zeros((v, v))
        r1 = cp.zeros((o, v))
        for k0 in range(0, o, self.k_batch):
            k1 = min(o, k0 + self.k_batch)
            nk = k1 - k0
            ub = cp.empty((v * v, nk * v))
            for n, k in enumerate(range(k0, k1)):
                p = d_ov[k]                                # (v, npair): (kc|ab), a >= b
                um = cp.take(p, pfull, axis=1).reshape(v * v, v)   # [(c,a), b] = (kc|ab)
                ub[:, n * v:(n + 1) * v] = um
                woo[:, k] = t1d @ p                        # -wVooV0, packed [j, k, (ab)]
                fp += t1d[k] @ p
                x = (um @ t1d.T).reshape(v, v, o)          # x[c,a,j] = sum_b (kc|ab) t1[j,b]
                wvo[:, k] = x.transpose(0, 2, 1)           # wVOov0[c,k,j,a]
                fm += x[:, :, k]
                th = 2.0 * t2d[k] - t2d[:, k]              # [i,c,b]
                r1 += th.reshape(o, v * v) @ um
                # the t1 t1 part of tau: sum_cd t1[i,c] t1[j,d] (kc|db)
                m[k] = (t1d @ x.reshape(v, v * o)).reshape(o, v, o).transpose(0, 2, 1) \
                    .reshape(o * o, v)
                del p, um, x, th
            mb = t2m @ ub                                  # [(i,j), (k,b)]
            m[k0:k1] += mb.reshape(o * o, nk, v).transpose(1, 0, 2)
            del ub, mb
        c = cp.tensordot(m.reshape(o, o, o, v), t1d, axes=([0], [0]))     # [i,j,b,a]
        del m
        c = cp.ascontiguousarray(c.transpose(0, 1, 3, 2))
        cp.negative(c, out=c)
        fvv = cp.take(fp, pfull).reshape(v, v)
        fvv *= 2.0
        fvv -= fm.T
        wa = cp.take(woo.reshape(o * o, npair), pfull, axis=1).reshape(o, o, v, v)   # [j,i,b,a]
        del woo
        wa = cp.ascontiguousarray(wa.transpose(2, 1, 0, 3))                        # [b,i,j,a]
        cp.negative(wa, out=wa)
        return c, r1, fvv, wvo, wa

    def _evaluate(self, t1: np.ndarray, t2: np.ndarray, early: "Future[np.ndarray]") -> TermsResult:
        try:
            return self._evaluate_parts(t1, t2, early)
        except BaseException as exc:
            if not early.done():
                early.set_exception(exc)       # nobody may wait for it for ever
            raise

    def _evaluate_parts(self, t1: np.ndarray, t2: np.ndarray,
                        early: "Future[np.ndarray]") -> TermsResult:
        cp = self.cp
        o, v = self.nocc, self.nvir
        ov = o * v
        t0 = time.perf_counter()
        c = r1 = fvv = wvo = wa = t1d = t2d = work = prod = x = None
        try:
            t1d = to_device(t1, np.float64)
            t2d = to_device(t2, np.float64)
            # (a)
            c, r1, fvv, wvo, wa = self._ovvv_terms(t1d, t2d)
            # (b) wVOov0 directly; its part in the wVOov chain goes to the host
            c += wvo.transpose(1, 2, 0, 3)
            work = wa * 0.5
            wvo += work                                    # (wVOov0 + wVooV0 / 2)[b,i,j,a]
            work = None
            gpu_wait(cp.cuda.get_current_stream())
            w_h = to_host(wvo)
            wvo = None
            self.stats["seconds_first"] += time.perf_counter() - t0
            early.set_result(w_h)
            del w_h
            # (c) the wVooV chain
            wa += cp.tensordot(self._d["ovoo"], t1d, axes=1)               # sum_k (kb|ij) t1[k,a]
            wa -= self._d["oovv"]
            work = cp.ascontiguousarray(t2d.transpose(1, 2, 0, 3))        # [k,c,j,a] = t2[j,k,c,a]
            work *= 0.5
            work += t1d.T[None, :, :, None] * t1d[:, None, None, :]        # t1[j,c] t1[k,a]
            prod = cp.dot(self._d["voov"].reshape(ov, ov), work.reshape(ov, ov))   # [(b,i), (j,a)]
            wa += prod.reshape(v, o, o, v)
            prod = None
            work = cp.ascontiguousarray(t2d.transpose(0, 3, 2, 1))        # [j,a,c,k]
            prod = cp.dot(work.reshape(ov, ov), wa.reshape(ov, ov))        # X[(j,a), (i,b)]
            work = wa = None
            x = prod.reshape(o, v, o, v)
            c += x.transpose(2, 0, 1, 3)
            x *= 0.5
            c += x.transpose(0, 2, 1, 3)
            x = prod = None
            # (b) the effects of fvv0
            c.reshape(o * o * v, v)[...] += cp.dot(t2d.reshape(o * o * v, v), fvv.T)
            r1 += cp.dot(t1d, fvv.T)
            gpu_wait(cp.cuda.get_current_stream())
            c_h, r1_h = to_host(c), to_host(r1)
        except cp.cuda.memory.OutOfMemoryError as exc:
            c = r1 = fvv = wvo = wa = t1d = t2d = work = prod = x = None
            cp.get_default_memory_pool().free_all_blocks()
            raise HyperQCMemoryError(f"CCSD device terms: out of device memory ({exc})") from exc
        del c, r1, fvv, t1d, t2d
        dt = time.perf_counter() - t0
        self.stats["calls"] += 1
        self.stats["seconds"] += dt
        get_profiler().add_time("ccsd:terms:gpu-float64", dt, device="gpu", start=t0)
        return TermsResult(c=c_h, r1=r1_h, seconds=dt)

    # -- public --------------------------------------------------------------
    def submit(self, t1: np.ndarray, t2: np.ndarray) -> TermsJob:
        """Start an evaluation on the worker (see :class:`TermsJob`)."""
        if self._closed:
            raise RuntimeError("the CCSD device terms have been closed")
        if t1.shape != (self.nocc, self.nvir) or t2.shape != (self.nocc, self.nocc,
                                                             self.nvir, self.nvir):
            raise ValueError(f"amplitudes of shape {t1.shape}, {t2.shape} do not match "
                             f"nocc = {self.nocc}, nvir = {self.nvir}")
        early: "Future[np.ndarray]" = Future()
        return TermsJob(early, self._worker.run_on_worker(self._evaluate, t1, t2, early))

    def info(self) -> dict[str, Any]:
        return {"device": "cuda", "device_bytes": self.device_bytes, "k_batch": self.k_batch,
                "setup_seconds": getattr(self, "setup_seconds", None), **self.stats}

    def close(self) -> None:
        """Release the device integrals (never blocks)."""
        if self._closed:
            return
        self._closed = True
        self._d = {}
        if self._reservation is not None:
            self._reservation.release()
            self._reservation = None

    def __del__(self) -> None:  # pragma: no cover - best effort
        try:
            self.close()
        except Exception:  # noqa: BLE001
            pass
