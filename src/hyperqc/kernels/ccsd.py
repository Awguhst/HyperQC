"""Particle-particle ladder term of closed-shell CCSD on the GPU.

The most expensive term of a CCSD iteration with a large virtual space is

    H[x, a, b] = sum_cd tau[x, c, d] (ac|bd)          (x: an occupied pair)

which PySCF evaluates on the CPU from the 4-fold packed integrals
``vvvv[pair(a,c), pair(b,d)]`` (conventional CCSD) or from the three-index
tensor ``vvL[pair(a,c), Q]`` (DF-CCSD), re-assembling and unpacking blocks of
``(ac|bd)`` in every iteration.

What this module does instead
-----------------------------
*Symmetric plan* (used when it fits in the VRAM budget).  With

    W+-[(c>=d), (a>=b)] = ((ac|bd) +- (ad|bc)) / 2
    T+-[x, (c>=d)]      = tau[x,c,d] +- tau[x,d,c]      (diagonal of T+ halved)

the ladder is exactly two GEMMs on packed pair indices,

    H+-[x, (a>=b)] = T+- W+-,   H[x,a,b] = H+ + H-,   H[x,b,a] = H+ - H- ,

at half the floating point operations of the plain contraction.  ``W+-`` are
built *once*, on the device, and stay there; an iteration then moves only
``tau`` and ``H`` across PCIe.

*Block plan* (larger virtual spaces).  Blocks ``a0:a1`` of ``(ac|bd)`` are
assembled on the device (a GEMM over the auxiliary index for DF, a gather from
the packed array otherwise), brought into ``[(c,d), (a,b)]`` order by a CUDA
gather kernel and contracted with one GEMM per block.

Precision
---------
``strict`` evaluates every call in float64.

``balanced`` uses the linearity of the term.  A float64 *reference*
``H_ref = H(tau_ref)`` is kept (initially ``tau_ref = 0``, ``H_ref = 0``,
which is exact) and only the increment is evaluated in float32,

    H(tau) = H_ref + H32(tau - tau_ref),

so the float32 rounding error is proportional to the distance from the
reference, not to ``tau``.  After every call the float32 result is compared
with float64 on a fixed sample of ``(a, b)`` index pairs (a few thousand
elements, evaluated on the host from float64 integrals).  When the measured
error is no longer small compared with the change of ``H`` between two
iterations -- the quantity the iteration is trying to resolve -- the call is
recomputed in float64 and becomes the new reference.  A CCSD run therefore
ends with increments whose float32 error is orders of magnitude below the
convergence threshold, at the price of a few float64 evaluations instead of
one per iteration.

``experimental_fast`` never takes a float64 reference: the error is measured
and reported, not controlled.
"""
from __future__ import annotations

import threading
import time
import warnings
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Callable, Optional

import numpy as np

from ..backends import get_cuda_backend
from ..config import get_config
from ..core.cost_model import get_cost_model
from ..core.profiler import get_profiler
from ..errors import HyperQCMemoryError, HyperQCPrecisionWarning
from ..hardware.calibration import gpu_wait
from ..memory.allocator import get_memory_manager
from ..memory.transfers import to_device, to_host
from ..precision.policies import get_policy

__all__ = ["LadderEngine", "pair_tables", "small_ladder", "ladder_flops", "ladder_cpu_flops"]

_MIB = 2**20

_PAIR_MACRO = r"""
#define HQ_PAIR(p, q) ((p) >= (q) ? (p) * ((p) + 1) / 2 + (q) : (q) * ((q) + 1) / 2 + (p))
"""

# W+-[(cd), (ab)] from the 4-fold packed integrals v[pair(a,c), pair(b,d)]
_SYM_BODY = r"""
const long long cd = (long long)i / npair;
const long long ab = (long long)i - cd * npair;
const long long c = hi[cd], d = lo[cd], a = hi[ab], b = lo[ab];
const T x = v[HQ_PAIR(a, c) * npair + HQ_PAIR(b, d)];
const T y = v[HQ_PAIR(a, d) * npair + HQ_PAIR(b, c)];
wp = (T)0.5 * (x + y);
wm = (T)0.5 * (x - y);
"""

# out[c, d, a, b] = v[pair(a0 + a, c), pair(b, d)]
# (blocks are kept below 2^31 elements, so the index is decomposed with 32-bit
# divisions, which are several times cheaper than 64-bit ones on a GPU)
_GATHER_PACKED_BODY = r"""
unsigned int t = (unsigned int)i;
const unsigned int nv = (unsigned int)nvir;
unsigned int q = t / nv; const long long b = t - q * nv; t = q;
q = t / (unsigned int)na; const long long a = (long long)(t - q * (unsigned int)na) + a0; t = q;
q = t / nv; const long long d = t - q * nv;
const long long c = q;
out = v[HQ_PAIR(a, c) * npair + HQ_PAIR(b, d)];
"""

# out[c, d, a, b] = v[(a, c), pair(b, d)]      (rows already restricted to a block)
_GATHER_ROWS_BODY = r"""
unsigned int t = (unsigned int)i;
const unsigned int nv = (unsigned int)nvir;
unsigned int q = t / nv; const long long b = t - q * nv; t = q;
q = t / (unsigned int)na; const long long a = t - q * (unsigned int)na; t = q;
q = t / nv; const long long d = t - q * nv;
const long long c = q;
out = v[(a * nvir + c) * npair + HQ_PAIR(b, d)];
"""

_kernels: dict[str, Any] = {}
_kernel_lock = threading.Lock()


def _kernel(cp: Any, name: str) -> Any:
    with _kernel_lock:
        k = _kernels.get(name)
        if k is None:
            if name == "sym":
                k = cp.ElementwiseKernel(
                    "raw T v, raw int32 hi, raw int32 lo, int64 npair", "T wp, T wm",
                    _SYM_BODY, "hyperqc_ccsd_sym", preamble=_PAIR_MACRO)
            elif name == "gather_packed":
                k = cp.ElementwiseKernel(
                    "raw T v, int64 nvir, int64 na, int64 a0, int64 npair", "T out",
                    _GATHER_PACKED_BODY, "hyperqc_ccsd_gather_packed", preamble=_PAIR_MACRO)
            elif name == "gather_rows":
                k = cp.ElementwiseKernel(
                    "raw T v, int64 nvir, int64 na, int64 npair", "T out",
                    _GATHER_ROWS_BODY, "hyperqc_ccsd_gather_rows", preamble=_PAIR_MACRO)
            else:  # pragma: no cover - programming error
                raise KeyError(name)
            _kernels[name] = k
        return k


def pair_tables(nvir: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(hi, lo, pfull)``: the two indices of every packed pair
    ``p = hi (hi + 1) / 2 + lo`` and the packed index of every ``(a, b)``."""
    hi, lo = np.tril_indices(nvir)
    a = np.arange(nvir, dtype=np.int64)
    mx = np.maximum(a[:, None], a[None, :])
    mn = np.minimum(a[:, None], a[None, :])
    return hi.astype(np.int32), lo.astype(np.int32), mx * (mx + 1) // 2 + mn


def ladder_flops(nocc: int, nvir: int) -> float:
    """Floating point operations of the plain contraction for ``i >= j`` pairs."""
    return float(nocc) * (nocc + 1) * float(nvir) ** 4


#: What PySCF's conventional ladder costs per virtual quadruple on top of the
#: contraction itself (unpacking the four-fold packed ``(vv|vv)`` integrals),
#: expressed in the same unit as ``nocc (nocc + 1)``.  Fitted to the time the
#: GPU ladder saved on seven molecules on the reference machine (D-079).
UNPACK_FLOP_EQUIVALENT = 140.0

#: ``tuning['ccsd_upstream_below_s']`` and ``tuning['ccsd_df_upstream_below_s']``
ROUTE_BELOW_SECONDS = 0.17
ROUTE_BELOW_SECONDS_DF = 0.01


def ladder_cpu_flops(nocc: int, nvir: int, naux: Optional[int] = None) -> float:
    """Flop equivalents of one ladder evaluation by PySCF on the CPU.

    The contraction, the unpacking of the integrals and, with density fitting,
    the assembly of ``(ab|cd)`` from the three-index tensor, which PySCF repeats
    in every iteration."""
    quad = float(nvir) ** 4
    flops = (nocc * (nocc + 1) + UNPACK_FLOP_EQUIVALENT) * quad
    if naux:
        flops += 0.5 * quad * float(naux)
    return flops


def small_ladder(nocc: int, nvir: int, naux: Optional[int] = None) -> Optional[dict[str, Any]]:
    """Decide whether a ladder is too small to be worth sending to the GPU.

    The estimate is the *ideal* CPU time of one evaluation by PySCF:
    :func:`ladder_cpu_flops` over the calibrated CPU GEMM rate.  Below the
    threshold the time the GPU ladder saves over a whole calculation is less
    than the roughly 2 s it costs to start CUDA in a process, and PySCF's own
    code is used.  The thresholds are measured (D-079): the saving was about
    twelve times the estimate for conventional integrals, hence 0.17 s
    (``tuning['ccsd_upstream_below_s']``); PySCF's density-fitted ladder is far
    slower than its operation count suggests, hence 0.01 s for it
    (``tuning['ccsd_df_upstream_below_s']``).  ``ccsd_upstream_below_s <= 0``
    switches the rule off for both.  ``naux`` is the number of auxiliary
    functions of a density-fitted calculation.  Returns ``None`` when the
    ladder should be accelerated."""
    tuning = get_config().tuning
    limit = float(tuning.get("ccsd_upstream_below_s", ROUTE_BELOW_SECONDS))
    if limit <= 0.0:
        return None
    if naux:
        limit = float(tuning.get("ccsd_df_upstream_below_s", ROUTE_BELOW_SECONDS_DF))
        if limit <= 0.0:
            return None
    flops = ladder_cpu_flops(nocc, nvir, naux)
    rate = get_cost_model().gemm_rate("cpu", np.float64, 2048, 2048, 2048, corrected=False)
    ideal = flops / max(rate, 1.0)
    if ideal >= limit:
        return None
    return {"reason": "small problem: the GPU ladder would save less than starting CUDA costs",
            "ideal_ladder_seconds": ideal, "threshold_seconds": limit, "ladder_flops": flops}


# --------------------------------------------------------------------------
# device plans
# --------------------------------------------------------------------------
class _SymPlan:
    """Device-resident ``W+`` / ``W-``; two packed GEMMs per call."""

    kind = "packed-symmetric"

    def __init__(self, wp: Any, wm: Any, reservation: Any) -> None:
        self.wp = wp
        self.wm = wm
        self.reservation = reservation
        self.dtype = np.dtype(wp.dtype)
        self.nbytes = int(wp.nbytes + wm.nbytes)

    def contract(self, eng: "LadderEngine", xd: Any) -> Any:
        cp = eng.cp
        xa = cp.take(xd, eng.d_idx_cd, axis=1)          # tau[x, c, d], c >= d
        xb = cp.take(xd, eng.d_idx_dc, axis=1)          # tau[x, d, c]
        tm = xa - xb
        xa += xb
        xa[:, eng.d_diag] *= 0.5
        del xb
        hp = cp.dot(xa, self.wp)
        del xa
        hm = cp.dot(tm, self.wm)
        del tm
        out = cp.take(hp, eng.d_pfull, axis=1)
        del hp
        tmp = cp.take(hm, eng.d_pfull, axis=1)
        del hm
        tmp *= eng.d_sign(self.dtype)
        out += tmp
        return out

    def free(self) -> None:
        self.wp = self.wm = None
        if self.reservation is not None:
            self.reservation.release()
            self.reservation = None


class _BlockPlan:
    """Blocks of ``(ac|bd)`` assembled on the device in every call."""

    def __init__(self, dtype: Any, reservation: Any, *,
                 vp: Any = None, bsq: Any = None, bpt: Any = None) -> None:
        self.dtype = np.dtype(dtype)
        self.vp = vp                    # packed (npair, npair) integrals, or
        self.bsq = bsq                  # B[a, c, Q] and
        self.bpt = bpt                  # B[Q, pair(b,d)]
        self.kind = "packed-blocks" if vp is not None else "df-blocks"
        self.reservation = reservation
        self.nbytes = int(sum(x.nbytes for x in (vp, bsq, bpt) if x is not None))
        self.last_block_rows = 0

    def _block_rows(self, eng: "LadderEngine", n2: int) -> int:
        s = self.dtype.itemsize
        nvir = eng.nvir
        per_row = nvir ** 3 * s + n2 * nvir * s
        if self.bsq is not None:
            per_row += nvir * eng.npair * s
        free = get_memory_manager().physical_free("vram") or 0
        cap = int(get_config().tuning.get("ccsd_block_bytes", 1536 * _MIB))
        rows = min(nvir, min(0.6 * free, cap) // max(1, per_row), (2**31 - 1) // nvir ** 3)
        return int(max(1, rows))

    def contract(self, eng: "LadderEngine", xd: Any) -> Any:
        cp = eng.cp
        nvir, npair = eng.nvir, eng.npair
        n2 = xd.shape[0]
        hd = cp.empty((n2, nvir, nvir), dtype=self.dtype)
        rows = self._block_rows(eng, n2)
        a0 = 0
        while a0 < nvir:
            m = min(rows, nvir - a0)
            g = r = prod = None
            try:
                g = cp.empty((nvir, nvir, m, nvir), dtype=self.dtype)
                if self.vp is not None:
                    _kernel(cp, "gather_packed")(self.vp, nvir, m, a0, npair, g)
                else:
                    naux = self.bsq.shape[2]
                    r = cp.dot(self.bsq[a0:a0 + m].reshape(m * nvir, naux), self.bpt)
                    _kernel(cp, "gather_rows")(r, nvir, m, npair, g)
                    r = None
                prod = cp.dot(xd, g.reshape(nvir * nvir, m * nvir))
                g = None
                hd[:, a0:a0 + m, :] = prod.reshape(n2, m, nvir)
                prod = None
            except cp.cuda.memory.OutOfMemoryError as exc:
                g = r = prod = None
                cp.get_default_memory_pool().free_all_blocks()
                if m == 1:
                    raise HyperQCMemoryError(
                        f"CCSD ladder: one block of (ac|bd) does not fit on the GPU: {exc}") from exc
                rows = max(1, m // 2)
                continue
            a0 += m
            gpu_wait(cp.cuda.get_current_stream())
        self.last_block_rows = rows
        return hd.reshape(n2, nvir * nvir)

    def free(self) -> None:
        self.vp = self.bsq = self.bpt = None
        if self.reservation is not None:
            self.reservation.release()
            self.reservation = None


class _DeltaState:
    """Reference point of the float32 increment scheme."""

    def __init__(self) -> None:
        self.ref_x: Optional[np.ndarray] = None
        self.ref_h: Optional[np.ndarray] = None
        self.ref_s: Optional[np.ndarray] = None
        self.last_s: Optional[np.ndarray] = None


# --------------------------------------------------------------------------
# the engine
# --------------------------------------------------------------------------
class LadderEngine:
    """Evaluates ``H[x,a,b] = sum_cd tau[x,c,d] (ac|bd)`` for one set of
    integrals.

    Parameters
    ----------
    nocc, nvir:
        correlated occupied / virtual orbitals (``nocc`` is only used to plan
        memory).
    vvvv:
        4-fold packed integrals ``(npair, npair)`` (NumPy array or HDF5
        dataset), or
    vvL:
        three-index integrals ``(npair, naux)`` with ``(ac|bd) = sum_Q
        vvL[pair(a,c), Q] vvL[pair(b,d), Q]``.
    reference:
        ``reference(tau) -> H`` in float64 on the CPU (PySCF's routine).  Used
        when float64 integrals do not fit on the device and to recover from
        device failures: the CPU path always exists.
    precision:
        precision mode name (default: the configured one).

    All device work runs on one worker thread with its own CUDA stream;
    :meth:`submit` returns a future so that the caller can do CPU work while
    the ladder is being evaluated.
    """

    def __init__(self, nocc: int, nvir: int, *, vvvv: Any = None, vvL: Any = None,
                 reference: Callable[[np.ndarray], np.ndarray],
                 precision: Optional[str] = None, seed: int = 20240607) -> None:
        if (vvvv is None) == (vvL is None):
            raise ValueError("exactly one of vvvv and vvL must be given")
        cuda = get_cuda_backend()
        if cuda is None:
            raise RuntimeError("the CCSD ladder engine needs a usable CUDA device")
        self.cp = cuda.cp
        self.nocc = int(nocc)
        self.nvir = int(nvir)
        self.npair = self.nvir * (self.nvir + 1) // 2
        src = vvvv if vvvv is not None else vvL
        if len(src.shape) != 2 or src.shape[0] != self.npair or (
                vvvv is not None and src.shape[1] != self.npair):
            raise ValueError(f"integrals of shape {tuple(src.shape)} do not match nvir = {nvir}")
        self._vvvv = vvvv
        self._vvl = None if vvL is None else np.ascontiguousarray(np.asarray(vvL), dtype=np.float64)
        self.source = "vvvv" if vvvv is not None else "df"
        self._reference = reference
        self.policy = get_policy(precision)
        cfg = get_config()
        if not self.policy.reduced:
            self.mode = "fp64"
        elif self.policy.auto_revert:
            self.mode = "delta"
        else:
            self.mode = "fp32"
        self.theta = float(cfg.tuning.get("ccsd_ladder_theta", 1e-3))
        self.plans: dict[str, Any] = {}
        self.notes: list[str] = []
        self.stats: dict[str, Any] = {"calls": 0, "fp64_device": 0, "fp64_cpu": 0, "fp32": 0,
                                      "references": 0, "seconds": 0.0, "seconds_fp64": 0.0,
                                      "seconds_fp32": 0.0, "seconds_verify": 0.0,
                                      "max_error": 0.0, "max_error_over_change": 0.0,
                                      "last_error": None, "last_error_over_change": None}
        self.history: list[dict[str, Any]] = []
        self._state = _DeltaState()
        self._signs: dict[str, Any] = {}
        self._closed = False
        self._stream: Any = None
        self._pool = ThreadPoolExecutor(1, thread_name_prefix="hyperqc-ccsd-gpu")
        hi, lo, pfull = pair_tables(self.nvir)
        self._hi, self._lo, self._pfull = hi, lo, pfull
        n_samp = int(cfg.tuning.get("ccsd_verify_pairs", 48))
        rng = np.random.default_rng(seed)
        self._a_s = rng.integers(0, self.nvir, size=n_samp)
        self._b_s = rng.integers(0, self.nvir, size=n_samp)
        self._msamp: Optional[np.ndarray] = None
        t0 = time.perf_counter()
        try:
            self._call(self._setup)
        except BaseException:
            self.close()
            raise
        self.setup_seconds = time.perf_counter() - t0
        get_profiler().add_time("ccsd:ladder:setup", self.setup_seconds, device="gpu", start=t0)

    # -- worker plumbing -----------------------------------------------------
    def _in_stream(self, fn: Callable[..., Any], *args: Any) -> Any:
        if self._stream is None:
            self._stream = self.cp.cuda.Stream(non_blocking=True)
        with self._stream:
            return fn(*args)

    def _call(self, fn: Callable[..., Any], *args: Any) -> Any:
        return self._pool.submit(self._in_stream, fn, *args).result()

    def run_on_worker(self, fn: Callable[..., Any], *args: Any) -> "Future[Any]":
        """Queue ``fn(*args)`` on the worker thread, inside its CUDA stream.

        Other device kernels of the same calculation
        (:class:`hyperqc.kernels.ccsd_terms.DeviceTerms`) use this so that all
        device work of a CCSD iteration is serialised on one stream, in the
        order in which it was submitted."""
        if self._closed:
            raise RuntimeError("the ladder engine has been closed")
        return self._pool.submit(self._in_stream, fn, *args)

    def transient_bytes(self) -> int:
        """Device bytes one ladder evaluation needs on top of its integrals
        (the largest over the plans in use)."""
        sizes = [self._transient(p.dtype.itemsize) for p in self.plans.values()]
        return int(max(sizes, default=0))

    def reduced_precision_bytes(self) -> int:
        """Device bytes :meth:`release_reduced_precision` would give back: the
        float32 integrals of the increment scheme when the float64 ones are
        on the device as well, 0 otherwise."""
        if self.mode == "delta" and "float64" in self.plans and "float32" in self.plans:
            plan = self.plans["float32"]
            res = plan.reservation
            return int(res.nbytes if res is not None else plan.nbytes)
        return 0

    def release_reduced_precision(self, reason: str) -> int:
        """Continue in float64 on the device and free the float32 integrals.

        For a caller that has a better use for the device memory than float32
        increments of the ladder.  Does nothing (and returns 0) unless
        :meth:`reduced_precision_bytes` is positive: an engine that has only
        float32 integrals on the device keeps them, because its float64
        evaluations would run on the CPU.  ``reason`` goes into the notes of
        :meth:`info`.  Returns the device bytes released."""
        if self._closed or not self.reduced_precision_bytes():
            return 0

        def release() -> int:
            freed = self.reduced_precision_bytes()
            plan = self.plans.pop("float32", None)
            if plan is None:
                return 0
            plan.free()
            self.mode = "fp64"
            self._state = _DeltaState()
            self._msamp = None
            self._signs.pop("float32", None)
            self.notes.append(reason)
            get_memory_manager().release_cached_device_memory()
            return freed

        freed = int(self._call(release))
        if freed:
            get_profiler().record_decision("ccsd:ladder:precision", "float64", reason=reason,
                                           released_bytes=freed)
        return freed

    # -- construction --------------------------------------------------------
    def d_sign(self, dtype: np.dtype) -> Any:
        key = np.dtype(dtype).name
        s = self._signs.get(key)
        if s is None:
            a = np.arange(self.nvir)
            sgn = np.where(a[:, None] >= a[None, :], 1.0, -1.0).astype(dtype).ravel()
            s = self._signs[key] = self.cp.asarray(sgn)
        return s

    def _setup(self) -> None:
        cp = self.cp
        nvir = self.nvir
        hi, lo = self._hi.astype(np.int64), self._lo.astype(np.int64)
        self.d_hi = cp.asarray(self._hi)
        self.d_lo = cp.asarray(self._lo)
        self.d_idx_cd = cp.asarray(hi * nvir + lo)
        self.d_idx_dc = cp.asarray(lo * nvir + hi)
        self.d_diag = cp.asarray(np.nonzero(hi == lo)[0])
        self.d_pfull = cp.asarray(self._pfull.ravel())
        if self.mode == "fp64":
            self._build("float64", required=True)
        else:
            if self.mode == "delta":
                # float64 W+- first when both precisions fit: the float32 copy
                # is then a cast on the device instead of a second build
                self._build("float64", required=False, symmetric_only=True)
            self._build("float32", required=True)
            if self.mode == "delta":
                if "float64" not in self.plans:
                    self._build("float64", required=False)
                if "float64" not in self.plans:
                    self.notes.append("float64 integrals do not fit on the device next to the "
                                      "float32 ones: float64 references run on the CPU (PySCF)")
            self._msamp = self._sample_matrix()
        gpu_wait(cp.cuda.get_current_stream())      # setup time is then really setup time
        # the packed integrals used to build W+- are gone: hand their blocks
        # back to the driver.  Cached-but-unused pool memory counts against
        # the card, and under WSL2/Windows an over-committed card does not
        # fail, it silently spills into (very slow) shared system memory.
        get_memory_manager().release_cached_device_memory()

    def _transient(self, s: int) -> int:
        n2 = self.nocc * (self.nocc + 1) // 2
        return (8 * n2 * self.npair + 3 * n2 * self.nvir ** 2) * s

    def _build(self, name: str, required: bool, symmetric_only: bool = False) -> None:
        cp = self.cp
        mgr = get_memory_manager()
        dtype = np.dtype(name)
        s = dtype.itemsize
        npair, nvir = self.npair, self.nvir
        errors: list[str] = []
        other = self.plans.get("float64") if name == "float32" else None
        frac = float(get_config().tuning.get("ccsd_vram_fraction", 0.92))
        forced = str(get_config().tuning.get("ccsd_plan", "auto"))
        if forced not in ("auto", "symmetric", "blocks"):
            raise ValueError("tuning['ccsd_plan'] must be 'auto', 'symmetric' or 'blocks'")

        # 1) symmetric packed plan
        steady = 2 * npair * npair * s
        derive = isinstance(other, _SymPlan)
        peak = steady if derive else 3 * npair * npair * s + (
            0 if self._vvl is None else npair * self._vvl.shape[1] * s)
        if forced == "blocks":
            errors.append("symmetric plan disabled by tuning['ccsd_plan']")
        elif peak + self._transient(s) <= frac * mgr.available("vram"):
            res = mgr.try_reserve("vram", steady, f"CCSD ladder W+- ({name})")
            if res is not None:
                try:
                    if derive:
                        wp, wm = other.wp.astype(dtype), other.wm.astype(dtype)
                    else:
                        vp = self._packed_on_device(dtype)
                        wp = cp.empty((npair, npair), dtype=dtype)
                        wm = cp.empty((npair, npair), dtype=dtype)
                        _kernel(cp, "sym")(vp, self.d_hi, self.d_lo, npair, wp, wm)
                        del vp
                    self.plans[name] = _SymPlan(wp, wm, res)
                    return
                except cp.cuda.memory.OutOfMemoryError as exc:
                    wp = wm = vp = None
                    res.release()
                    cp.get_default_memory_pool().free_all_blocks()
                    errors.append(f"symmetric plan: {exc}")
        else:
            errors.append("symmetric plan does not fit in the VRAM budget")

        if symmetric_only:
            return

        # 2) block plan
        if self._vvl is not None:
            naux = self._vvl.shape[1]
            steady = (nvir * nvir + npair) * naux * s
            block = (nvir ** 3 + nvir * npair) * s
            peak = steady + npair * naux * s
        else:
            steady = npair * npair * s
            block = nvir ** 3 * s
            peak = steady
        if forced == "symmetric":
            errors.append("block plan disabled by tuning['ccsd_plan']")
        elif peak + block + self._transient(s) <= frac * mgr.available("vram"):
            res = mgr.try_reserve("vram", steady, f"CCSD ladder integrals ({name})")
            if res is not None:
                try:
                    if self._vvl is not None:
                        bp = to_device(self._vvl, dtype)
                        bsq = cp.take(bp, self.d_pfull, axis=0).reshape(nvir, nvir, naux)
                        bpt = cp.ascontiguousarray(bp.T)
                        del bp
                        self.plans[name] = _BlockPlan(dtype, res, bsq=bsq, bpt=bpt)
                    else:
                        self.plans[name] = _BlockPlan(dtype, res,
                                                      vp=self._packed_on_device(dtype))
                    return
                except cp.cuda.memory.OutOfMemoryError as exc:
                    res.release()
                    cp.get_default_memory_pool().free_all_blocks()
                    errors.append(f"block plan: {exc}")
        else:
            errors.append("block plan does not fit in the VRAM budget")
        if required:
            raise HyperQCMemoryError(
                f"CCSD ladder integrals ({name}) do not fit on the GPU: " + "; ".join(errors))

    def _packed_on_device(self, dtype: np.dtype) -> Any:
        """``v[pair(a,c), pair(b,d)]`` as a device array."""
        cp = self.cp
        npair = self.npair
        if self._vvl is not None:
            bp = to_device(self._vvl, dtype)
            vp = cp.dot(bp, bp.T)
            del bp
            return vp
        vp = cp.empty((npair, npair), dtype=dtype)
        step = max(1, (64 * _MIB) // (npair * 8))
        for r0 in range(0, npair, step):
            r1 = min(npair, r0 + step)
            vp[r0:r1] = to_device(np.asarray(self._vvvv[r0:r1]), dtype)
        return vp

    def _sample_matrix(self) -> np.ndarray:
        """Float64 ``M[k, (c,d)] = (a_k c | b_k d)`` for the verification sample."""
        nvir = self.nvir
        n_samp = len(self._a_s)
        ra = self._pfull[self._a_s]            # (n_samp, nvir): packed row of (a_k, c)
        rb = self._pfull[self._b_s]            # (n_samp, nvir): packed column of (b_k, d)
        m = np.empty((n_samp, nvir, nvir))
        if self._vvl is not None:
            for k in range(n_samp):
                m[k] = self._vvl[ra[k]] @ self._vvl[rb[k]].T
            return m.reshape(n_samp, nvir * nvir)
        # One sequential pass over the packed integrals.  The rows a sample
        # needs are scattered, and h5py reads a scattered selection row by row:
        # 48 samples took 25 s that way for 146 virtuals, a pass takes about 1 s.
        rows = ra.ravel()
        order = np.argsort(rows, kind="stable")
        rows = rows[order]
        k_of = np.repeat(np.arange(n_samp), nvir)[order]
        c_of = np.tile(np.arange(nvir), n_samp)[order]
        step = max(1, (64 * _MIB) // (self.npair * 8))
        pos = 0
        while pos < len(rows):
            r0 = int(rows[pos])
            r1 = min(self.npair, r0 + step)
            end = int(np.searchsorted(rows, r1, side="left"))
            chunk = np.asarray(self._vvvv[r0:r1])
            sel = slice(pos, end)
            m[k_of[sel], c_of[sel]] = chunk[(rows[sel] - r0)[:, None], rb[k_of[sel]]]
            pos = end
        return m.reshape(n_samp, nvir * nvir)

    # -- evaluation ----------------------------------------------------------
    def _eval_device(self, name: str, x: np.ndarray) -> np.ndarray:
        plan = self.plans[name]
        prof = get_profiler()
        t0 = time.perf_counter()
        xd = to_device(x, plan.dtype)
        hd = plan.contract(self, xd)
        del xd
        gpu_wait(self.cp.cuda.get_current_stream())
        h = to_host(hd)
        del hd
        if h.dtype != np.float64:
            h = h.astype(np.float64)
        dt = time.perf_counter() - t0
        prof.add_time(f"ccsd:ladder:gpu-{name}", dt, device="gpu", start=t0)
        self.stats["seconds_fp64" if name == "float64" else "seconds_fp32"] += dt
        return h

    def _eval64(self, x: np.ndarray) -> np.ndarray:
        if "float64" in self.plans:
            try:
                h = self._eval_device("float64", x)
                self.stats["fp64_device"] += 1
                return h
            except (HyperQCMemoryError, self.cp.cuda.memory.OutOfMemoryError) as exc:
                self.plans.pop("float64").free()
                self.cp.get_default_memory_pool().free_all_blocks()
                msg = f"float64 device evaluation failed ({exc}); continuing on the CPU"
                self.notes.append(msg)
                get_profiler().record_fallback("CCSD ladder (float64)", str(exc), "pyscf")
        t0 = time.perf_counter()
        h = np.asarray(self._reference(x.reshape(-1, self.nvir, self.nvir)), dtype=np.float64)
        dt = time.perf_counter() - t0
        get_profiler().add_time("ccsd:ladder:cpu-float64", dt, device="cpu", start=t0)
        self.stats["seconds_fp64"] += dt
        self.stats["fp64_cpu"] += 1
        return h.reshape(x.shape)

    def _delta(self, x: np.ndarray) -> np.ndarray:
        st = self._state
        nvir = self.nvir
        if st.ref_x is not None and st.ref_x.shape != x.shape:
            st.__init__()
        delta = x if st.ref_x is None else x - st.ref_x
        if st.ref_h is not None and not delta.any():
            return st.ref_h.copy()
        try:
            h32 = self._eval_device("float32", delta)
        except (HyperQCMemoryError, self.cp.cuda.memory.OutOfMemoryError) as exc:
            self.plans.pop("float32").free()
            self.cp.get_default_memory_pool().free_all_blocks()
            self.notes.append(f"float32 device evaluation failed ({exc}); float64 from now on")
            self.mode = "fp64"
            return self._eval64(x)
        self.stats["fp32"] += 1
        tv = time.perf_counter()
        n2 = x.shape[0]
        assert self._msamp is not None
        s64 = delta @ self._msamp.T
        s32 = h32.reshape(n2, nvir, nvir)[:, self._a_s, self._b_s]
        diff = np.abs(s32 - s64)
        err = float(diff.max()) if np.isfinite(diff).all() else float("inf")
        tot = s64 if st.ref_s is None else s64 + st.ref_s
        scale = float(np.abs(tot).max())
        change = scale if st.last_s is None else float(np.abs(tot - st.last_s).max())
        floor = 64.0 * np.finfo(np.float64).eps * max(scale, np.finfo(np.float64).tiny)
        ratio = err / change if change > 0.0 else (0.0 if err <= floor else float("inf"))
        too_large = (not np.isfinite(err)) or (err > self.theta * change and err > floor)
        self.stats["seconds_verify"] += time.perf_counter() - tv
        rec = {"call": self.stats["calls"], "error": err, "change": change,
               "error_over_change": ratio, "distance": float(np.abs(delta).max())}
        if too_large and self.mode == "delta":
            h = self._eval64(x)
            st.ref_x = x.copy()
            st.ref_h = h.copy()
            st.ref_s = h.reshape(n2, nvir, nvir)[:, self._a_s, self._b_s].copy()
            st.last_s = st.ref_s
            self.stats["references"] += 1
            rec["action"] = "float64 reference"
            get_profiler().record_decision("ccsd:ladder:precision", "float64-reference",
                                           error=err, change=change)
        else:
            h = h32 if st.ref_h is None else st.ref_h + h32
            st.last_s = tot
            rec["action"] = "float32 increment"
            if np.isfinite(err):
                self.stats["max_error"] = max(self.stats["max_error"], err)
            if np.isfinite(ratio):
                self.stats["max_error_over_change"] = max(self.stats["max_error_over_change"],
                                                          ratio)
            self.stats["last_error"] = err
            self.stats["last_error_over_change"] = ratio
            if not np.isfinite(err):
                warnings.warn("HyperQC CCSD ladder: non-finite float32 result accepted "
                              f"(precision mode {self.policy.name} does not auto-revert).",
                              HyperQCPrecisionWarning, stacklevel=2)
        if len(self.history) < 500:
            self.history.append(rec)
        return h

    def _contract(self, tau: np.ndarray) -> np.ndarray:
        t0 = time.perf_counter()
        shape = tau.shape
        x = np.ascontiguousarray(tau, dtype=np.float64).reshape(-1, self.nvir * self.nvir)
        h = self._eval64(x) if self.mode == "fp64" else self._delta(x)
        self.stats["calls"] += 1
        self.stats["seconds"] += time.perf_counter() - t0
        return h.reshape(shape)

    # -- public --------------------------------------------------------------
    def submit(self, tau: np.ndarray) -> "Future[np.ndarray]":
        """Start an evaluation; the future yields ``H`` (float64, shape of ``tau``)."""
        if self._closed:
            raise RuntimeError("the ladder engine has been closed")
        return self._pool.submit(self._in_stream, self._contract, tau)

    def contract(self, tau: np.ndarray, out: Any = None) -> np.ndarray:
        """``H[x,a,b] = sum_cd tau[x,c,d] (ac|bd)`` (blocking)."""
        h = self.submit(tau).result()
        if out is None:
            return h
        res = np.ndarray(tau.shape, dtype=np.float64, buffer=out)
        res[...] = h
        return res

    def info(self) -> dict[str, Any]:
        plans = {k: {"plan": p.kind, "device_bytes": p.nbytes} for k, p in self.plans.items()}
        return {"source": self.source, "nvir": self.nvir, "npair": self.npair,
                "precision_mode": self.policy.name, "scheme": self.mode, "plans": plans,
                "theta": self.theta if self.mode == "delta" else None,
                "verify_pairs": len(self._a_s) if self.mode != "fp64" else 0,
                "setup_seconds": getattr(self, "setup_seconds", None),
                "notes": list(self.notes), **self.stats}

    def close(self, wait: bool = True) -> None:
        """Release the device integrals.  ``wait=False`` never blocks (used by
        the finaliser: device arrays can be released from any thread, and the
        worker may already be gone when the garbage collector calls this)."""
        if self._closed:
            return
        self._closed = True
        try:
            self._pool.shutdown(wait=wait)
        except Exception:  # noqa: BLE001 - interpreter shutting down
            pass
        for plan in list(self.plans.values()):
            plan.free()
        self.plans.clear()
        self._signs.clear()
        for name in ("d_hi", "d_lo", "d_idx_cd", "d_idx_dc", "d_diag", "d_pfull"):
            self.__dict__.pop(name, None)
        self._state = _DeltaState()
        self._msamp = None
        try:
            get_memory_manager().release_cached_device_memory()
        except Exception:  # noqa: BLE001 - interpreter shutting down
            pass

    def __del__(self) -> None:  # pragma: no cover - best effort
        try:
            self.close(wait=False)
        except Exception:  # noqa: BLE001
            pass
