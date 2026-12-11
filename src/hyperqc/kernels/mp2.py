"""Closed-shell DF-MP2 pair energies on the CPU, the GPU, or both at once.

Given the fitted tensor ``B[i, a, Q]`` (see :mod:`hyperqc.kernels.integrals`)

    (ia|jb) = sum_Q B[i,a,Q] B[j,b,Q]
    E_os = sum_ij sum_ab (ia|jb)^2 / D_ijab
    E_ss = sum_ij sum_ab (ia|jb) [(ia|jb) - (ib|ja)] / D_ijab ,
    D_ijab = e_i + e_j - e_a - e_b

How the work is organised
-------------------------
* The triangle ``j <= i`` of occupied pairs is cut into rectangular *pair
  blocks* ``[i0,i1) x [j0,j1)``.  One block is one GEMM
  ``G = B[i0:i1] B[j0:j1]^T`` followed by one fused reduction, instead of a
  GEMM plus several elementwise kernels and two host synchronisations per
  occupied *pair*.
* Blocks are jobs in the shared double-ended queue of
  :func:`hyperqc.core.scheduler.run_partitioned`: the GPU works from the front,
  the CPU from the back, and the split follows measured progress.
* The reduction never materialises amplitudes: a CUDA kernel (or NumPy on the
  host) forms ``g/D`` and both sums in one pass.  Denominators and every
  accumulation are float64 in all precision modes.
* ``B`` is addressed tile-wise, so it may live in VRAM, in RAM or on disk; the
  GPU sees an LRU cache of tiles (in the working precision) when ``B`` is not
  device-resident.

Precision
---------
``strict``: float64 everywhere.  ``balanced`` / ``experimental_fast``: the GPU
GEMM runs in float32; afterwards a sample of the float32 results is recomputed
in float64, the worst relative deviation is turned into a (coherent,
i.e. pessimistic) bound on the energy error, and ``balanced`` recomputes
everything in float64 if that bound exceeds its tolerance.
"""
from __future__ import annotations

import math
import threading
import time
import warnings
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

from ..backends import get_cuda_backend
from ..config import get_config
from ..core.cost_model import get_cost_model
from ..core.profiler import get_profiler
from ..core.scheduler import Job, run_partitioned
from ..errors import HyperQCFallbackWarning, HyperQCMemoryError, HyperQCPrecisionWarning
from ..memory.allocator import get_memory_manager
from ..memory.cache import DeviceCache
from ..memory.tensor import TiledTensor
from ..memory.transfers import to_device, to_host
from ..precision.policies import PrecisionPolicy, get_policy

__all__ = ["MP2Result", "rmp2_energy", "plan_pair_blocks", "small_problem"]

_MIB = 2**20

_REDUCE_SRC = r"""
extern "C" __global__
void hyperqc_mp2_reduce(const REAL* g, const double* eo_i, const double* eo_j, const double* ev,
                        const int n_i, const int n_j, const int nvir,
                        double* out_d, double* out_x)
{
    // one thread per (i, j, a); it sums over b
    const long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long total = (long long)n_i * n_j * nvir;
    if (tid >= total) return;
    const int a = (int)(tid % nvir);
    const long long ij = tid / nvir;
    const int j = (int)(ij % n_j);
    const int i = (int)(ij / n_j);
    const long long ncol = (long long)n_j * nvir;
    // g is the (n_i*nvir) x (n_j*nvir) matrix G[(i,a),(j,b)] in C order
    const REAL* row = g + ((long long)i * nvir + a) * ncol + (long long)j * nvir;   // (ia|jb), b = 0..
    const REAL* col = g + (long long)i * nvir * ncol + (long long)j * nvir + a;     // (ib|ja), stride ncol
    const double c = eo_i[i] + eo_j[j] - ev[a];
    double sd = 0.0, sx = 0.0;
    for (int b = 0; b < nvir; ++b) {
        const REAL gv = row[b];
        const REAL kv = col[(long long)b * ncol];
        const REAL t = gv / (REAL)(c - ev[b]);       // denominator formed in double
        sd += (double)t * (double)gv;                // accumulation in double
        sx += (double)t * (double)kv;
    }
    out_d[tid] = sd;
    out_x[tid] = sx;
}
"""

_kernels: dict[str, Any] = {}
_kernel_lock = threading.Lock()


def _reduce_kernel(cp: Any, dtype: np.dtype) -> Any:
    name = np.dtype(dtype).name
    with _kernel_lock:
        if name not in _kernels:
            real = {"float64": "double", "float32": "float"}[name]
            _kernels[name] = cp.RawKernel(_REDUCE_SRC.replace("REAL", real), "hyperqc_mp2_reduce")
        return _kernels[name]


def _libmp_driver() -> Any:
    """PySCF's ``MP2_contract_d`` (``None`` if the library lacks it)."""
    try:
        from pyscf import lib

        return getattr(lib.load_library("libmp"), "MP2_contract_d", None)
    except Exception:  # noqa: BLE001
        return None


@dataclass
class MP2Result:
    e_os: float
    e_ss: float
    #: ``sum_ab (ia|jb)^2 / D`` for ``j <= i`` (upper triangle zero; NaN for
    #: pairs evaluated by PySCF's libmp kernel, which returns block totals only)
    pair_d: np.ndarray
    #: ``sum_ab (ia|jb)(ib|ja) / D`` for ``j <= i``
    pair_x: np.ndarray
    t2: Optional[np.ndarray] = None
    info: dict[str, Any] = field(default_factory=dict)

    @property
    def e_corr(self) -> float:
        return self.e_os + self.e_ss


def plan_pair_blocks(nocc: int, tile_rows: int, max_i: int, max_j: int,
                     diag_i: int, diag_j: Optional[int] = None) -> list[tuple[int, int, int, int]]:
    """Rectangles ``(i0, i1, j0, j1)`` covering every pair ``j <= i`` exactly once.

    Each rectangle lies inside one tile of ``i`` and one tile of ``j``.  For
    two different tiles the full rectangle (at most ``max_i x max_j``) is
    useful; inside a tile the ``i`` range is cut into slivers of ``diag_i``
    rows whose ``j`` range (chunks of ``diag_j``) ends at the sliver, so only
    ``diag_i (diag_i - 1) / 2`` pairs per sliver are computed in vain.  Blocks
    are ordered tile pair by tile pair, which lets a two-tile device cache
    serve an out-of-core ``B``.
    """
    blocks: list[tuple[int, int, int, int]] = []
    max_i, max_j, diag_i = max(1, max_i), max(1, max_j), max(1, diag_i)
    diag_j = max(1, diag_j if diag_j is not None else max_j)
    for lo_t in range(0, nocc, tile_rows):
        hi_t = min(nocc, lo_t + tile_rows)
        for lo_s in range(0, lo_t, tile_rows):
            hi_s = lo_s + tile_rows
            for i0 in range(lo_t, hi_t, max_i):
                for j0 in range(lo_s, hi_s, max_j):
                    blocks.append((i0, min(hi_t, i0 + max_i), j0, min(hi_s, j0 + max_j)))
        for i0 in range(lo_t, hi_t, diag_i):
            i1 = min(hi_t, i0 + diag_i)
            for j0 in range(lo_t, i1, diag_j):
                blocks.append((i0, i1, j0, min(i1, j0 + diag_j)))
    return blocks


class _DeviceTiles:
    """Device copies of the tiles of ``B`` in the GPU working precision."""

    def __init__(self, b: TiledTensor, dtype: np.dtype, capacity_bytes: int) -> None:
        self.b = b
        self.dtype = np.dtype(dtype)
        self.direct = b.home == "vram" and b.dtype == self.dtype
        self.cache = None if self.direct else DeviceCache(capacity_bytes, name="mp2-B")

    def acquire(self, t: int) -> Any:
        b = self.b
        lo, hi = b.tile_range(t)
        if self.direct:
            return b.device(lo, hi)
        nbytes = (hi - lo) * (b.row_bytes // b.dtype.itemsize) * self.dtype.itemsize

        def load() -> Any:
            if b.home == "vram":
                return b.device(lo, hi).astype(self.dtype)       # narrowed on the device
            return to_device(b.host(lo, hi), self.dtype)         # narrowed on the host: half the PCIe volume
        assert self.cache is not None
        return self.cache.get((b.id, t, self.dtype.char), b._versions[t], load, nbytes, pin=True)

    def release(self, t: int) -> None:
        if self.cache is not None:
            self.cache.unpin((self.b.id, t, self.dtype.char))

    def stats(self) -> dict[str, Any]:
        return {"direct": True} if self.cache is None else self.cache.stats()

    def close(self) -> None:
        if self.cache is not None:
            self.cache.clear()


class _HostTiles:
    """Host float64 views/copies of the tiles of ``B`` for the CPU worker."""

    def __init__(self, b: TiledTensor, capacity_tiles: int) -> None:
        self.b = b
        self.capacity = max(2, capacity_tiles)
        self._lru: "OrderedDict[int, tuple[np.ndarray, Any]]" = OrderedDict()

    def get(self, t: int) -> np.ndarray:
        b = self.b
        lo, hi = b.tile_range(t)
        if b.home == "ram":
            return b.host(lo, hi)
        ent = self._lru.get(t)
        if ent is not None:
            self._lru.move_to_end(t)
            return ent[0]
        while len(self._lru) >= self.capacity:
            _old, (_arr, res) = self._lru.popitem(last=False)
            res.release()
        res = get_memory_manager().reserve("ram", (hi - lo) * b.row_bytes, "mp2 host tile")
        arr = b.host(lo, hi)                    # VRAM home: download; disk home: read
        self._lru[t] = (arr, res)
        return arr

    def close(self) -> None:
        for _arr, res in self._lru.values():
            res.release()
        self._lru.clear()


def _sample_pairs(pair_d: np.ndarray, mask: np.ndarray, n: int) -> list[tuple[int, int]]:
    """Deterministic sample of ``mask``-ed pairs: the largest contributions
    plus an even spread over the rest."""
    idx = np.argwhere(mask)
    if len(idx) == 0:
        return []
    mag = np.abs(pair_d[idx[:, 0], idx[:, 1]])
    order = np.argsort(-mag, kind="stable")
    if len(order) <= n:
        chosen = order
    else:
        head = order[: n // 2]
        rest = order[n // 2:]
        spread = rest[np.linspace(0, len(rest) - 1, n - n // 2).astype(int)]
        chosen = np.unique(np.concatenate([head, spread]))
    return [(int(idx[k, 0]), int(idx[k, 1])) for k in chosen]


def _row(b: TiledTensor, i: int, xp_is_cupy: bool) -> Any:
    """Row ``i`` of ``B`` (``(nvir, naux)``, float64) on the device or the host."""
    t = i // b.tile_rows
    lo, hi = b.tile_range(t)
    if b.home == "vram":
        row = b.device(lo, hi)[i - lo]
        return row if xp_is_cupy else to_host(row)
    row_h = np.ascontiguousarray(b.host(lo, hi)[i - lo]) if b.home == "ram" \
        else np.array(b._host[i])
    return to_device(row_h) if xp_is_cupy else row_h


def _row_partials(xp: Any, bi: Any, bj: Any, rows: Any, eo_i: float, eo_j: float,
                  ev: Any, dtype: np.dtype) -> tuple[float, float]:
    """Partial pair sums over virtual rows ``a in rows`` (all ``b``) with the
    GEMM carried out in ``dtype`` exactly as the production kernel does."""
    bi_t = bi.astype(dtype, copy=False)
    bj_t = bj.astype(dtype, copy=False)
    g_ij = xp.matmul(bi_t[rows], bj_t.T)            # (|S|, nvir): (ia|jb)
    g_ji = xp.matmul(bj_t[rows], bi_t.T)            # (|S|, nvir): (ja|ib) = (ib|ja)
    den = (eo_i + eo_j) - ev[rows][:, None] - ev[None, :]
    t = (g_ij / den.astype(dtype)).astype(np.float64)
    d = float((t * g_ij.astype(np.float64)).sum())
    x = float((t * g_ji.astype(np.float64)).sum())
    return d, x


def _verify_reduced(b: TiledTensor, eo: np.ndarray, ev: np.ndarray, pair_d: np.ndarray,
                    pair_x: np.ndarray, reduced_mask: np.ndarray, dtype: np.dtype,
                    cuda: Any, n_pairs: int, n_rows: int) -> dict[str, Any]:
    """Compare float32 and float64 partial sums for a sample of pair rows."""
    prof = get_profiler()
    nvir = b.shape[1]
    samples = _sample_pairs(pair_d, reduced_mask, n_pairs)
    rows_np = np.unique(np.linspace(0, nvir - 1, min(nvir, n_rows)).astype(np.int64))
    use_gpu = cuda is not None
    xp = cuda.cp if use_gpu else np
    rows = xp.asarray(rows_np)
    ev_x = xp.asarray(ev)
    rel_d = rel_x = 0.0
    t0 = time.perf_counter()
    with prof.region("mp2:verify", device="gpu" if use_gpu else "cpu"):
        for (i, j) in samples:
            bi = _row(b, i, use_gpu)
            bj = bi if i == j else _row(b, j, use_gpu)
            d64, x64 = _row_partials(xp, bi, bj, rows, eo[i], eo[j], ev_x, np.dtype(np.float64))
            d32, x32 = _row_partials(xp, bi, bj, rows, eo[i], eo[j], ev_x, dtype)
            if d64 != 0.0:
                rel_d = max(rel_d, abs(d32 - d64) / abs(d64))
                # the exchange sum can be small through cancellation: measure
                # its error against the direct sum of the same rows
                rel_x = max(rel_x, abs(x32 - x64) / abs(d64))
    low = np.tril(np.ones_like(reduced_mask, dtype=bool))
    w = np.where(np.eye(len(eo), dtype=bool), 1.0, 2.0)
    scale = float((np.abs(pair_d) * w)[reduced_mask & low].sum())
    bound_os = rel_d * scale
    bound_ss = (rel_d + rel_x) * scale
    return {"samples": len(samples), "rows_per_sample": int(len(rows_np)),
            "max_rel_err_direct": rel_d, "max_rel_err_exchange": rel_x,
            "error_bound_os": bound_os, "error_bound_ss": bound_ss,
            "error_bound_total": bound_os + bound_ss, "seconds": time.perf_counter() - t0}


def small_problem(nocc: int, nvir: int, naux: int) -> Optional[dict[str, Any]]:
    """Decide whether a DF-MP2 job is too small for the heterogeneous path.

    The streamed integral pipeline, device selection and partitioning cost a
    roughly constant 0.05-0.1 s per calculation on the reference machine
    (thread start-up, CUDA launches, memory queries).  PySCF's plain loop has
    no such cost, so below a certain size it simply is the faster
    implementation and ``device="auto"`` should use it.  Size is measured as
    the time the pair GEMMs would take at the calibrated CPU rate ("ideal pair
    seconds"); the threshold ``tuning['mp2_upstream_below_s']`` (default
    0.02 s, about 1.5e9 FLOP here) is where the two implementations were
    measured to break even, see BENCHMARK_RESULTS.md.

    Returns ``None`` for a job that should be accelerated, otherwise the
    details of the decision.
    """
    limit = float(get_config().tuning.get("mp2_upstream_below_s", 0.02))
    if limit <= 0.0:
        return None
    flops = float(nocc) * (nocc + 1) * nvir * nvir * naux      # 2 * pairs(j<=i) * nvir^2 * naux
    rate = get_cost_model().gemm_rate("cpu", np.float64, 2048, 2048, 2048, corrected=False)
    ideal = flops / max(rate, 1.0)
    if ideal >= limit:
        return None
    return {"reason": "small problem: fixed cost of the heterogeneous path exceeds the gain",
            "ideal_pair_seconds": ideal, "threshold_seconds": limit, "pair_flops": flops}


def rmp2_energy(b: TiledTensor, e_occ: np.ndarray, e_vir: np.ndarray, *,
                device: Optional[str] = None, precision: Optional[str] = None,
                with_t2: bool = False) -> MP2Result:
    """DF-RMP2 same-spin / opposite-spin correlation energies from ``B``.

    ``device``: ``"cpu"``, ``"cuda"``, ``"hybrid"`` or ``"auto"`` (default: the
    configured policy).  ``precision``: a mode name (default: configured).
    ``with_t2`` additionally returns the amplitudes ``t2[i,j,a,b]`` (float64,
    which forces the float64 path).
    """
    cfg = get_config()
    prof = get_profiler()
    device = device or cfg.device
    if device not in ("auto", "cpu", "cuda", "hybrid"):
        raise ValueError(f"unknown device policy {device!r}")
    policy = get_policy(precision)
    nocc, nvir, naux = b.shape
    eo = np.ascontiguousarray(e_occ, dtype=np.float64)
    ev = np.ascontiguousarray(e_vir, dtype=np.float64)
    if eo.shape != (nocc,) or ev.shape != (nvir,):
        raise ValueError("orbital energies do not match the shape of B")
    info: dict[str, Any] = {"nocc": nocc, "nvir": nvir, "naux": naux, "home": b.home,
                            "precision_mode": policy.name}
    if nocc == 0 or nvir == 0:
        z = np.zeros((nocc, nocc))
        t2 = np.zeros((nocc, nocc, nvir, nvir)) if with_t2 else None
        return MP2Result(0.0, 0.0, z, z.copy(), t2, info)

    cuda = get_cuda_backend() if device != "cpu" else None
    if device == "cuda" and cuda is None:
        raise RuntimeError("device='cuda' requested but no usable CUDA device is available")
    notes: list[str] = []
    if with_t2 and policy.reduced:
        notes.append("amplitudes requested: float64 path used instead of the reduced-precision one")
        policy = get_policy("strict")
    gdt = np.dtype(policy.gpu_gemm_dtype)
    if cuda is not None and gdt != np.float64:
        # reduced precision must pay for its float64 verification: below a
        # (predicted) float64 run time it cannot, and float64 is used directly
        flops = float(nocc) * (nocc + 1) * nvir * nvir * naux
        t64 = flops / get_cost_model().gemm_rate("gpu", np.float64, 4 * nvir, naux, 4 * nvir)
        if t64 < float(cfg.tuning.get("mp2_fp32_min_seconds", 0.25)):
            notes.append(f"float64 used: predicted float64 time {t64:.3f} s is too short for "
                         "reduced precision to pay off")
            gdt = np.dtype(np.float64)

    res = _run(b, eo, ev, cuda, device, gdt, with_t2, info)
    verification: Optional[dict[str, Any]] = None
    reverted = False
    if cuda is not None and gdt != np.float64 and res["reduced_mask"].any() and policy.verify:
        n_low = int(np.count_nonzero(np.tril(res["reduced_mask"])))
        verification = _verify_reduced(
            b, eo, ev, res["pair_d"], res["pair_x"], res["reduced_mask"], gdt, cuda,
            n_pairs=int(cfg.tuning.get("mp2_verify_pairs", min(24, max(6, n_low // 40)))),
            n_rows=int(cfg.tuning.get("mp2_verify_rows", 32)))
        e_now = _energies(res)
        tol = policy.energy_tol * max(1.0, abs(e_now[0] + e_now[1]))
        verification["tolerance"] = tol
        verification["passed"] = verification["error_bound_total"] <= tol
        if not verification["passed"]:
            msg = (f"HyperQC DF-MP2 ({policy.name}): estimated float32 error bound "
                   f"{verification['error_bound_total']:.2e} Eh exceeds the tolerance {tol:.2e} Eh")
            if policy.auto_revert:
                warnings.warn(msg + "; recomputing in float64.", HyperQCPrecisionWarning,
                              stacklevel=2)
                prof.record_decision("mp2:precision", "revert-to-float64", **verification)
                res = _run(b, eo, ev, cuda, device, np.dtype(np.float64), with_t2, info)
                reverted = True
            else:
                warnings.warn(msg + "; result kept (precision mode does not auto-revert).",
                              HyperQCPrecisionWarning, stacklevel=2)
    e_os, e_ss = _energies(res)
    info.update(device=res["choice"], gpu_gemm_dtype=("float64" if reverted else gdt.name)
                if res["choice"] != "cpu" else None, cpu_kernel=res["cpu_kernel"],
                partition=res["partition"], n_blocks=res["n_blocks"], block_shape=res["block_shape"],
                wasted_pair_fraction=res["wasted"], t_pairs=res["seconds"],
                tile_cache=res["tile_cache"], verification=verification, reverted=reverted,
                notes=notes + res["notes"])
    low = np.tril(np.ones((nocc, nocc), dtype=bool))
    pair_d = np.where(low, res["pair_d"], 0.0)
    pair_x = np.where(low, res["pair_x"], 0.0)
    pair_d[res["libmp_mask"]] = np.nan          # only block totals exist for these pairs
    pair_x[res["libmp_mask"]] = np.nan
    return MP2Result(e_os, e_ss, pair_d, pair_x, res["t2"], info)


def _energies(res: dict[str, Any]) -> tuple[float, float]:
    """(E_os, E_ss): lower triangles of the pair sums (compensated summation)
    plus the block totals of the pairs evaluated by PySCF's libmp kernel."""
    pair_d, pair_x = res["pair_d"], res["pair_x"]
    il = np.tril_indices(pair_d.shape[0], -1)
    e_d = math.fsum(2.0 * pair_d[il]) + math.fsum(np.diag(pair_d)) + res["extra_d"]
    e_x = math.fsum(2.0 * pair_x[il]) + math.fsum(np.diag(pair_x)) + res["extra_x"]
    return e_d, e_d - e_x


def _run(b: TiledTensor, eo: np.ndarray, ev: np.ndarray, cuda: Any, device: str,
         gdt: np.dtype, with_t2: bool, info: dict[str, Any]) -> dict[str, Any]:
    """One pass over all pair blocks with the GPU GEMM in ``gdt``."""
    cfg = get_config()
    prof = get_profiler()
    mgr = get_memory_manager()
    model = get_cost_model()
    nocc, nvir, naux = b.shape
    tr = b.tile_rows
    notes: list[str] = []
    tile_bytes64 = tr * nvir * naux * 8

    # ---- can the CPU take part? ------------------------------------------------
    cpu_ok = device != "cuda"
    host_cap = 2
    if cpu_ok and b.home != "ram":
        host_cap = int(0.5 * mgr.available("ram") // max(1, tile_bytes64))
        if host_cap < 2:
            cpu_ok = False
            notes.append("CPU excluded: not enough RAM for two host tiles of B")
    cpu_g_bytes = min(int(cfg.tuning.get("mp2_cpu_block_bytes", 512 * _MIB)),
                      int(0.25 * mgr.available("ram")))

    # ---- can the GPU take part? ------------------------------------------------
    gpu_ok = cuda is not None
    gpu_g_bytes = 0
    cache_bytes = 0
    direct = b.home == "vram" and b.dtype == gdt
    if gpu_ok:
        avail = mgr.available("vram")
        if not direct:
            tile_g = tr * nvir * naux * gdt.itemsize
            total_g = nocc * nvir * naux * gdt.itemsize
            cache_bytes = int(min(total_g, max(2 * tile_g, 0.6 * avail)))
            if 2 * tile_g > 0.8 * avail:
                gpu_ok = False
                notes.append("GPU excluded: two tiles of B do not fit in the VRAM budget")
        if gpu_ok:
            gpu_g_bytes = min(int(cfg.tuning.get("mp2_gpu_block_bytes", 768 * _MIB)),
                              int(0.5 * (avail - cache_bytes)))
            scale = 4 if with_t2 else 1          # amplitudes need device temporaries
            if gpu_g_bytes // scale < nvir * nvir * gdt.itemsize:
                gpu_ok = False
                notes.append("GPU excluded: one pair block does not fit in the VRAM budget")
            gpu_g_bytes //= scale
    if not gpu_ok and not cpu_ok:
        raise HyperQCMemoryError("DF-MP2: neither device has the memory for one pair block "
                                 f"({'; '.join(notes)})")
    if device == "cuda" and not gpu_ok:
        raise HyperQCMemoryError(f"DF-MP2 with device='cuda': {'; '.join(notes)}")

    # ---- block shape -----------------------------------------------------------
    elems = float("inf")
    if gpu_ok:
        elems = min(elems, gpu_g_bytes / gdt.itemsize)
    if cpu_ok:
        elems = min(elems, cpu_g_bytes / 8)
    max_pairs = max(1, int(elems // (nvir * nvir)))          # occupied pairs per block
    max_i = max_j = tr
    while max_i * max_j > max_pairs and (max_i > 1 or max_j > 1):
        if max_i >= max_j:
            max_i = (max_i + 1) // 2
        else:
            max_j = (max_j + 1) // 2
    # slivers on the diagonal: at most ~5 % of the pairs computed in vain
    diag_i = max(1, min(max_i, 1 + int(0.05 * (nocc + 1))))
    diag_j = max(1, min(tr, max_pairs // diag_i))
    blocks = plan_pair_blocks(nocc, tr, max_i, max_j, diag_i, diag_j)
    unit = 2.0 * nvir * nvir * naux
    jobs = [Job(k, unit * (blk[1] - blk[0]) * (blk[3] - blk[2]), blk)
            for k, blk in enumerate(blocks)]
    computed = sum((i1 - i0) * (j1 - j0) for (i0, i1, j0, j1) in blocks)
    useful = nocc * (nocc + 1) // 2
    max_elems = max((i1 - i0) * (j1 - j0) for (i0, i1, j0, j1) in blocks) * nvir * nvir
    max_part = max((i1 - i0) * (j1 - j0) for (i0, i1, j0, j1) in blocks) * nvir
    flops = float(sum(j.cost for j in jobs))

    # ---- device choice ---------------------------------------------------------
    m_typ, n_typ = max_i * nvir, max_j * nvir
    r_c = model.gemm_rate("cpu", np.float64, m_typ, naux, n_typ)
    r_g = model.gemm_rate("gpu", gdt, m_typ, naux, n_typ) if gpu_ok else 0.0
    keep_c, keep_g = model.retention()
    t_cpu = flops / r_c if cpu_ok else float("inf")
    t_gpu = flops / r_g if gpu_ok else float("inf")
    t_hyb = flops / (r_c * keep_c + r_g * keep_g) if (cpu_ok and gpu_ok) else float("inf")
    if not gpu_ok:
        choice = "cpu"
    elif not cpu_ok or device == "cuda":
        choice = "cuda"
    elif device == "hybrid":
        choice = "hybrid"
    else:
        best_single = "cuda" if t_gpu <= t_cpu else "cpu"
        gain = min(t_cpu, t_gpu) / t_hyb
        choice = "hybrid" if (cfg.adaptive_scheduling and len(jobs) >= 4
                              and gain >= model.hybrid_min_gain) else best_single
    def _fin(x: float) -> Optional[float]:
        return x if math.isfinite(x) else None

    prof.record_decision("mp2:device", choice, requested=device, gpu_dtype=gdt.name,
                         t_cpu_pred=_fin(t_cpu), t_gpu_pred=_fin(t_gpu),
                         t_hybrid_pred=_fin(t_hyb), n_blocks=len(jobs), flops=flops)
    if device in ("hybrid", "cuda") and choice == "cpu":
        notes.append(f"device='{device}' requested but the GPU is unavailable for this problem")
    use_gpu = choice in ("cuda", "hybrid")
    use_cpu = choice in ("cpu", "hybrid")

    # ---- shared state ----------------------------------------------------------
    pd_h = np.zeros((nocc, nocc))
    px_h = np.zeros((nocc, nocc))
    gpu_done = np.zeros((nocc, nocc), dtype=bool)
    t2 = np.zeros((nocc, nocc, nvir, nvir)) if with_t2 else None
    host_tiles = _HostTiles(b, host_cap) if use_cpu else None
    dev_tiles = _DeviceTiles(b, gdt, cache_bytes) if use_gpu else None
    st: dict[str, Any] = {}
    reservations: list[Any] = []

    def fill_t2(i0: int, i1: int, j0: int, j1: int, tblk: np.ndarray) -> None:
        """``tblk[i, j, a, b]`` for the block; mirrored into ``t2[j, i, b, a]``."""
        assert t2 is not None
        for i in range(i0, i1):
            for j in range(j0, j1):
                t2[i, j] = tblk[i - i0, j - j0]
                if i != j:
                    t2[j, i] = tblk[i - i0, j - j0].T

    # ---- GPU executor ----------------------------------------------------------
    def gpu_setup() -> None:
        cp = cuda.cp
        reservations.append(mgr.reserve("vram", max_elems * gdt.itemsize + 2 * max_part * 8,
                                        "mp2 pair block"))
        st["g"] = cp.empty(max_elems, dtype=gdt)
        st["pd"] = cp.empty(max_part, dtype=np.float64)
        st["px"] = cp.empty(max_part, dtype=np.float64)
        st["eo"] = cp.asarray(eo)
        st["ev"] = cp.asarray(ev)
        st["acc_d"] = cp.zeros((nocc, nocc), dtype=np.float64)
        st["acc_x"] = cp.zeros((nocc, nocc), dtype=np.float64)
        st["kern"] = _reduce_kernel(cp, gdt)

    def gpu_job(job: Job) -> None:
        from cupy import cublas

        cp = cuda.cp
        i0, i1, j0, j1 = job.payload
        n_i, n_j = i1 - i0, j1 - j0
        t_i, t_j = i0 // tr, j0 // tr
        assert dev_tiles is not None
        bi_tile = dev_tiles.acquire(t_i)
        try:
            bj_tile = dev_tiles.acquire(t_j)
            try:
                a = bi_tile[i0 - t_i * tr: i1 - t_i * tr].reshape(n_i * nvir, naux)
                bm = bj_tile[j0 - t_j * tr: j1 - t_j * tr].reshape(n_j * nvir, naux)
                g = st["g"][: n_i * nvir * n_j * nvir].reshape(n_i * nvir, n_j * nvir)
                cublas.gemm("N", "T", a, bm, out=g)
                n = n_i * n_j * nvir
                st["kern"](((n + 127) // 128,), (128,),
                           (g, st["eo"][i0:i1], st["eo"][j0:j1], st["ev"],
                            np.int32(n_i), np.int32(n_j), np.int32(nvir), st["pd"], st["px"]))
                st["acc_d"][i0:i1, j0:j1] = st["pd"][:n].reshape(n_i, n_j, nvir).sum(axis=2)
                st["acc_x"][i0:i1, j0:j1] = st["px"][:n].reshape(n_i, n_j, nvir).sum(axis=2)
                if t2 is not None:
                    den = (st["eo"][i0:i1, None, None, None] + st["eo"][None, None, j0:j1, None]
                           - st["ev"][None, :, None, None] - st["ev"][None, None, None, :])
                    tblk = to_host(cp.ascontiguousarray(
                        (g.reshape(n_i, nvir, n_j, nvir) / den).transpose(0, 2, 1, 3)))
                    fill_t2(i0, i1, j0, j1, tblk)
                gpu_done[i0:i1, j0:j1] = True
            finally:
                dev_tiles.release(t_j)
        finally:
            dev_tiles.release(t_i)

    def gpu_teardown() -> None:
        cp = cuda.cp
        if "acc_d" in st:
            # only blocks whose kernels were all queued are taken from the device
            st["acc_d_h"] = cp.asnumpy(st["acc_d"])
            st["acc_x_h"] = cp.asnumpy(st["acc_x"])
        for key in ("g", "pd", "px", "eo", "ev", "acc_d", "acc_x"):
            st.pop(key, None)
        for res in reservations:
            res.release()
        reservations.clear()

    # ---- CPU executor ----------------------------------------------------------
    # Two interchangeable float64 kernels:
    #   "libmp" : PySCF's C routine -- one serial GEMM per pair, OpenMP over the
    #             pairs, no wasted pairs; its speed depends on the BLAS kernel
    #             PySCF's bundled OpenBLAS selected at load time;
    #   "numpy" : one threaded GEMM per block (NumPy's OpenBLAS) + a NumPy
    #             reduction.
    # Which one is faster depends on the block shape and on the BLAS situation
    # of the installation (measured 15-30 vs 45-55 GFLOP/s with PySCF's stock
    # kernel, 40-60 vs 30-55 with a tuned one), so the first CPU jobs time
    # both and the faster one is kept.
    dvv = -(ev[:, None] + ev[None, :])
    moevv = np.ascontiguousarray(ev[:, None] + ev[None, :])
    cpu_bufs: dict[str, np.ndarray] = {}
    cpu_tot = [0.0, 0.0]                      # weighted sums of the libmp blocks
    libmp_done = np.zeros((nocc, nocc), dtype=bool)
    forced = cfg.tuning.get("mp2_cpu_kernel")
    cpu_sel: dict[str, Any] = {"rates": {}, "choice": forced, "trials": {"libmp": 0, "numpy": 0}}
    libmp_drv = _libmp_driver()
    if libmp_drv is None and forced != "numpy":
        cpu_sel["choice"] = "numpy"

    def cpu_block_libmp(i0: int, i1: int, j0: int, j1: int, bi: np.ndarray, bj: np.ndarray) -> None:
        import ctypes

        n_i, n_j = i1 - i0, j1 - j0
        ed = np.zeros(1)
        ex = np.zeros(1)
        moeoo = np.ascontiguousarray(eo[i0:i1, None] + eo[None, j0:j1])
        vp = ctypes.c_void_p
        t2_ptr = t2.ctypes.data_as(vp) if t2 is not None else None
        libmp_drv(ed.ctypes.data_as(vp), ex.ctypes.data_as(vp), ctypes.c_int(1),
                  bi.ctypes.data_as(vp), bj.ctypes.data_as(vp),
                  ctypes.c_int(i0), ctypes.c_int(j0), ctypes.c_int(n_i), ctypes.c_int(n_j),
                  ctypes.c_int(nocc), ctypes.c_int(nvir), ctypes.c_int(naux),
                  moeoo.ctypes.data_as(vp), moevv.ctypes.data_as(vp), t2_ptr, ctypes.c_int(0))
        cpu_tot[0] += float(ed[0])            # sum_pairs w * sum_ab g^2 / D
        cpu_tot[1] -= float(ex[0])            # libmp returns the exchange sum negated
        libmp_done[i0:i1, j0:j1] = True

    def cpu_block_numpy(i0: int, i1: int, j0: int, j1: int, bi: np.ndarray, bj: np.ndarray) -> None:
        n_i, n_j = i1 - i0, j1 - j0
        if "g" not in cpu_bufs:
            cpu_bufs["g"] = np.empty(max_elems)
            cpu_bufs["d"] = np.empty((nvir, nvir))
            cpu_bufs["t"] = np.empty((nvir, nvir))
        g = cpu_bufs["g"][: n_i * nvir * n_j * nvir].reshape(n_i * nvir, n_j * nvir)
        np.matmul(bi.reshape(n_i * nvir, naux), bj.reshape(n_j * nvir, naux).T, out=g)
        g4 = g.reshape(n_i, nvir, n_j, nvir)
        dbuf, tbuf = cpu_bufs["d"], cpu_bufs["t"]
        for i in range(n_i):
            for j in range(n_j):
                gi, gj = i0 + i, j0 + j
                if gj > gi:
                    continue                          # pair belongs to the other triangle
                gij = g4[i, :, j, :]
                np.add(dvv, eo[gi] + eo[gj], out=dbuf)
                np.divide(gij, dbuf, out=tbuf)
                pd_h[gi, gj] = np.einsum("ab,ab->", tbuf, gij)
                px_h[gi, gj] = np.einsum("ab,ba->", tbuf, gij)
                if t2 is not None:
                    t2[gi, gj] = tbuf
                    if gi != gj:
                        t2[gj, gi] = tbuf.T

    def cpu_job(job: Job) -> None:
        i0, i1, j0, j1 = job.payload
        t_i, t_j = i0 // tr, j0 // tr
        assert host_tiles is not None
        bi = np.ascontiguousarray(host_tiles.get(t_i)[i0 - t_i * tr: i1 - t_i * tr])
        bj = np.ascontiguousarray(host_tiles.get(t_j)[j0 - t_j * tr: j1 - t_j * tr])
        kern = cpu_sel["choice"]
        if kern is None:                              # still measuring
            kern = "libmp" if cpu_sel["trials"]["libmp"] <= cpu_sel["trials"]["numpy"] else "numpy"
        t_k = time.perf_counter()
        (cpu_block_libmp if kern == "libmp" else cpu_block_numpy)(i0, i1, j0, j1, bi, bj)
        t_k = time.perf_counter() - t_k
        if cpu_sel["choice"] is None:
            useful = sum(1 for i in range(i0, i1) for j in range(j0, j1) if j <= i)
            cpu_sel["trials"][kern] += 1
            cpu_sel["rates"].setdefault(kern, []).append(useful * unit / max(t_k, 1e-9))
            if min(cpu_sel["trials"].values()) >= 2:
                best = {k: max(v) for k, v in cpu_sel["rates"].items()}
                cpu_sel["choice"] = max(best, key=best.get)       # type: ignore[arg-type]
                prof.record_decision("mp2:cpu-kernel", cpu_sel["choice"],
                                     **{f"{k}_gflops": v / 1e9 for k, v in best.items()})

    rates = {"cpu": r_c * (keep_c if use_gpu else 1.0), "gpu": max(r_g, 1.0)}
    t0 = time.perf_counter()
    try:
        try:
            part = run_partitioned(jobs, cpu_job if use_cpu else None, gpu_job if use_gpu else None,
                                   rates, name="mp2:pairs",
                                   predicted_gpu_fraction=(r_g * keep_g / (r_g * keep_g + r_c * keep_c)
                                                           if choice == "hybrid" else
                                                           (1.0 if use_gpu else 0.0)),
                                   gpu_setup=gpu_setup if use_gpu else None,
                                   gpu_teardown=gpu_teardown if use_gpu else None)
        except HyperQCMemoryError as exc:
            # GPU-only run that ran out of device memory: finish on the CPU
            if use_cpu or device == "cuda" or not cpu_ok:
                raise
            warnings.warn(f"HyperQC DF-MP2: {exc}; continuing on the CPU.",
                          HyperQCFallbackWarning, stacklevel=3)
            prof.record_fallback("mp2 pair energies", str(exc), "cpu")
            host_tiles = _HostTiles(b, host_cap)
            pending = [j for j in jobs if not gpu_done[j.payload[0], j.payload[2]]]
            part = run_partitioned(pending, cpu_job, None, {"cpu": r_c}, name="mp2:pairs")
            part.gpu_failed = True
            choice = "cpu-after-gpu-oom"
    finally:
        tile_cache = dev_tiles.stats() if dev_tiles is not None else None
        if dev_tiles is not None:
            dev_tiles.close()
        if host_tiles is not None:
            host_tiles.close()
    seconds = time.perf_counter() - t0
    if part.gpu_failed and choice == "hybrid":
        notes.append(f"GPU retired during the run ({part.gpu_error}); the CPU finished the work")
    pair_d, pair_x = pd_h, px_h
    if gpu_done.any() and "acc_d_h" not in st:
        raise RuntimeError("HyperQC DF-MP2: the GPU pair energies could not be read back")
    if "acc_d_h" in st:
        pair_d = np.where(gpu_done, st["acc_d_h"], pd_h)
        pair_x = np.where(gpu_done, st["acc_x_h"], px_h)
    reduced_mask = gpu_done.copy() if gdt != np.float64 else np.zeros_like(gpu_done)
    # a block is finished by exactly one kernel; a GPU block that was re-queued
    # after a failure is taken from the CPU
    low = np.tril(np.ones((nocc, nocc), dtype=bool))
    if (libmp_done & gpu_done).any():
        raise RuntimeError("HyperQC DF-MP2: a pair block was evaluated twice")
    cpu_kernel = None
    if use_cpu or choice == "cpu-after-gpu-oom":
        cpu_kernel = {"choice": cpu_sel["choice"],
                      "measured_gflops": {k: max(v) / 1e9 for k, v in cpu_sel["rates"].items()},
                      "libmp_pairs": int(np.count_nonzero(libmp_done & low))}
    return {"pair_d": pair_d, "pair_x": pair_x, "extra_d": cpu_tot[0], "extra_x": cpu_tot[1],
            "libmp_mask": libmp_done & low, "cpu_kernel": cpu_kernel, "t2": t2, "choice": choice,
            "partition": part.as_dict(), "n_blocks": len(jobs),
            "block_shape": {"max_i": max_i, "max_j": max_j, "diag_i": diag_i, "tile_rows": tr},
            "wasted": (computed - useful) / useful, "seconds": seconds, "tile_cache": tile_cache,
            "reduced_mask": reduced_mask, "notes": notes}
