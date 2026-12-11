"""Density-fitting integral pipelines.

``build_ovL`` produces the fitted three-index tensor

    B[i, a, Q] = sum_P (ia|P) [J^-1/2]_PQ ,      J_PQ = (P|Q)

as a :class:`~hyperqc.memory.tensor.TiledTensor` (tiles = occupied orbitals).
``build_ovL_from_cderi`` produces the same tensor from an already fitted AO
tensor held by a PySCF ``DF`` object (the case of a density-fitted SCF).

Pipeline (the heterogeneous part)::

    CPU  libcint (OpenMP)  --writes-->  pinned buffer  --async PCIe-->  GPU
         (mu nu|P) for a block of auxiliary shells         unpack, 2 x GEMM
                                                           -> (ia|P) block

The CPU generates the next integral block while the GPU transforms the
previous one (:class:`~hyperqc.memory.transfers.BlockStreamer`); which side is
the bottleneck is measured and reported.  Without a GPU the same blocks are
transformed with PySCF's OpenMP ``nr_e2`` kernel.

Numerical policy: integrals, the AO->MO transformation and the metric
decomposition are *always* float64 (the Coulomb metric is ill-conditioned);
only the finished tensor may be handed out in float32 on request.
"""
from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

import numpy as np
import scipy.linalg as sla

from ..backends import get_cuda_backend
from ..core.profiler import get_profiler
from ..errors import HyperQCFallbackWarning, HyperQCMemoryError
from ..hardware.topology import limit_threads, thread_budget
from ..memory.allocator import get_memory_manager
from ..memory.tensor import TiledTensor
from ..memory.transfers import BlockStreamer, to_device, to_host

__all__ = ["decompose_metric", "aux_shell_blocks", "build_ovL", "build_ovL_from_cderi",
           "OvLInfo", "LINEAR_DEP_THR"]

#: threshold below which eigenvectors of the Coulomb metric are discarded when
#: it is not positive definite (the value of ``pyscf.mp.dfmp2.THRESH_LINDEP``)
LINEAR_DEP_THR = 1e-10


def decompose_metric(auxmol: Any, lindep: float = LINEAR_DEP_THR) -> tuple[np.ndarray, str]:
    """Return ``W`` (``B = (ia|P) W^T``, ``W^T W = J^-1``) and the algorithm used.

    Mirrors PySCF's direct DF-MP2 integral code: Cholesky first; if the metric
    is numerically singular, an eigen-decomposition that drops eigenvectors
    with ``|eigenvalue| <= lindep``.  ``W`` has shape ``(naux_kept, naux)``.
    Any valid ``W`` yields the same four-index integrals, hence the same
    energy; PySCF's symmetric ``J^-1/2`` and the rectangular form used here
    differ only by an orthogonal transformation of the fitting index.
    """
    j2c = auxmol.intor("int2c2e", hermi=1)
    try:
        low = sla.cholesky(j2c, lower=True, check_finite=False)
        # explicit inverse of the triangular factor: cond(L) = sqrt(cond(J))
        w = sla.solve_triangular(low, np.eye(low.shape[0]), lower=True, check_finite=False)
        return w, "cd"
    except sla.LinAlgError:
        e, v = sla.eigh(j2c)
        keep = np.abs(e) > lindep
        w = (v[:, keep] / np.sqrt(e[keep])).T
        return np.ascontiguousarray(w), "eig"


def aux_shell_blocks(auxmol: Any, max_functions: int) -> list[tuple[int, int, int, int]]:
    """Group auxiliary shells into blocks of at most ``max_functions`` functions.

    Returns ``(shell_lo, shell_hi, func_lo, func_hi)`` tuples.  A single shell
    larger than ``max_functions`` forms a block of its own.
    """
    loc = auxmol.ao_loc_nr()
    blocks = []
    s0 = 0
    nbas = auxmol.nbas
    while s0 < nbas:
        s1 = s0 + 1
        while s1 < nbas and loc[s1 + 1] - loc[s0] <= max_functions:
            s1 += 1
        blocks.append((s0, s1, int(loc[s0]), int(loc[s1])))
        s0 = s1
    return blocks


@dataclass
class OvLInfo:
    nocc: int = 0
    nvir: int = 0
    naux: int = 0
    naux_raw: int = 0
    source: str = "direct"          # "direct" (libcint) | "cderi" (saved AO tensor)
    metric_algorithm: str = "cd"
    home: str = "ram"
    transform_device: str = "cpu"
    n_blocks: int = 0
    t_metric: float = 0.0
    t_integrals: float = 0.0        # host time producing blocks (libcint / CDERI reads)
    t_transform: float = 0.0        # wall time of the block loop
    t_fit: float = 0.0
    t_total: float = 0.0
    fit_mode: str = "none"          # "streamed" (inside the block loop) | "tiled" | "none"
    stream: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


def _tril_gather_index(cp: Any, nao: int) -> Any:
    """``(nao, nao)`` index into the lower-triangular packed pair list."""
    i = cp.arange(nao, dtype=cp.int64)
    hi = cp.maximum(i[:, None], i[None, :])
    lo = cp.minimum(i[:, None], i[None, :])
    return (hi * (hi + 1) // 2 + lo).astype(cp.int32)


def _tile_rows(nocc: int, nvir: int, naux: int) -> int:
    """Occupied orbitals per tile (default ~48 MiB; ``tuning['ovl_tile_bytes']``)."""
    from ..config import get_config

    target_bytes = int(get_config().tuning.get("ovl_tile_bytes", 48 * 2**20))
    return max(1, min(nocc, target_bytes // max(1, nvir * naux * 8)))


def _block_limit(cuda: Any, nao: int, nocc: int, nvir: int) -> tuple[Any, int]:
    """How many auxiliary functions one block may hold; drops the GPU if not even
    a single function fits."""
    mgr = get_memory_manager()
    npair = nao * (nao + 1) // 2
    if cuda is not None:
        # per auxiliary function on the device: 2 packed stream slots, the
        # unpacked square, the half-transformed block (twice: reorder) and the result
        per_p = (2 * npair + nao * nao + 2 * nao * nocc + 2 * nocc * nvir) * 8
        max_p = int(0.6 * mgr.available("vram") // per_p)
        pinned_cap = int(mgr.budget("pinned") // (2 * npair * 8))
        if pinned_cap >= 8:
            max_p = min(max_p, pinned_cap)
        if max_p >= 1:
            # The two host slots of the stream are page-locked, and locking is
            # slow (seconds per GiB): blocks only need to be large enough for
            # efficient GEMMs, so their size is capped in bytes (D-073).
            from ..config import get_config

            cap_bytes = int(get_config().tuning.get("ovl_stream_block_bytes", 64 * 2**20))
            if cap_bytes > 0:
                max_p = min(max_p, max(1, cap_bytes // (npair * 8)))
            return cuda, min(max_p, 512)
        cuda = None
    max_p = int(0.25 * mgr.available("ram") // ((npair + nocc * nvir) * 8))
    return None, max(1, min(max_p, 512))


def _accumulate_fit(cp: Any, blk: Any, wt: Any, f0: int, f1: int, c0: int, out: Any) -> None:
    """``out[:, c0:] += blk @ wt[f0:f1, c0:]`` on the device, without temporaries.

    ``blk`` is ``(rows, f1 - f0)``, ``wt`` is ``W^T`` as ``(naux_raw, naux)``
    and ``out`` is ``(rows, naux)``; all three are C-contiguous float64.  The
    column window is what makes this half as expensive as a full product when
    ``W`` is triangular (fitting function ``P`` only reaches columns ``>= P``),
    but a column window of a C-ordered array is not something
    ``cupy.cublas.gemm`` accepts, so cuBLAS is called directly on the
    transposed (column-major) picture:  ``out^T[c0:, :] += wt^T[c0:, f0:f1] @ blk^T``.
    """
    from cupy.cuda import device as _device
    from cupy_backends.cuda.libs import cublas as _cublas

    rows, n_p = blk.shape
    n_raw, naux = wt.shape
    m = naux - c0
    if m <= 0 or n_p == 0 or rows == 0:
        return
    if not (blk.flags.c_contiguous and wt.flags.c_contiguous and out.flags.c_contiguous):
        raise ValueError("_accumulate_fit needs C-contiguous operands")
    if blk.dtype != np.float64 or wt.dtype != np.float64 or out.dtype != np.float64:
        raise TypeError("_accumulate_fit is float64 only")
    if n_p != f1 - f0 or out.shape != (rows, naux) or not 0 <= f0 <= f1 <= n_raw:
        raise ValueError("_accumulate_fit: inconsistent shapes")
    one = np.array(1.0, dtype=np.float64)
    handle = _device.get_cublas_handle()
    mode = _cublas.getPointerMode(handle)
    _cublas.setPointerMode(handle, _cublas.CUBLAS_POINTER_MODE_HOST)
    try:
        _cublas.dgemm(handle, _cublas.CUBLAS_OP_N, _cublas.CUBLAS_OP_N, m, rows, n_p,
                      one.ctypes.data,
                      wt.data.ptr + (f0 * naux + c0) * 8, naux,
                      blk.data.ptr, n_p,
                      one.ctypes.data,
                      out.data.ptr + c0 * 8, naux)
    finally:
        _cublas.setPointerMode(handle, mode)


def _transform_blocks(cols: Sequence[tuple[int, int]], shape_of: Callable[[int], tuple[int, int]],
                      fill: Callable[[int, np.ndarray], None], occ_coeff: np.ndarray,
                      vir_coeff: np.ndarray, work: TiledTensor, cuda: Any, info: OvLInfo,
                      fit: Optional[tuple[np.ndarray, bool]] = None) -> None:
    """Transform packed AO blocks ``(P_blk, npair)`` into ``work[:, :, f0:f1]``.

    ``fill(k, buf)`` writes block ``k`` into a host buffer; ``cols[k]`` is the
    range of fitting functions it covers.

    With ``fit=(W, triangular)`` (GPU transform into a VRAM-resident tensor
    only) the metric is applied inside the loop: ``work`` then has the fitted
    width and every transformed block is folded into it at once,
    ``B += (ia|P_blk) W[:, P_blk]^T``.  The fit therefore overlaps with the
    integral generation instead of waiting for the last block.
    """
    from pyscf.ao2mo import _ao2mo

    prof = get_profiler()
    nao, nocc = occ_coeff.shape
    nvir = vir_coeff.shape[1]
    npair = nao * (nao + 1) // 2
    budget = thread_budget(gpu_active=cuda is not None)
    if cuda is not None:
        cp = cuda.cp
        c_occ = to_device(occ_coeff)
        c_vir = to_device(vir_coeff)
        gather = _tril_gather_index(cp, nao)
        wt_dev = out2d = None
        triangular = False
        if fit is not None:
            if work.home != "vram":
                raise ValueError("the streamed fit needs a VRAM-resident target")
            w, triangular = fit
            wt_dev = cuda.guard(lambda: to_device(np.ascontiguousarray(w.T)), "ovL fit")
            work._dev.fill(0.0)
            out2d = work._dev.reshape(nocc * nvir, w.shape[0])
        streamer = BlockStreamer(len(cols), shape_of, fill, dtype=np.float64, name="ovL")
        for k, packed in streamer:
            f0, f1 = cols[k]
            n_p = f1 - f0
            with prof.region("ovL:transform", device="gpu"):
                def _transform() -> Any:
                    full = cp.take(packed, gather, axis=1)                       # (P, mu, nu)
                    half = cp.matmul(full.reshape(n_p * nao, nao), c_occ)        # (P*mu, i)
                    del full
                    half = cp.ascontiguousarray(
                        half.reshape(n_p, nao, nocc).transpose(2, 0, 1))         # (i, P, mu)
                    blk = cp.matmul(half.reshape(nocc * n_p, nao), c_vir)        # (i*P, a)
                    return blk.reshape(nocc, n_p, nvir).transpose(0, 2, 1)       # (i, a, P)
                blk = cuda.guard(_transform, "ovL transform")
                if wt_dev is not None:
                    pass                                 # folded into B below
                elif work.home == "vram":
                    work._dev[:, :, f0:f1] = blk
                else:
                    work._host[:, :, f0:f1] = to_host(cp.ascontiguousarray(blk))
            if wt_dev is not None:
                with prof.region("ovL:fit", device="gpu"):
                    def _fit() -> None:
                        flat = cp.ascontiguousarray(blk).reshape(nocc * nvir, n_p)
                        _accumulate_fit(cp, flat, wt_dev, f0, f1, f0 if triangular else 0, out2d)
                    cuda.guard(_fit, "ovL fit")
            del blk
        st = streamer.stats
        info.stream = {"pinned": st.pinned, "bottleneck": st.bottleneck, "blocks": st.blocks,
                       "produce_s": st.produce_s, "upload_s": st.upload_s,
                       "consumer_wait_s": st.consumer_wait_s,
                       "producer_wait_s": st.producer_wait_s, "bytes": st.nbytes}
        cuda.synchronize()
        info.transform_device = "gpu"
    else:
        mo = np.asarray(np.hstack((occ_coeff, vir_coeff)), order="F")
        nmo = nocc + nvir
        buf = np.empty(max(shape_of(k)[0] for k in range(len(cols))) * npair)
        for k in range(len(cols)):
            f0, f1 = cols[k]
            n_p = f1 - f0
            view = buf[: n_p * npair].reshape(n_p, npair)
            fill(k, view)
            with prof.region("ovL:transform", device="cpu"), limit_threads(budget.cpu_compute):
                blk = _ao2mo.nr_e2(view, mo, (0, nocc, nocc, nmo), aosym="s2")   # (P, i*a)
                blk = blk.reshape(n_p, nocc, nvir).transpose(1, 2, 0)
                if work.home == "vram":
                    work._dev[:, :, f0:f1] = to_device(np.ascontiguousarray(blk))
                else:
                    work._host[:, :, f0:f1] = blk
        info.transform_device = "cpu"
    for t in range(work.n_tiles):       # the tiles were written behind write()'s back
        work._versions[t] += 1


def _run_transform(make_source: Callable[[int], tuple[list, Callable, Callable]],
                   occ_coeff: np.ndarray, vir_coeff: np.ndarray, naux_raw: int,
                   device: str, home: str, name: str, info: OvLInfo,
                   fit: Optional[tuple[np.ndarray, bool]] = None) -> tuple[TiledTensor, Any]:
    """Allocate the target tensor and run the block loop, with a CPU retry if
    the GPU runs out of memory part-way.

    ``fit=(W, triangular)`` asks for the metric to be applied inside the loop
    (see :func:`_transform_blocks`); that happens when the tensor lives in
    VRAM and ``tuning['ovl_streamed_fit']`` is not switched off.
    ``info.fit_mode`` tells the caller whether it did.
    """
    from ..config import get_config

    prof = get_profiler()
    mgr = get_memory_manager()
    nao, nocc = occ_coeff.shape
    nvir = vir_coeff.shape[1]
    cuda = get_cuda_backend() if device in ("auto", "cuda", "hybrid") else None
    if device == "cuda" and cuda is None:
        raise RuntimeError("device='cuda' requested but no usable CUDA device is available")
    raw_bytes = nocc * nvir * naux_raw * 8
    if home == "auto":
        if cuda is not None and raw_bytes <= 0.35 * mgr.available("vram"):
            home = "vram"
        else:
            home = mgr.choose_tier(raw_bytes, prefer=("ram", "disk"))
    cuda, max_p = _block_limit(cuda, nao, nocc, nvir)
    streamed = (fit is not None and cuda is not None and home == "vram"
                and bool(get_config().tuning.get("ovl_streamed_fit", True)))
    width = fit[0].shape[0] if streamed else naux_raw
    work = TiledTensor((nocc, nvir, width), np.float64,
                       tile_rows=_tile_rows(nocc, nvir, width), home=home,
                       name=name if streamed else f"{name}-raw")
    info.home = home
    info.fit_mode = "streamed" if streamed else "none"
    t0 = time.perf_counter()
    try:
        cols, shape_of, fill = make_source(max_p)
        info.n_blocks = len(cols)
        _transform_blocks(cols, shape_of, fill, occ_coeff, vir_coeff, work, cuda, info,
                          fit=fit if streamed else None)
    except HyperQCMemoryError as exc:
        if cuda is None:
            raise
        prof.record_fallback("ovL transform", f"GPU out of memory ({exc})", "cpu")
        warnings.warn("HyperQC: the GPU ran out of memory during the integral transformation; "
                      "repeating it on the CPU.", HyperQCFallbackWarning, stacklevel=3)
        if streamed:
            # the half-accumulated fit is useless: start again from raw integrals
            work.close()
            mgr.release_cached_device_memory()
            work = TiledTensor((nocc, nvir, naux_raw), np.float64,
                               tile_rows=_tile_rows(nocc, nvir, naux_raw),
                               home=mgr.choose_tier(raw_bytes, prefer=("ram", "disk")),
                               name=f"{name}-raw")
            info.home = work.home
            info.fit_mode = "none"
        else:
            mgr.release_cached_device_memory()
        cuda = None
        _none, max_p = _block_limit(None, nao, nocc, nvir)
        cols, shape_of, fill = make_source(max_p)
        info.n_blocks = len(cols)
        info.stream = {}
        _transform_blocks(cols, shape_of, fill, occ_coeff, vir_coeff, work, None, info)
    info.t_transform = time.perf_counter() - t0
    return work, cuda


def build_ovL(mol: Any, auxmol: Any, occ_coeff: np.ndarray, vir_coeff: np.ndarray, *,
              device: str = "auto", out_dtype: Any = np.float64,
              lindep: float = LINEAR_DEP_THR, name: str = "ovL",
              home: str = "auto") -> tuple[TiledTensor, OvLInfo]:
    """Integral-direct build of the fitted ``(nocc, nvir, naux)`` tensor."""
    from pyscf import gto

    prof = get_profiler()
    t_begin = time.perf_counter()
    occ_coeff = np.ascontiguousarray(occ_coeff, dtype=np.float64)
    vir_coeff = np.ascontiguousarray(vir_coeff, dtype=np.float64)
    nao, nocc = occ_coeff.shape
    nvir = vir_coeff.shape[1]
    naux_raw = auxmol.nao_nr()
    npair = nao * (nao + 1) // 2
    info = OvLInfo(nocc=nocc, nvir=nvir, naux_raw=naux_raw, source="direct")

    t0 = time.perf_counter()
    with prof.region("ovL:metric", device="cpu"):
        w, info.metric_algorithm = decompose_metric(auxmol, lindep)
    info.naux = w.shape[0]
    info.t_metric = time.perf_counter() - t0

    intor = gto.moleintor.ascint3(mol._add_suffix("int3c2e"))
    atm, bas, env = gto.mole.conc_env(mol._atm, mol._bas, mol._env,
                                      auxmol._atm, auxmol._bas, auxmol._env)
    ao_loc = gto.moleintor.make_loc(bas, intor)
    cintopt = gto.moleintor.make_cintopt(atm, bas, env, intor)
    nbas = mol.nbas
    t_ints = [0.0]

    def make_source(max_p: int) -> tuple[list, Callable, Callable]:
        blocks = aux_shell_blocks(auxmol, max_p)
        cols = [(b[2], b[3]) for b in blocks]
        t_ints[0] = 0.0

        def shape_of(k: int) -> tuple[int, int]:
            return (blocks[k][3] - blocks[k][2], npair)

        def fill(k: int, buf: np.ndarray) -> None:
            """libcint writes the ``(naux_blk, npair)`` block straight into ``buf``."""
            s0, s1 = blocks[k][0], blocks[k][1]
            t_i = time.perf_counter()
            shls = (0, nbas, 0, nbas, nbas + s0, nbas + s1)
            # getints3c lays the result out as (npair, naux_blk) in Fortran
            # order, i.e. (naux_blk, npair) in C order over the same memory.
            # libcint runs on PySCF's OpenMP pool (lib.num_threads).
            gto.moleintor.getints3c(intor, atm, bas, env, shls, 1, "s2ij", ao_loc, cintopt,
                                    out=buf)
            t_i = time.perf_counter() - t_i
            t_ints[0] += t_i
            prof.add_time("ovL:integrals", t_i, device="cpu", start=time.perf_counter() - t_i)
        return cols, shape_of, fill

    work, cuda = _run_transform(make_source, occ_coeff, vir_coeff, naux_raw, device, home,
                                name, info, fit=(w, info.metric_algorithm == "cd"))
    info.t_integrals = t_ints[0]

    t0 = time.perf_counter()
    if info.fit_mode == "streamed":
        # the fit ran (asynchronously) inside the block loop and is part of
        # t_transform; only the type conversion, if any, is left
        result = _retype(work, np.dtype(out_dtype), name)
        if cuda is not None:
            cuda.synchronize()
        info.t_fit = time.perf_counter() - t0
    else:
        result = _apply_metric(work, w, np.dtype(out_dtype), name, cuda)
        info.fit_mode = "tiled"
        info.t_fit = time.perf_counter() - t0
    info.home = result.home
    info.t_total = time.perf_counter() - t_begin
    prof.record_decision("ovL", info.transform_device, source="direct", home=result.home,
                         naux=info.naux, n_blocks=info.n_blocks, t_metric=info.t_metric,
                         t_integrals=info.t_integrals, t_transform=info.t_transform,
                         t_fit=info.t_fit, fit_mode=info.fit_mode,
                         stream_bottleneck=info.stream.get("bottleneck"))
    return result, info


def build_ovL_from_cderi(with_df: Any, occ_coeff: np.ndarray, vir_coeff: np.ndarray, *,
                         device: str = "auto", out_dtype: Any = np.float64, name: str = "ovL",
                         home: str = "auto") -> tuple[TiledTensor, OvLInfo]:
    """Transform the AO tensor cached by a PySCF ``DF`` object (already fitted)."""
    prof = get_profiler()
    t_begin = time.perf_counter()
    occ_coeff = np.ascontiguousarray(occ_coeff, dtype=np.float64)
    vir_coeff = np.ascontiguousarray(vir_coeff, dtype=np.float64)
    nao, nocc = occ_coeff.shape
    nvir = vir_coeff.shape[1]
    naux = int(with_df.get_naoaux())
    npair = nao * (nao + 1) // 2
    info = OvLInfo(nocc=nocc, nvir=nvir, naux=naux, naux_raw=naux, source="cderi",
                   metric_algorithm="precomputed")
    t_read = [0.0]

    def make_source(max_p: int) -> tuple[list, Callable, Callable]:
        cols = [(p0, min(naux, p0 + max_p)) for p0 in range(0, naux, max_p)]
        loop = iter(with_df.loop(blksize=max_p))
        t_read[0] = 0.0

        def shape_of(k: int) -> tuple[int, int]:
            return (cols[k][1] - cols[k][0], npair)

        def fill(k: int, buf: np.ndarray) -> None:
            t_i = time.perf_counter()
            blk = next(loop)                 # blocks arrive strictly in order
            if blk.shape != buf.shape:
                raise RuntimeError(f"unexpected CDERI block shape {blk.shape}, wanted {buf.shape} "
                                   "(only lower-triangular packed AO pairs are supported)")
            np.copyto(buf, blk)
            t_i = time.perf_counter() - t_i
            t_read[0] += t_i
            prof.add_time("ovL:cderi-read", t_i)
        return cols, shape_of, fill

    work, _cuda = _run_transform(make_source, occ_coeff, vir_coeff, naux, device, home, name, info)
    info.t_integrals = t_read[0]
    result = _retype(work, np.dtype(out_dtype), name)
    info.home = result.home
    info.t_total = time.perf_counter() - t_begin
    prof.record_decision("ovL", info.transform_device, source="cderi", home=result.home, naux=naux,
                         n_blocks=info.n_blocks, t_transform=info.t_transform,
                         stream_bottleneck=info.stream.get("bottleneck"))
    return result, info


def _retype(work: TiledTensor, out_dtype: np.dtype, name: str) -> TiledTensor:
    """Return ``work`` stored as ``out_dtype`` (tile by tile; ``work`` is released)."""
    if out_dtype == work.dtype:
        return work
    mgr = get_memory_manager()
    home = work.home
    nbytes = int(np.prod(work.shape, dtype=np.int64)) * out_dtype.itemsize
    if home == "vram" and not mgr.can_reserve("vram", nbytes):
        home = mgr.choose_tier(nbytes, prefer=("ram", "disk"))
    result = TiledTensor(work.shape, out_dtype, tile_rows=work.tile_rows, home=home, name=name)
    for _t, lo, hi in work.tiles():
        src = work.device(lo, hi, cache=False) if work.home == "vram" else work.host(lo, hi)
        result.write(lo, hi, src.astype(out_dtype))
    work.close()
    return result


def _apply_metric(work: TiledTensor, w: np.ndarray, out_dtype: np.dtype, name: str,
                  cuda: Any) -> TiledTensor:
    """``B[tile] = raw[tile] @ W^T`` in float64, stored as ``out_dtype``.

    When the number of fitting functions is unchanged and the result keeps the
    float64 type the product is written back in place; otherwise a new tensor
    is allocated and the raw one released.
    """
    prof = get_profiler()
    mgr = get_memory_manager()
    nocc, nvir, naux_raw = work.shape
    naux = w.shape[0]
    if naux == naux_raw and out_dtype == np.float64:
        result = work
    else:
        home = work.home
        nbytes = nocc * nvir * naux * out_dtype.itemsize
        if home == "vram" and not mgr.can_reserve("vram", nbytes):
            home = mgr.choose_tier(nbytes, prefer=("ram", "disk"))
        result = TiledTensor((nocc, nvir, naux), out_dtype, tile_rows=work.tile_rows, home=home,
                             name=name)
    wt = np.ascontiguousarray(w.T)
    use_gpu = cuda is not None
    wt_dev = None
    if use_gpu:
        try:
            wt_dev = cuda.guard(lambda: to_device(wt), "ovL fit")
        except HyperQCMemoryError:
            use_gpu = False
    budget = thread_budget(gpu_active=False)
    for _t, lo, hi in work.tiles():
        rows = (hi - lo) * nvir
        if use_gpu:
            try:
                with prof.region("ovL:fit", device="gpu"):
                    src = work.device(lo, hi, cache=False)
                    fitted = cuda.guard(
                        lambda: cuda.cp.matmul(src.reshape(rows, naux_raw), wt_dev), "ovL fit")
                    fitted = fitted.reshape(hi - lo, nvir, naux)
                    if out_dtype != np.float64:
                        fitted = fitted.astype(out_dtype)
                    result.write(lo, hi, fitted)
                    del src, fitted
                continue
            except HyperQCMemoryError:
                use_gpu = False          # finish the remaining tiles on the CPU
                prof.record_fallback("ovL fit", "GPU out of memory", "cpu")
        with prof.region("ovL:fit", device="cpu"), limit_threads(budget.cpu_compute):
            src_h = np.ascontiguousarray(work.host(lo, hi)).reshape(rows, naux_raw)
            fitted_h = (src_h @ wt).reshape(hi - lo, nvir, naux)
            result.write(lo, hi, fitted_h.astype(out_dtype, copy=False))
    if cuda is not None:
        cuda.synchronize()
    if result is not work:
        work.close()
    return result
