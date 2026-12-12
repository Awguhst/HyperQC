"""CCSD: the GPU particle-particle ladder against PySCF's CPU implementation."""
from __future__ import annotations

import gc
import sys
import threading
import time
import warnings
import weakref

import numpy as np
import pytest
from pyscf import cc, gto, scf
from pyscf.cc import ccsd as pyscf_ccsd
from pyscf.cc import dfccsd as pyscf_dfccsd

import hyperqc
from hyperqc.adapters import cc as hq_cc
from hyperqc.errors import HyperQCFallbackWarning, HyperQCMemoryError, HyperQCPerformanceWarning
from hyperqc.kernels.ccsd import (UNPACK_FLOP_EQUIVALENT, LadderEngine, ladder_cpu_flops,
                                  ladder_flops, pair_tables, small_ladder)
from hyperqc.memory.allocator import get_memory_manager

NVIR, NOCC, NAUX = 11, 4, 30
ACCELERATE = {"ccsd_upstream_below_s": 0.0}


class _FakeCC:
    max_memory = 2000
    stdout = sys.stdout
    verbose = 0
    async_io = False


@pytest.fixture(scope="module")
def ints():
    rng = np.random.default_rng(7)
    npair = NVIR * (NVIR + 1) // 2
    vvl = rng.standard_normal((npair, NAUX)) / np.sqrt(NAUX)
    return vvl, vvl @ vvl.T


def _reference(v):
    return lambda tau: pyscf_ccsd._contract_s4vvvv_t2(_FakeCC(), None, v, tau.copy(), None, 0)


def _tau(seed, full=False):
    rng = np.random.default_rng(seed)
    if full:
        return rng.standard_normal((NOCC, NOCC, NVIR, NVIR))
    return rng.standard_normal((NOCC * (NOCC + 1) // 2, NVIR, NVIR))


@pytest.fixture(scope="module")
def water():
    mol = gto.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="cc-pvdz", verbose=0)
    out = {}
    for name, mf in (("conv", scf.RHF(mol)), ("df", scf.RHF(mol).density_fit())):
        mf.conv_tol = 1e-11
        mf.kernel()
        ref = cc.CCSD(mf, frozen=1)
        ref.conv_tol, ref.conv_tol_normt = 1e-10, 1e-8
        ref.kernel()
        out[name] = (mf, ref)
    return out


def _run(mf, precision="strict", device="auto", **tuning):
    my = hyperqc.accelerate(cc.CCSD(mf, frozen=1), device=device, precision=precision)
    my.conv_tol, my.conv_tol_normt = 1e-10, 1e-8
    with hyperqc.config_context(tuning={**ACCELERATE, **tuning}):
        my.kernel()
    return my


# ------------------------------------------------------------------ index tables
def test_pair_tables_follow_pyscf_packing():
    hi, lo, pfull = pair_tables(5)
    assert np.array_equal(hi.astype(np.int64) * (hi + 1) // 2 + lo, np.arange(15))
    assert np.all(hi >= lo)
    assert np.array_equal(pfull, pfull.T)
    assert pfull[3, 1] == 3 * 4 // 2 + 1


def test_ladder_flops_and_routing_threshold():
    assert ladder_flops(4, 10) == 4 * 5 * 10 ** 4
    # PySCF's cost: contraction, unpacking and (density fitting) assembly of (ab|cd)
    assert ladder_cpu_flops(4, 10) == (4 * 5 + UNPACK_FLOP_EQUIVALENT) * 10 ** 4
    assert ladder_cpu_flops(4, 10, 30) == (4 * 5 + UNPACK_FLOP_EQUIVALENT + 15) * 10 ** 4
    assert small_ladder(4, 19) is not None                   # water / cc-pVDZ
    assert small_ladder(4, 19, 84) is not None               # the same, density-fitted
    assert small_ladder(24, 146) is None                     # naphthalene / cc-pVDZ
    assert small_ladder(24, 146, 672) is None
    with hyperqc.config_context(tuning=ACCELERATE):          # switches the rule off for both
        assert small_ladder(4, 19) is None
        assert small_ladder(4, 19, 84) is None
    # the two kinds of integrals have their own threshold
    with hyperqc.config_context(tuning={"ccsd_upstream_below_s": 1e9,
                                        "ccsd_df_upstream_below_s": 1e-12}):
        assert small_ladder(24, 146) is not None
        assert small_ladder(4, 19, 84) is None
    with hyperqc.config_context(tuning={"ccsd_upstream_below_s": 1e-12,
                                        "ccsd_df_upstream_below_s": 1e9}):
        assert small_ladder(4, 19) is None
        info = small_ladder(24, 146, 672)
        assert info is not None and info["threshold_seconds"] == 1e9
        assert info["ladder_flops"] == ladder_cpu_flops(24, 146, 672)


# ------------------------------------------------------------------ kernel
@pytest.mark.gpu
@pytest.mark.parametrize("source", ["vvvv", "df"])
@pytest.mark.parametrize("plan", ["symmetric", "blocks"])
@pytest.mark.parametrize("full", [False, True])
def test_float64_ladder_matches_pyscf(ints, source, plan, full):
    vvl, v = ints
    kw = {"vvvv": v} if source == "vvvv" else {"vvL": vvl}
    tau = _tau(1, full)
    want = _reference(v)(tau)
    with hyperqc.config_context(tuning={"ccsd_plan": plan, "ccsd_block_bytes": 30000}):
        eng = LadderEngine(NOCC, NVIR, reference=_reference(v), precision="strict", **kw)
        try:
            got = eng.contract(tau)
            info = eng.info()
        finally:
            eng.close()
    assert got.shape == tau.shape and got.dtype == np.float64
    assert abs(got - want).max() < 1e-11 * abs(want).max()
    assert info["plans"]["float64"]["plan"].endswith(plan if plan == "symmetric" else "blocks")
    assert info["fp64_device"] == 1 and info["fp32"] == 0 and info["fp64_cpu"] == 0


@pytest.mark.gpu
def test_many_small_blocks_and_out_buffer(ints):
    vvl, v = ints
    tau = _tau(2)
    want = _reference(v)(tau)
    out = np.empty(tau.size)
    with hyperqc.config_context(tuning={"ccsd_plan": "blocks", "ccsd_block_bytes": 1}):
        eng = LadderEngine(NOCC, NVIR, vvvv=v, reference=_reference(v))
        try:
            got = eng.contract(tau, out)
            assert eng.plans["float64"].last_block_rows == 1
        finally:
            eng.close()
    assert np.shares_memory(got, out)
    assert abs(got - want).max() < 1e-11 * abs(want).max()


@pytest.mark.gpu
def test_hdf5_integrals(ints, tmp_path):
    import h5py

    _vvl, v = ints
    tau = _tau(3)
    with h5py.File(tmp_path / "vvvv.h5", "w") as fh:
        dset = fh.create_dataset("vvvv", data=v)
        eng = LadderEngine(NOCC, NVIR, vvvv=dset, reference=_reference(v), precision="balanced")
        try:
            got = eng.contract(tau)
        finally:
            eng.close()
    want = _reference(v)(tau)
    assert abs(got - want).max() < 1e-5 * abs(want).max()


@pytest.mark.gpu
@pytest.mark.parametrize("storage", ["hdf5", "numpy"])
def test_verification_sample_is_read_in_one_pass(ints, tmp_path, monkeypatch, storage):
    """The float64 sample (a_k c|b_k d) must equal the packed integrals it is
    drawn from, also when the pass over an HDF5 dataset takes many chunks."""
    import h5py

    from hyperqc.kernels import ccsd as kernels

    _vvl, v = ints
    monkeypatch.setattr(kernels, "_MIB", 16)        # a few rows per chunk
    with h5py.File(tmp_path / "vvvv.h5", "w") as fh:
        src = fh.create_dataset("vvvv", data=v) if storage == "hdf5" else v
        eng = LadderEngine(NOCC, NVIR, vvvv=src, reference=_reference(v), precision="balanced")
        try:
            got = eng._msamp.reshape(-1, NVIR, NVIR)
            pfull = pair_tables(NVIR)[2]
            assert len(eng._a_s) == got.shape[0] > 0
            for k, (a, b) in enumerate(zip(eng._a_s, eng._b_s)):
                np.testing.assert_array_equal(got[k], v[np.ix_(pfull[a], pfull[b])])
        finally:
            eng.close()


@pytest.mark.gpu
def test_engine_rejects_inconsistent_input(ints):
    vvl, v = ints
    with pytest.raises(ValueError):
        LadderEngine(NOCC, NVIR, reference=_reference(v))
    with pytest.raises(ValueError):
        LadderEngine(NOCC, NVIR, vvvv=v, vvL=vvl, reference=_reference(v))
    with pytest.raises(ValueError):
        LadderEngine(NOCC, NVIR + 1, vvvv=v, reference=_reference(v))
    with hyperqc.config_context(tuning={"ccsd_plan": "nonsense"}):
        with pytest.raises(ValueError):
            LadderEngine(NOCC, NVIR, vvvv=v, reference=_reference(v))


@pytest.mark.gpu
def test_engine_without_vram_raises_memory_error(ints):
    _vvl, v = ints
    with hyperqc.config_context(vram_limit_gb=1e-6):
        with pytest.raises(HyperQCMemoryError):
            LadderEngine(NOCC, NVIR, vvvv=v, reference=_reference(v))


# ------------------------------------------------------------------ precision
@pytest.mark.gpu
@pytest.mark.parametrize("source", ["vvvv", "df"])
def test_increment_scheme_tracks_a_converging_sequence(ints, source):
    """float32 increments from a float64 reference: the error must stay small
    compared with the change between consecutive calls, at the price of only a
    few float64 evaluations."""
    vvl, v = ints
    kw = {"vvvv": v} if source == "vvvv" else {"vvL": vvl}
    ref = _reference(v)
    limit, step = _tau(10), _tau(11)
    eng = LadderEngine(NOCC, NVIR, reference=ref, precision="balanced", **kw)
    try:
        prev = None
        n = 14
        for k in range(n):
            tau = limit + 0.2 ** k * step
            want = ref(tau)
            got = eng.contract(tau)
            err = abs(got - want).max()
            if prev is not None:
                change = abs(want - prev).max()
                # theta = 1e-3 on a sample; allow one order for the unsampled maximum
                assert err <= max(1e-2 * change, 1e-12 * abs(want).max()), (k, err, change)
            prev = want
        info = eng.info()
    finally:
        eng.close()
    assert info["scheme"] == "delta" and info["calls"] == n
    assert 1 <= info["references"] <= 6
    assert info["fp32"] == n and info["fp64_device"] == info["references"]
    # the last calls are far more accurate than plain float32 could be
    assert err < 1e-9 * abs(want).max()


@pytest.mark.gpu
def test_engine_gives_up_its_float32_integrals_on_request(ints):
    """For a caller with a better use for the device memory: float64 on the
    device from then on, the float32 integrals and their reservation gone."""
    _vvl, v = ints
    ref = _reference(v)
    mgr = get_memory_manager()
    eng = LadderEngine(NOCC, NVIR, vvvv=v, reference=ref, precision="balanced")
    try:
        spare = eng.reduced_precision_bytes()
        assert eng.info()["scheme"] == "delta" and spare == eng.plans["float32"].nbytes > 0
        eng.contract(_tau(3))                       # one call in the increment scheme
        before = eng.info()
        reserved = mgr.reserved("vram")
        assert eng.release_reduced_precision("the memory is needed elsewhere") == spare
        assert mgr.reserved("vram") == reserved - spare
        assert eng.reduced_precision_bytes() == 0
        assert eng.release_reduced_precision("again") == 0
        tau = _tau(4)
        got = eng.contract(tau)
        info = eng.info()
    finally:
        eng.close()
    want = ref(tau)
    assert abs(got - want).max() < 1e-11 * abs(want).max()
    assert info["precision_mode"] == "balanced" and info["scheme"] == "fp64"
    assert list(info["plans"]) == ["float64"]
    assert info["notes"] == ["the memory is needed elsewhere"]
    assert info["fp32"] == before["fp32"] == 1
    assert info["fp64_device"] == before["fp64_device"] + 1 and info["fp64_cpu"] == 0
    # an engine that does not hold both precisions on the device keeps what it has
    for mode in ("strict", "experimental_fast"):
        eng = LadderEngine(NOCC, NVIR, vvvv=v, reference=ref, precision=mode)
        try:
            plans = list(eng.plans)
            assert eng.reduced_precision_bytes() == 0
            assert eng.release_reduced_precision("not applicable") == 0
            assert list(eng.plans) == plans and eng.info()["notes"] == []
        finally:
            eng.close()


@pytest.mark.gpu
def test_repeated_argument_returns_the_reference(ints):
    _vvl, v = ints
    ref = _reference(v)
    eng = LadderEngine(NOCC, NVIR, vvvv=v, reference=ref, precision="balanced")
    try:
        tau = _tau(20)
        with hyperqc.config_context(tuning={}):
            eng.theta = 0.0                       # force a float64 reference at once
            a = eng.contract(tau)
            n32 = eng.stats["fp32"]
            b = eng.contract(tau.copy())
        assert eng.stats["references"] == 1
        assert eng.stats["fp32"] == n32            # nothing was evaluated the second time
    finally:
        eng.close()
    assert np.array_equal(a, b)
    assert abs(a - ref(tau)).max() < 1e-11 * abs(a).max()


@pytest.mark.gpu
def test_experimental_fast_never_takes_a_reference(ints):
    _vvl, v = ints
    ref = _reference(v)
    eng = LadderEngine(NOCC, NVIR, vvvv=v, reference=ref, precision="experimental_fast")
    try:
        for k in range(5):
            tau = _tau(30) + 1e-4 ** k * _tau(31)
            got = eng.contract(tau)
        info = eng.info()
    finally:
        eng.close()
    assert info["scheme"] == "fp32" and info["references"] == 0 and info["fp64_device"] == 0
    assert "float64" not in info["plans"]
    assert info["last_error"] > 0.0 and info["last_error_over_change"] > 1e-3
    assert abs(got - ref(tau)).max() < 1e-5 * abs(got).max()


@pytest.mark.gpu
def test_float64_reference_on_cpu_when_it_does_not_fit(ints, monkeypatch):
    """Without room for float64 integrals on the device the references are
    PySCF CPU evaluations; the result is the same."""
    _vvl, v = ints
    ref = _reference(v)
    real_build = LadderEngine._build

    def only_float32(self, name, required, symmetric_only=False):
        if name == "float64":
            return None
        return real_build(self, name, required, symmetric_only)

    monkeypatch.setattr(LadderEngine, "_build", only_float32)
    eng = LadderEngine(NOCC, NVIR, vvvv=v, reference=ref, precision="balanced")
    try:
        eng.theta = 0.0
        tau = _tau(40)
        got = eng.contract(tau)
        info = eng.info()
    finally:
        eng.close()
    assert info["fp64_cpu"] == 1 and info["fp64_device"] == 0
    assert any("CPU" in n for n in info["notes"])
    assert abs(got - ref(tau)).max() < 1e-11 * abs(got).max()


# ------------------------------------------------------------------ adapter
def test_update_helpers_reproduce_pyscf_update(water):
    """tau and the a-posteriori ladder contribution are exactly what PySCF's
    update_amps does internally (CPU only: no engine involved)."""
    mf, ref = water["conv"]
    my = cc.CCSD(mf, frozen=1)
    eris = my.ao2mo()
    t1, t2 = ref.t1 * 0.9, ref.t2 * 1.1
    want1, want2 = my.update_amps(t1, t2, eris)
    nocc = t1.shape[0]

    class NoLadder(pyscf_ccsd.CCSD):
        def _add_vvvv(self, t1, t2, eris, out=None, with_ovvv=None, t2sym=None):
            return np.zeros(t2.shape)

    got1, got2 = NoLadder(mf, frozen=1).update_amps(t1, t2, eris)
    tau = hq_cc.tau_tril(t1, t2)
    h = eris._contract_vvvv_t2(my, tau, False, None, 0)
    eia = eris.mo_energy[:nocc, None] - eris.mo_energy[None, nocc:]
    hq_cc.add_ladder_to_update(got2, h, eia)
    assert abs(got1 - want1).max() < 1e-13
    assert abs(got2 - want2).max() < 1e-12


@pytest.mark.gpu
@pytest.mark.parametrize("kind", ["conv", "df"])
@pytest.mark.parametrize("overlap", [True, False])
def test_strict_ccsd_matches_pyscf(water, kind, overlap):
    mf, ref = water[kind]
    my = _run(mf, ccsd_overlap=overlap)
    assert isinstance(my, hq_cc.DFCCSD if kind == "df" else hq_cc.CCSD)
    assert my.converged
    assert abs(my.e_corr - ref.e_corr) < 1e-10
    assert abs(my.t1 - ref.t1).max() < 1e-8 and abs(my.t2 - ref.t2).max() < 1e-8
    info = my.hyperqc_info
    assert info["route"] == "hyperqc" and info["overlap"] is overlap
    lad = info["ladder"]
    assert lad["scheme"] == "fp64" and lad["fp32"] == 0 and lad["fp64_cpu"] == 0
    assert lad["fp64_device"] == lad["calls"] >= 5
    assert abs(my.ccsd_t() - ref.ccsd_t()) < 1e-10


@pytest.mark.gpu
@pytest.mark.parametrize("threads", [None, 1, 0])
def test_blas_threads_of_an_offloaded_step(water, threads):
    """With the ladder on the GPU the NumPy/SciPy BLAS pools are limited to one
    thread for the step (``tuning['ccsd_blas_threads']`` changes the number, 0
    leaves the pools alone), and they are back at their size afterwards."""
    from threadpoolctl import threadpool_info

    def pools():
        return sorted((lib["filepath"], lib["num_threads"]) for lib in threadpool_info()
                      if lib["user_api"] == "blas")

    mf, ref = water["df"]
    seen = []
    my = hyperqc.accelerate(cc.CCSD(mf, frozen=1), device="cuda")
    my.conv_tol, my.conv_tol_normt = 1e-10, 1e-8
    cpu_share = hq_cc.cpu_residuals

    def spy(mycc, t1, t2, eris, wvoov=None):
        seen.append(max(n for _path, n in pools()))
        return cpu_share(mycc, t1, t2, eris, wvoov)

    before = pools()
    tuning = dict(ACCELERATE) if threads is None else {**ACCELERATE, "ccsd_blas_threads": threads}
    expected = 1 if threads is None else (threads or None)
    with hyperqc.config_context(tuning=tuning):
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(hq_cc, "cpu_residuals", spy)
            my.kernel()
    assert pools() == before
    assert abs(my.e_corr - ref.e_corr) < 1e-10
    assert my.hyperqc_info["route"] == "hyperqc"
    assert my.hyperqc_info["blas_threads"] == expected
    if expected:
        assert seen and max(seen) == expected
    else:
        assert seen and max(seen) == max(n for _path, n in before)


@pytest.mark.parametrize("kind", ["conv", "df"])
def test_small_job_on_pyscf_runs_with_one_blas_thread(water, kind):
    """A problem that ``auto`` hands to PySCF as small runs with one BLAS thread
    (measured: up to 2.6 times faster, D-079); ``device="cpu"`` is PySCF as it is."""
    from threadpoolctl import threadpool_info

    def pools():
        return sorted((lib["filepath"], lib["num_threads"]) for lib in threadpool_info()
                      if lib["user_api"] == "blas")

    mf, ref = water[kind]
    base = pyscf_ccsd.CCSD if kind == "conv" else pyscf_dfccsd.RCCSD
    plain_update = base.update_amps
    seen = []

    def spy(self, t1, t2, eris):
        seen.append(max(n for _path, n in pools()))
        return plain_update(self, t1, t2, eris)

    before = pools()
    widest = max(n for _path, n in before)
    for device, tuning, expected in (("auto", {}, 1), ("auto", {"ccsd_blas_threads": 0}, None),
                                     ("cpu", {}, None)):
        seen.clear()
        my = hyperqc.accelerate(cc.CCSD(mf, frozen=1), device=device)
        my.conv_tol, my.conv_tol_normt = 1e-10, 1e-8
        with hyperqc.config_context(tuning=tuning):
            with pytest.MonkeyPatch.context() as mp:
                mp.setattr(base, "update_amps", spy)
                my.kernel()
        assert pools() == before
        assert my.hyperqc_info["route"] == "pyscf"
        assert my.hyperqc_info["blas_threads"] == expected
        assert seen and max(seen) == (expected or widest)
        assert abs(my.e_corr - ref.e_corr) < 1e-10


@pytest.mark.gpu
def test_small_blocks_from_max_memory_are_reported_once(water):
    """PySCF sizes its blocks from max_memory minus the resident set: when that leaves only
    small blocks, the user is told (once per calculation) and the result is unchanged."""
    mf, ref = water["conv"]
    with hyperqc.config_context(tuning=ACCELERATE):
        my = hyperqc.accelerate(cc.CCSD(mf, frozen=1), device="cuda")
        my.conv_tol, my.conv_tol_normt = 1e-10, 1e-8
        eris = my.ao2mo()
        my.max_memory = 50                      # MB: far below the resident set of any process
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            my.kernel(eris=eris)
        told = [w for w in caught if issubclass(w.category, HyperQCPerformanceWarning)]
        assert len(told) == 1 and "max_memory" in str(told[0].message)
        mem = my.hyperqc_info["memory"]
        assert mem["limited"] and mem["min_headroom_mb"] < 0 and mem["max_memory_mb"] == 50
        assert mem["min_block"] == pyscf_ccsd.BLKMIN < mem["nvir"]
        assert my.hyperqc_info["blas_threads"] is None   # squeezed blocks need the BLAS threads
        assert abs(my.e_corr - ref.e_corr) < 1e-10

        my = hyperqc.accelerate(cc.CCSD(mf, frozen=1), device="cuda")
        my.max_memory = 64000
        with warnings.catch_warnings():
            warnings.simplefilter("error", HyperQCPerformanceWarning)
            my.kernel()
        mem = my.hyperqc_info["memory"]
        assert not mem["limited"] and mem["min_headroom_mb"] > 0
        assert mem["min_block"] == mem["nvir"]
        assert my.hyperqc_info["blas_threads"] == 1


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ["strict", "balanced"])
def test_out_of_core_integrals_written_by_pyscf(water, precision):
    """Without AO integrals in memory PySCF writes the MO integrals to HDF5;
    the engine then reads (ac|bd) and its float64 sample from the file."""
    import h5py

    mf, ref = water["conv"]
    mf_disk = mf.copy()
    mf_disk._eri = None
    my = hyperqc.accelerate(cc.CCSD(mf_disk, frozen=1), precision=precision)
    my.conv_tol, my.conv_tol_normt = 1e-10, 1e-8
    with hyperqc.config_context(tuning=ACCELERATE):
        eris = my.ao2mo()
        assert isinstance(eris.vvvv, h5py.Dataset)
        my.kernel(eris=eris)
    assert my.converged
    assert abs(my.e_corr - ref.e_corr) < (1e-10 if precision == "strict" else 1e-9)
    lad = my.hyperqc_info["ladder"]
    assert lad["source"] == "vvvv" and lad["fp64_cpu"] == 0
    assert (lad["fp32"] > 0) is (precision == "balanced")


@pytest.mark.gpu
@pytest.mark.parametrize("kind", ["conv", "df"])
@pytest.mark.parametrize("plan", ["auto", "blocks"])
def test_balanced_ccsd_converges_to_the_float64_answer(water, kind, plan):
    mf, ref = water[kind]
    my = _run(mf, precision="balanced", ccsd_plan=plan)
    assert my.converged
    assert abs(my.e_corr - ref.e_corr) < 1e-9
    assert abs(my.t2 - ref.t2).max() < 1e-7
    lad = my.hyperqc_info["ladder"]
    assert lad["scheme"] == "delta" and lad["fp32"] == lad["calls"]
    assert 1 <= lad["references"] < lad["calls"] // 2
    assert lad["last_error_over_change"] <= 1e-3


@pytest.mark.gpu
def test_experimental_fast_ccsd_reports_its_error(water):
    mf, ref = water["df"]
    my = _run(mf, precision="experimental_fast")
    assert abs(my.e_corr - ref.e_corr) < 1e-6
    lad = my.hyperqc_info["ladder"]
    assert lad["references"] == 0 and lad["max_error"] > 0.0


@pytest.mark.gpu
def test_lambda_equations_use_the_engine(water):
    mf, ref = water["conv"]
    my = _run(mf)
    with hyperqc.config_context(tuning=ACCELERATE):
        l1, l2 = my.solve_lambda()[-2:]
    r1, r2 = ref.solve_lambda()[-2:]
    assert abs(l1 - r1).max() < 1e-7 and abs(l2 - r2).max() < 1e-7


@pytest.mark.gpu
def test_engine_and_its_thread_are_released_after_kernel(water, monkeypatch):
    mf, _ref = water["conv"]
    engines = []
    real_get = hq_cc._LazyLadder.get

    def spy(self):
        eng = real_get(self)
        if eng is not None and not any(r() is eng for r in engines):
            engines.append(weakref.ref(eng))
        return eng

    monkeypatch.setattr(hq_cc._LazyLadder, "get", spy)
    before = threading.active_count()
    _run(mf)
    assert len(engines) == 1
    gc.disable()
    try:
        # no garbage-collector pass: plain reference counting must suffice,
        # otherwise gigabytes of VRAM would wait for the collector
        assert engines[0]() is None
    finally:
        gc.enable()
    # the finaliser does not block: give the worker a moment to see the shutdown
    deadline = time.time() + 5.0
    while threading.active_count() != before and time.time() < deadline:
        time.sleep(0.01)
    assert threading.active_count() == before


@pytest.mark.gpu
def test_ao2mo_alone_builds_no_engine(water):
    mf, _ref = water["conv"]
    my = hyperqc.accelerate(cc.CCSD(mf, frozen=1))
    with hyperqc.config_context(tuning=ACCELERATE):
        eris = my.ao2mo()
    assert eris._hyperqc_ladder.engine is None
    assert my.hyperqc_info["route"] == "hyperqc" and "ladder" not in my.hyperqc_info


# ------------------------------------------------------------------ routing
def test_cpu_device_runs_pyscf_without_warning(water):
    mf, ref = water["conv"]
    with warnings.catch_warnings():
        warnings.simplefilter("error", HyperQCFallbackWarning)
        my = _run(mf, device="cpu")
    assert abs(my.e_corr - ref.e_corr) < 1e-10
    assert my.hyperqc_info["route"] == "pyscf"


def test_small_problem_stays_on_pyscf_in_auto_mode(water):
    mf, ref = water["df"]
    my = hyperqc.accelerate(cc.CCSD(mf, frozen=1))
    my.conv_tol, my.conv_tol_normt = 1e-10, 1e-8
    with warnings.catch_warnings():
        warnings.simplefilter("error", HyperQCFallbackWarning)
        my.kernel()
    assert my.hyperqc_info["route"] == "pyscf"
    assert my.hyperqc_info["ideal_ladder_seconds"] < my.hyperqc_info["threshold_seconds"]
    assert my.hyperqc_info["blas_threads"] == 1
    assert abs(my.e_corr - ref.e_corr) < 1e-10


@pytest.mark.gpu
def test_no_vram_falls_back_with_a_warning(water):
    mf, ref = water["conv"]
    my = hyperqc.accelerate(cc.CCSD(mf, frozen=1), device="cuda")
    my.conv_tol, my.conv_tol_normt = 1e-10, 1e-8
    with hyperqc.config_context(vram_limit_gb=1e-6, tuning=ACCELERATE):
        with pytest.warns(HyperQCFallbackWarning, match="ladder"):
            my.kernel()
    assert my.hyperqc_info["route"] == "pyscf"
    assert my.hyperqc_info["blas_threads"] is None       # PySCF alone: the limit was lifted
    assert abs(my.e_corr - ref.e_corr) < 1e-10


@pytest.mark.gpu
def test_ao_direct_ccsd_falls_back_with_a_warning(water):
    mf, ref = water["conv"]
    my = hyperqc.accelerate(cc.CCSD(mf, frozen=1), device="cuda")
    my.direct = True
    my.conv_tol, my.conv_tol_normt = 1e-10, 1e-8
    with hyperqc.config_context(tuning=ACCELERATE):
        with pytest.warns(HyperQCFallbackWarning, match="AO-direct"):
            my.kernel()
    assert abs(my.e_corr - ref.e_corr) < 1e-9


def test_accelerate_dispatch_and_round_trip(water):
    mf, _ref = water["conv"]
    my = hyperqc.accelerate(cc.CCSD(mf, frozen=1), device="cpu", precision="balanced")
    assert type(my) is hq_cc.CCSD and my.frozen == 1
    assert my.hyperqc_device == "cpu" and my.hyperqc_precision == "balanced"
    again = hyperqc.accelerate(my, device="auto")
    assert again is my and my.hyperqc_device == "auto" and my.hyperqc_precision == "balanced"
    plain = my.to_pyscf()
    assert type(plain) is pyscf_ccsd.CCSD and not hasattr(plain, "hyperqc_device")
    dfmf, _ = water["df"]
    assert type(hyperqc.accelerate(cc.CCSD(dfmf))) is hq_cc.DFCCSD
    assert type(hyperqc.accelerate(cc.CCSD(dfmf)).to_pyscf()) is pyscf_dfccsd.RCCSD


def test_unsupported_cc_flavours_warn(water):
    mf, _ref = water["conv"]
    from pyscf.cc import uccsd

    obj = uccsd.UCCSD(scf.UHF(mf.mol).run())
    with pytest.warns(HyperQCFallbackWarning):
        assert hyperqc.accelerate(obj) is obj
