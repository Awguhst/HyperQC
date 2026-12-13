"""DF-MP2: every device / precision / storage combination against stock PySCF."""
from __future__ import annotations

import warnings

import numpy as np
import pytest

import hyperqc
from hyperqc.kernels.mp2 import plan_pair_blocks

GPU_DEVICES = ["cuda", "hybrid", "auto"]


@pytest.fixture(autouse=True)
def _always_accelerate(request, monkeypatch):
    """The test molecules are tiny.  ``device="auto"`` would rightly hand them
    to PySCF (see ``small_problem``), which would leave the accelerated code
    untested; the tests of that routing opt out with ``small_route``."""
    if "small_route" not in request.keywords:
        monkeypatch.setattr("hyperqc.adapters.mp.small_problem", lambda *args: None)


@pytest.fixture(scope="module")
def dimer_ref(water_dimer):
    """Conventional RHF + PySCF DF-MP2 (integral-direct, mp2fit basis)."""
    from pyscf import scf
    from pyscf.mp import dfmp2

    mf = scf.RHF(water_dimer).run(conv_tol=1e-12)
    pt = dfmp2.DFMP2(mf)
    pt.kernel(with_t2=False)
    return mf, pt


def _check(pt, ref, tol=1e-9):
    assert abs(pt.e_corr - ref.e_corr) < tol
    assert abs(pt.e_corr_ss - ref.e_corr_ss) < tol
    assert abs(pt.e_corr_os - ref.e_corr_os) < tol
    assert abs(pt.e_tot - ref.e_tot) < tol


# ----------------------------------------------------------------- planning
@pytest.mark.parametrize("nocc,tr,mi,mj,di", [(1, 1, 1, 1, 1), (7, 3, 2, 3, 2), (10, 4, 4, 4, 1),
                                               (13, 13, 5, 2, 3), (33, 8, 8, 8, 2), (20, 6, 1, 1, 1)])
def test_pair_blocks_cover_each_pair_once(nocc, tr, mi, mj, di):
    cover = np.zeros((nocc, nocc), dtype=int)
    for i0, i1, j0, j1 in plan_pair_blocks(nocc, tr, mi, mj, di):
        assert 0 <= i0 < i1 <= nocc and 0 <= j0 < j1 <= i1
        assert i0 // tr == (i1 - 1) // tr and j0 // tr == (j1 - 1) // tr   # one tile each
        cover[i0:i1, j0:j1] += 1
    low = np.tril(np.ones((nocc, nocc), dtype=bool))
    assert (cover[low] == 1).all()                    # every j <= i exactly once
    assert cover.max() == 1


# ------------------------------------------------------------------ energies
def test_cpu_matches_pyscf(dimer_ref):
    from pyscf.mp import dfmp2

    mf, ref = dimer_ref
    pt = hyperqc.accelerate(dfmp2.DFMP2(mf), device="cpu")
    assert type(pt).__module__ == "hyperqc.adapters.mp"
    e, t2 = pt.kernel(with_t2=False)
    assert t2 is None
    _check(pt, ref)
    assert pt.hyperqc_info["pairs"]["device"] == "cpu"
    assert pt.hyperqc_info["integrals"]["transform_device"] == "cpu"


@pytest.mark.parametrize("kernel", ["numpy", "libmp"])
@pytest.mark.parametrize("with_t2", [False, True])
def test_both_cpu_kernels_agree_with_pyscf(dimer_ref, kernel, with_t2):
    from pyscf.mp import dfmp2

    mf, _ = dimer_ref
    ref = dfmp2.DFMP2(mf)
    ref.kernel(with_t2=with_t2)
    hyperqc.configure(tuning={"mp2_cpu_kernel": kernel})
    pt = hyperqc.accelerate(dfmp2.DFMP2(mf), device="cpu")
    pt.kernel(with_t2=with_t2)
    _check(pt, ref)
    assert pt.hyperqc_info["pairs"]["cpu_kernel"]["choice"] == kernel
    if with_t2:
        np.testing.assert_allclose(pt.t2, ref.t2, atol=1e-10)


def test_cpu_kernel_is_chosen_by_measurement(dimer_ref):
    from pyscf.mp import dfmp2

    mf, ref = dimer_ref
    hyperqc.configure(tuning={"ovl_tile_bytes": 100_000})      # several blocks to measure on
    pt = hyperqc.accelerate(dfmp2.DFMP2(mf), device="cpu")
    pt.kernel(with_t2=False)
    _check(pt, ref)
    sel = pt.hyperqc_info["pairs"]["cpu_kernel"]
    assert sel["choice"] in ("numpy", "libmp")
    assert set(sel["measured_gflops"]) == {"numpy", "libmp"}
    assert sel["choice"] == max(sel["measured_gflops"], key=sel["measured_gflops"].get)


@pytest.mark.gpu
@pytest.mark.parametrize("device", GPU_DEVICES)
def test_gpu_policies_match_pyscf(dimer_ref, device):
    from pyscf.mp import dfmp2

    mf, ref = dimer_ref
    pt = hyperqc.accelerate(dfmp2.DFMP2(mf), device=device)
    pt.kernel(with_t2=False)
    _check(pt, ref)
    info = pt.hyperqc_info
    assert info["pairs"]["gpu_gemm_dtype"] in ("float64", None)     # strict == float64
    assert info["pairs"]["verification"] is None
    if device == "cuda":
        assert info["pairs"]["device"] == "cuda"
        assert info["integrals"]["transform_device"] == "gpu"


@pytest.mark.gpu
def test_forced_hybrid_uses_both_devices(dimer_ref):
    from pyscf.mp import dfmp2

    mf, ref = dimer_ref
    pt = hyperqc.accelerate(dfmp2.DFMP2(mf), device="hybrid")
    pt.kernel(with_t2=False)
    _check(pt, ref)
    part = pt.hyperqc_info["pairs"]["partition"]
    assert pt.hyperqc_info["pairs"]["device"] == "hybrid"
    assert part["cpu_jobs"] + part["gpu_jobs"] == pt.hyperqc_info["pairs"]["n_blocks"]


def test_amplitudes_and_density_matrix(dimer_ref):
    from pyscf.mp import dfmp2

    mf, _ = dimer_ref
    ref = dfmp2.DFMP2(mf)
    ref.kernel()                                        # with_t2=True
    pt = hyperqc.accelerate(dfmp2.DFMP2(mf), device="cpu")
    pt.kernel()
    assert pt.t2.shape == ref.t2.shape
    np.testing.assert_allclose(pt.t2, ref.t2, atol=1e-10)
    np.testing.assert_allclose(pt.make_rdm1(), ref.make_rdm1(), atol=1e-9)


@pytest.mark.gpu
def test_amplitudes_on_gpu(dimer_ref):
    from pyscf.mp import dfmp2

    mf, _ = dimer_ref
    ref = dfmp2.DFMP2(mf)
    ref.kernel()
    pt = hyperqc.accelerate(dfmp2.DFMP2(mf), device="cuda", precision="balanced")
    pt.kernel()
    np.testing.assert_allclose(pt.t2, ref.t2, atol=1e-10)
    assert pt.hyperqc_info["pairs"]["gpu_gemm_dtype"] == "float64"   # t2 forces float64
    assert pt.hyperqc_info["pairs"]["notes"]


@pytest.mark.parametrize("device", ["cpu", pytest.param("auto", marks=pytest.mark.gpu)])
def test_frozen_core(dimer_ref, device):
    from pyscf.mp import dfmp2

    mf, _ = dimer_ref
    ref = dfmp2.DFMP2(mf, frozen=2)
    ref.kernel(with_t2=False)
    pt = hyperqc.accelerate(dfmp2.DFMP2(mf, frozen=2), device=device)
    pt.kernel(with_t2=False)
    _check(pt, ref)
    ref2 = dfmp2.DFMP2(mf, frozen=[0, 1, 40])
    ref2.kernel(with_t2=False)
    pt2 = hyperqc.accelerate(dfmp2.DFMP2(mf, frozen=[0, 1, 40]), device=device)
    pt2.kernel(with_t2=False)
    _check(pt2, ref2)


@pytest.mark.parametrize("device", ["cpu", pytest.param("auto", marks=pytest.mark.gpu)])
def test_density_fitted_reference_reuses_scf_tensor(water_dimer, device):
    """With a DF-SCF reference PySCF transforms the SCF's own fitted tensor;
    the accelerated class must follow the same convention."""
    from pyscf import scf
    from pyscf.mp import dfmp2

    mf = scf.RHF(water_dimer).density_fit().run(conv_tol=1e-12)
    ref = dfmp2.DFMP2(mf)
    ref.kernel(with_t2=False)
    pt = hyperqc.accelerate(dfmp2.DFMP2(mf), device=device)
    pt.kernel(with_t2=False)
    _check(pt, ref)
    assert pt.hyperqc_info["integrals"]["source"] == "cderi"


@pytest.mark.parametrize("device", ["cpu", pytest.param("auto", marks=pytest.mark.gpu)])
def test_explicit_ri_basis(water_dimer, device):
    from pyscf import df, scf
    from pyscf.mp import dfmp2

    mf = scf.RHF(water_dimer).density_fit().run(conv_tol=1e-12)
    ref = dfmp2.DFMP2(mf)
    ref.with_df = df.DF(water_dimer, auxbasis="def2-svp-ri")
    ref.kernel(with_t2=False)
    pt = dfmp2.DFMP2(mf)
    pt.with_df = df.DF(water_dimer, auxbasis="def2-svp-ri")
    pt = hyperqc.accelerate(pt, device=device)
    pt.kernel(with_t2=False)
    _check(pt, ref)
    assert pt.hyperqc_info["integrals"]["source"] == "direct"


# ----------------------------------------------------------------- precision
@pytest.mark.gpu
@pytest.mark.parametrize("mode", ["balanced", "experimental_fast"])
def test_reduced_precision_is_verified_and_accurate(dimer_ref, mode):
    from pyscf.mp import dfmp2

    mf, ref = dimer_ref
    hyperqc.configure(tuning={"mp2_fp32_min_seconds": 0.0})     # tiny test system
    pt = hyperqc.accelerate(dfmp2.DFMP2(mf), device="cuda", precision=mode)
    pt.kernel(with_t2=False)
    info = pt.hyperqc_info["pairs"]
    assert info["gpu_gemm_dtype"] == "float32" and not info["reverted"]
    ver = info["verification"]
    assert ver is not None and ver["samples"] > 0 and ver["passed"]
    err = abs(pt.e_corr - ref.e_corr)
    assert err < 1e-6                                   # the mode's promise
    assert err <= ver["error_bound_total"] + 1e-12      # the bound is a bound
    assert err > 0.0                                    # and float32 really ran


@pytest.mark.gpu
def test_balanced_reverts_when_tolerance_is_unreachable(dimer_ref):
    from pyscf.mp import dfmp2

    mf, ref = dimer_ref
    hyperqc.configure(tuning={"energy_tol": 1e-14,       # float32 cannot deliver this
                              "mp2_fp32_min_seconds": 0.0})
    pt = hyperqc.accelerate(dfmp2.DFMP2(mf), device="cuda", precision="balanced")
    with pytest.warns(hyperqc.HyperQCPrecisionWarning):
        pt.kernel(with_t2=False)
    info = pt.hyperqc_info["pairs"]
    assert info["reverted"] and info["gpu_gemm_dtype"] == "float64"
    _check(pt, ref)                                     # float64 accuracy restored


@pytest.mark.gpu
def test_reduced_precision_is_skipped_for_small_problems(dimer_ref):
    """float32 + verification cannot beat float64 on a tiny problem."""
    from pyscf.mp import dfmp2

    mf, ref = dimer_ref
    pt = hyperqc.accelerate(dfmp2.DFMP2(mf), device="cuda", precision="balanced")
    pt.kernel(with_t2=False)
    info = pt.hyperqc_info["pairs"]
    assert info["gpu_gemm_dtype"] == "float64" and info["verification"] is None
    assert any("float64 used" in n for n in info["notes"])
    _check(pt, ref)


def test_balanced_on_cpu_is_float64(dimer_ref):
    from pyscf.mp import dfmp2

    mf, ref = dimer_ref
    pt = hyperqc.accelerate(dfmp2.DFMP2(mf), device="cpu", precision="balanced")
    pt.kernel(with_t2=False)
    _check(pt, ref)


# ------------------------------------------------------- memory tiers / tiling
def _b_bytes(mf):
    """Size in bytes of the float64 (nocc, nvir, naux) tensor of the dimer."""
    from pyscf import df

    mol = mf.mol
    naux = df.addons.make_auxmol(mol, df.make_auxbasis(mol, mp2fit=True)).nao_nr()
    nocc = mol.nelectron // 2
    return nocc * (mol.nao_nr() - nocc) * naux * 8


@pytest.mark.gpu
@pytest.mark.parametrize("device", ["cuda", "hybrid"])
@pytest.mark.parametrize("precision", ["strict", "balanced"])
def test_tiled_execution_with_small_budgets(dimer_ref, precision, device):
    """A VRAM budget of the size of B itself forces B into RAM, an evicting
    LRU tile cache on the device and many small pair blocks; the energy must
    not change."""
    from pyscf.mp import dfmp2

    mf, ref = dimer_ref
    working = _b_bytes(mf) * (1.0 if precision == "strict" else 0.5)
    hyperqc.configure(vram_limit_gb=working / 2**30,
                      tuning={"ovl_tile_bytes": 100_000, "mp2_gpu_block_bytes": 300_000,
                              "mp2_cpu_block_bytes": 300_000, "mp2_fp32_min_seconds": 0.0})
    pt = hyperqc.accelerate(dfmp2.DFMP2(mf), device=device, precision=precision)
    pt.kernel(with_t2=False)
    info = pt.hyperqc_info
    assert info["integrals"]["home"] == "ram"
    assert info["pairs"]["block_shape"]["tile_rows"] < info["pairs"]["nocc"]
    assert info["pairs"]["n_blocks"] >= 15
    if device == "cuda":
        assert info["pairs"]["device"] == "cuda"
        assert info["pairs"]["tile_cache"]["evictions"] > 0      # B really did not fit
    _check(pt, ref, tol=1e-9 if precision == "strict" else 1e-6)


def test_out_of_core_tensor_on_disk(dimer_ref, tmp_path):
    """A RAM budget of half of B sends the tensor to a memory-mapped file."""
    from pyscf.mp import dfmp2

    mf, ref = dimer_ref
    hyperqc.configure(device="cpu", ram_limit_gb=0.5 * _b_bytes(mf) / 2**30,
                      scratch_dir=str(tmp_path),
                      tuning={"ovl_tile_bytes": 50_000, "mp2_cpu_block_bytes": 400_000})
    pt = hyperqc.accelerate(dfmp2.DFMP2(mf))
    pt.kernel(with_t2=False)
    assert pt.hyperqc_info["integrals"]["home"] == "disk"
    _check(pt, ref)
    del pt
    assert not list(tmp_path.iterdir())                 # scratch files removed


# ------------------------------------------------------------- compatibility
def test_fallback_paths_stay_correct(dimer_ref, tmp_path):
    """Options HyperQC does not accelerate must run PySCF's code, loudly."""
    from pyscf.mp import dfmp2

    mf, ref = dimer_ref
    pt = hyperqc.accelerate(dfmp2.DFMP2(mf), device="cpu")
    pt.force_outcore = True
    with pytest.warns(hyperqc.HyperQCFallbackWarning):
        pt.kernel(with_t2=False)
    _check(pt, ref)


def test_conventional_mp2_is_not_silently_replaced(dimer_ref):
    from pyscf import mp

    mf, _ = dimer_ref
    obj = mp.MP2(mf)
    with pytest.warns(hyperqc.HyperQCFallbackWarning):
        out = hyperqc.accelerate(obj)
    assert out is obj


def test_pyscf_without_dfrmp2_keeps_its_dfmp2_and_the_other_adapters(dimer_ref, monkeypatch):
    """PySCF before 2.10 named its DF-MP2 class DFMP2 and had no DFRMP2, which the adapter
    subclasses: DF-MP2 then runs on PySCF with a warning, and CCSD is still accelerated."""
    from pyscf import cc
    from pyscf.mp import dfmp2

    from hyperqc.api import is_accelerated

    mf, _ = dimer_ref
    obj = dfmp2.DFMP2(mf)
    monkeypatch.delattr(dfmp2, "DFRMP2")        # for this test only
    with pytest.warns(hyperqc.HyperQCFallbackWarning, match="needs PySCF 2.10 or later"):
        out = hyperqc.accelerate(obj)
    assert out is obj
    assert is_accelerated(hyperqc.accelerate(cc.CCSD(mf)))


def test_to_pyscf_round_trip(dimer_ref):
    from pyscf.mp import dfmp2

    mf, ref = dimer_ref
    pt = hyperqc.accelerate(dfmp2.DFMP2(mf), device="cpu")
    plain = pt.to_pyscf()
    assert type(plain) is dfmp2.DFRMP2
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        plain.kernel(with_t2=False)
    _check(plain, ref)


# ------------------------------------------------------------ small problems
@pytest.mark.small_route
def test_auto_hands_small_problems_to_pyscf(dimer_ref):
    from pyscf.mp import dfmp2

    mf, ref = dimer_ref
    hyperqc.reset_profile()
    pt = hyperqc.accelerate(dfmp2.DFMP2(mf), device="auto")
    with warnings.catch_warnings():
        warnings.simplefilter("error")            # a scheduling decision: no warning
        pt.kernel(with_t2=False)
    _check(pt, ref)
    info = pt.hyperqc_info
    assert info["route"] == "pyscf"
    assert info["ideal_pair_seconds"] < info["threshold_seconds"]
    report = hyperqc.performance_report(fmt="dict")
    assert any(d["op"] == "df-mp2" and d["choice"] == "pyscf" for d in report["decisions"])


@pytest.mark.small_route
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_explicit_device_is_honoured_for_small_problems(dimer_ref, device):
    from pyscf.mp import dfmp2

    mf, ref = dimer_ref
    pt = hyperqc.accelerate(dfmp2.DFMP2(mf), device=device)
    pt.kernel(with_t2=False)
    _check(pt, ref)
    assert pt.hyperqc_info["route"] == "hyperqc"
    assert pt.hyperqc_info["pairs"]["device"] == device


@pytest.mark.small_route
def test_small_problem_threshold_is_configurable(dimer_ref):
    from pyscf.mp import dfmp2

    from hyperqc.kernels.mp2 import small_problem

    assert small_problem(5, 20, 100) is not None
    assert small_problem(60, 600, 2000) is None                   # seconds of GEMM
    mf, ref = dimer_ref
    hyperqc.configure(tuning={"mp2_upstream_below_s": 0.0})        # switched off
    assert small_problem(5, 20, 100) is None
    pt = hyperqc.accelerate(dfmp2.DFMP2(mf), device="auto")
    pt.kernel(with_t2=False)
    _check(pt, ref)
    assert pt.hyperqc_info["route"] == "hyperqc"
