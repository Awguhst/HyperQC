"""SCF adapter: delegation to GPU4PySCF and the PySCF fallback."""
from __future__ import annotations

import warnings

import numpy as np
import pytest

import hyperqc
from hyperqc.adapters import scf as scf_adapter


@pytest.fixture(scope="module")
def dimer_rhf(water_dimer):
    from pyscf import scf

    return scf.RHF(water_dimer).density_fit().run(conv_tol=1e-10)


def test_cpu_policy_runs_stock_pyscf(water_dimer, dimer_rhf):
    from pyscf import scf

    base = scf.RHF(water_dimer).density_fit()
    mf = hyperqc.accelerate(base, device="cpu")
    assert isinstance(mf, type(base)) and type(mf).__name__.startswith("HyperQC")
    mf.conv_tol = 1e-10
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        e = mf.kernel()
    assert mf.converged and abs(e - dimer_rhf.e_tot) < 1e-9
    assert mf.hyperqc_info["engine"] == "pyscf"
    assert type(mf.to_pyscf()) is type(base)


def test_auto_keeps_small_systems_on_the_cpu(water_dimer, dimer_rhf):
    from pyscf import scf

    hyperqc.reset_profile()
    mf = hyperqc.accelerate(scf.RHF(water_dimer).density_fit(), device="auto")
    mf.conv_tol = 1e-10
    with warnings.catch_warnings():
        warnings.simplefilter("error")           # a scheduling decision, not a fallback
        mf.kernel()
    assert abs(mf.e_tot - dimer_rhf.e_tot) < 1e-9
    assert mf.hyperqc_info["engine"] == "pyscf"
    decisions = hyperqc.performance_report(fmt="dict")["decisions"]
    assert any(d["op"] == "scf" and d["choice"] == "pyscf" for d in decisions)


def test_small_scf_in_auto_mode_does_not_import_gpu4pyscf():
    """``device="auto"`` keeps a small SCF on PySCF because of its size alone: GPU4PySCF,
    CuPy and the CUDA libraries are not imported for it (checked in a fresh interpreter,
    this one has them loaded)."""
    import os
    import subprocess
    import sys

    code = (
        "import sys\n"
        "from pyscf import gto, scf\n"
        "import hyperqc\n"
        "mol = gto.M(atom='O 0 0 0.117; H 0 0.757 -0.470; H 0 -0.757 -0.470', basis='sto-3g',\n"
        "            verbose=0)\n"
        "mf = hyperqc.accelerate(scf.RHF(mol).density_fit())\n"
        "mf.kernel()\n"
        "assert mf.converged and mf.hyperqc_info['engine'] == 'pyscf', mf.hyperqc_info\n"
        "loaded = sorted(m for m in sys.modules if m.split('.')[0] in ('cupy', 'gpu4pyscf'))\n"
        "assert not loaded, loaded[:5]\n")
    out = subprocess.run([sys.executable, "-c", code], env=dict(os.environ),
                         capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]


def test_accelerate_is_idempotent(water_dimer):
    from pyscf import scf

    mf = hyperqc.accelerate(scf.RHF(water_dimer), device="cpu")
    again = hyperqc.accelerate(mf, device="auto")
    assert again is mf and mf.hyperqc_device == "auto"


def test_missing_gpu4pyscf_falls_back_loudly(water_dimer, dimer_rhf, monkeypatch):
    from pyscf import scf

    monkeypatch.setattr(scf_adapter, "gpu4pyscf_available", lambda: False)
    mf = hyperqc.accelerate(scf.RHF(water_dimer).density_fit(), device="cuda")
    mf.conv_tol = 1e-10
    with pytest.warns(hyperqc.HyperQCFallbackWarning):
        mf.kernel()
    assert abs(mf.e_tot - dimer_rhf.e_tot) < 1e-9
    assert mf.hyperqc_info["engine"] == "pyscf"


def test_delegation_can_be_switched_off(water_dimer):
    from pyscf import scf

    hyperqc.configure(allow_gpu4pyscf=False, tuning={"scf_delegate_min_nao": 0})
    mf = hyperqc.accelerate(scf.RHF(water_dimer).density_fit(), device="auto")
    mf.kernel()
    assert mf.hyperqc_info["engine"] == "pyscf"


@pytest.mark.gpu4pyscf
def test_rhf_on_gpu4pyscf_matches_pyscf_and_returns_numpy(water_dimer, dimer_rhf):
    from pyscf import scf

    mf = hyperqc.accelerate(scf.RHF(water_dimer).density_fit(), device="cuda")
    mf.conv_tol = 1e-10
    e = mf.kernel()
    assert mf.hyperqc_info["engine"] == "gpu4pyscf"
    assert mf.converged and abs(e - dimer_rhf.e_tot) < 1e-7
    for name in ("mo_coeff", "mo_energy", "mo_occ"):
        assert isinstance(getattr(mf, name), np.ndarray), name
    assert isinstance(mf.e_tot, float)
    np.testing.assert_allclose(mf.mo_energy, dimer_rhf.mo_energy, atol=1e-6)
    # the density of the delegated run is the PySCF density
    np.testing.assert_allclose(mf.make_rdm1(), dimer_rhf.make_rdm1(), atol=1e-5)


@pytest.mark.gpu4pyscf
def test_auto_delegates_above_the_crossover(water_dimer, dimer_rhf):
    from pyscf import scf

    hyperqc.configure(tuning={"scf_delegate_min_nao": 10})
    mf = hyperqc.accelerate(scf.RHF(water_dimer).density_fit(), device="auto")
    mf.conv_tol = 1e-10
    mf.kernel()
    assert mf.hyperqc_info["engine"] == "gpu4pyscf"
    assert abs(mf.e_tot - dimer_rhf.e_tot) < 1e-7


@pytest.mark.gpu4pyscf
def test_post_hf_starts_from_a_delegated_reference(water_dimer, dimer_rhf):
    from pyscf.mp import dfmp2

    from pyscf import scf

    ref = dfmp2.DFMP2(dimer_rhf)
    ref.kernel(with_t2=False)
    mf = hyperqc.accelerate(scf.RHF(water_dimer).density_fit(), device="cuda")
    mf.conv_tol = 1e-10
    mf.kernel()
    pt = hyperqc.accelerate(dfmp2.DFMP2(mf), device="cuda")
    pt.kernel(with_t2=False)
    assert abs(pt.e_tot - ref.e_tot) < 1e-6
    assert abs(pt.e_corr - ref.e_corr) < 1e-6


@pytest.mark.gpu4pyscf
def test_rks_on_gpu4pyscf_matches_pyscf(water_dimer):
    from pyscf import dft

    def make():
        mf = dft.RKS(water_dimer, xc="b3lyp").density_fit()
        mf.grids.level = 3
        mf.conv_tol = 1e-9
        return mf

    ref = make().run()
    mf = hyperqc.accelerate(make(), device="cuda")
    mf.kernel()
    assert mf.hyperqc_info["engine"] == "gpu4pyscf"
    assert mf.converged and abs(mf.e_tot - ref.e_tot) < 2e-6


@pytest.mark.gpu4pyscf
def test_uhf_on_gpu4pyscf_matches_pyscf():
    from pyscf import gto, scf

    mol = gto.M(atom="O 0 0 0; H 0 0 0.9697", basis="def2-svp", spin=1, verbose=0)
    ref = scf.UHF(mol).density_fit().run(conv_tol=1e-10)
    mf = hyperqc.accelerate(scf.UHF(mol).density_fit(), device="cuda")
    mf.conv_tol = 1e-10
    mf.kernel()
    assert mf.hyperqc_info["engine"] == "gpu4pyscf"
    assert abs(mf.e_tot - ref.e_tot) < 1e-7
    assert isinstance(mf.mo_coeff, np.ndarray) and mf.mo_coeff.shape[0] == 2


def test_cpu_path_runs_under_the_thread_policy(water_dimer, dimer_rhf, monkeypatch):
    from pyscf import scf

    from hyperqc.hardware import topology

    seen = []
    real = scf_adapter.limit_blas_threads

    def spy(n=None):
        seen.append(n)
        return real(n)

    monkeypatch.setattr(scf_adapter, "limit_blas_threads", spy)
    mf = hyperqc.accelerate(scf.RHF(water_dimer).density_fit(), device="cpu")
    mf.conv_tol = 1e-10
    mf.kernel()
    assert seen == [1] and mf.hyperqc_info["blas_threads"] == 1
    assert abs(mf.e_tot - dimer_rhf.e_tot) < 1e-9
    # the limit is gone afterwards
    assert all(lib["num_threads"] >= 1 for lib in topology.blas_thread_state())
    assert scf_adapter.cpu_blas_threads(50) == 1
    assert scf_adapter.cpu_blas_threads(5000) >= 1
    hyperqc.configure(tuning={"scf_blas_threads": 3})
    assert scf_adapter.cpu_blas_threads(50) == 3


def test_dft_has_its_own_crossover(water_dimer, monkeypatch):
    from pyscf import dft, scf

    monkeypatch.setattr(scf_adapter, "gpu4pyscf_available", lambda: True)
    nao = water_dimer.nao_nr()
    assert scf_adapter.DELEGATE_MIN_NAO_DFT < scf_adapter.DELEGATE_MIN_NAO
    hf = hyperqc.accelerate(scf.RHF(water_dimer), device="auto")
    ks = hyperqc.accelerate(dft.RKS(water_dimer, xc="pbe"), device="auto")
    hyperqc.configure(tuning={})
    assert hf._hyperqc_decide()[0] == ("gpu4pyscf" if nao >= scf_adapter.DELEGATE_MIN_NAO
                                       else "pyscf")
    assert ks._hyperqc_decide()[0] == ("gpu4pyscf" if nao >= scf_adapter.DELEGATE_MIN_NAO_DFT
                                       else "pyscf")
    hyperqc.configure(tuning={"scf_delegate_min_nao": nao})        # one override for both
    assert hf._hyperqc_decide()[0] == "gpu4pyscf" and ks._hyperqc_decide()[0] == "gpu4pyscf"
    hyperqc.configure(tuning={"scf_delegate_min_nao": nao + 1})
    assert hf._hyperqc_decide()[0] == "pyscf" and ks._hyperqc_decide()[0] == "pyscf"
