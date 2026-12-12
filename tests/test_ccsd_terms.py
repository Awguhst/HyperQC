"""CCSD: the split amplitude update (device terms, CPU residuals, ladder)
against PySCF's ``update_amps``."""
from __future__ import annotations

import gc
import warnings

import numpy as np
import pytest
from pyscf import cc, gto, lib, scf
from pyscf.cc import ccsd as pyscf_ccsd

import hyperqc
from hyperqc.adapters import cc as hq_cc
from hyperqc.adapters.cc_cpu import amplitudes_from_residuals, cpu_residuals, voov_block_size
from hyperqc.errors import HyperQCFallbackWarning, HyperQCMemoryError
from hyperqc.kernels.ccsd_terms import DeviceTerms, _sizes, batch_size
from hyperqc.memory.allocator import get_memory_manager

ACCELERATE = {"ccsd_upstream_below_s": 0.0}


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


def _amplitudes(nocc, nvir, seed):
    """Random amplitudes with the symmetry ``t2[i,j,a,b] = t2[j,i,b,a]``, far
    from any solution: every term of the update contributes."""
    rng = np.random.default_rng(seed)
    t1 = rng.standard_normal((nocc, nvir)) * 0.05
    t2 = rng.standard_normal((nocc, nocc, nvir, nvir)) * 0.05
    return t1, t2 + t2.transpose(1, 0, 3, 2)


def _numpy_terms(t1, t2, eris):
    """The terms of :mod:`hyperqc.kernels.ccsd_terms` written out with einsum:
    ``(C, r1, wVOov0 + wVooV0 / 2)``."""
    nocc, nvir = t1.shape
    ovvv = lib.unpack_tril(np.asarray(eris.ovvv).reshape(nocc * nvir, -1))
    ovvv = ovvv.reshape(nocc, nvir, nvir, nvir)                       # (ic|ab)
    ovvo, oovv, ovoo = (np.asarray(getattr(eris, k)) for k in ("ovvo", "oovv", "ovoo"))
    voov = ovvo.transpose(1, 0, 3, 2)
    tau = t2 + np.einsum("ia,jb->ijab", t1, t1)
    # (a)
    w_a = -np.einsum("jc,icba->bija", t1, ovvv)                       # wVooV0
    w_b = np.einsum("ibac,jc->bija", ovvv, t1)                        # wVOov0
    fvv = 2 * np.einsum("kc,kcab->ab", t1, ovvv) - np.einsum("kc,kbca->ab", t1, ovvv)
    r1 = np.einsum("jicb,jcba->ia", 2 * t2 - t2.transpose(1, 0, 2, 3), ovvv)
    c = -np.einsum("ka,ijcd,kcdb->ijab", t1, tau, ovvv, optimize=True)
    # (b)
    c += w_b.transpose(1, 2, 0, 3)
    c += np.einsum("ijac,bc->ijab", t2, fvv)
    r1 += np.einsum("ib,ab->ia", t1, fvv)
    # (c)
    w = w_a + np.einsum("kbij,ka->bija", ovoo, t1) - oovv.transpose(2, 0, 1, 3)
    w += np.einsum("bkic,jkca->bija", voov, 0.5 * t2 + np.einsum("jc,ka->jkca", t1, t1),
                   optimize=True)
    x = np.einsum("jkca,ckib->jaib", t2, w, optimize=True)
    c += x.transpose(2, 0, 1, 3) + 0.5 * x.transpose(0, 2, 1, 3)
    return c, r1, w_b + 0.5 * w_a


def _eia(my, eris, nocc):
    return eris.mo_energy[:nocc, None] - (eris.mo_energy[None, nocc:] + my.level_shift)


def _accelerated(mf, precision="strict"):
    my = hyperqc.accelerate(cc.CCSD(mf, frozen=1), device="cuda", precision=precision)
    my.conv_tol, my.conv_tol_normt = 1e-10, 1e-8
    return my


def _fallbacks(caught):
    return [w for w in caught if issubclass(w.category, HyperQCFallbackWarning)]


# ------------------------------------------------------------------ CPU side
def test_block_size_rule_is_pyscfs():
    nocc, nvir = 4, 19
    assert voov_block_size(nocc, nvir, 1e6) == nvir
    assert voov_block_size(nocc, nvir, -100.0) == pyscf_ccsd.BLKMIN
    unit = nocc ** 2 * nvir * 7 + nocc ** 3 + nocc * nvir ** 2
    headroom = (10.5 * unit + nocc ** 4) * 8 / .9e6
    assert voov_block_size(nocc, nvir, headroom) == 10


@pytest.mark.parametrize("kind", ["conv", "df"])
@pytest.mark.parametrize("squeezed", [False, True])
def test_cpu_residuals_and_the_written_out_terms_add_up_to_pyscf(water, kind, squeezed):
    """No GPU involved: the CPU share, the terms of the device kernel written
    out with einsum and the ladder are PySCF's update_amps, term by term."""
    mf, _ref = water[kind]
    my = cc.CCSD(mf, frozen=1)
    eris = my.ao2mo()
    nocc = my.nocc
    nvir = my.nmo - nocc
    t1, t2 = _amplitudes(nocc, nvir, 3)
    want1, want2 = my.update_amps(t1, t2, eris)
    c, r1_terms, early = _numpy_terms(t1, t2, eris)
    handed = []

    def wvoov():
        handed.append(1)
        return early

    if squeezed:
        my.max_memory = 1                 # MB: blocks of BLKMIN virtual orbitals
    r1, r2 = cpu_residuals(my, t1, t2, eris, wvoov)
    assert len(handed) == (-(-nvir // pyscf_ccsd.BLKMIN) if squeezed else 1)
    r1 += r1_terms
    r2 += c
    r2 += 0.5 * my._add_vvvv(t1, t2, eris, t2sym="jiba")
    got1, got2 = amplitudes_from_residuals(r1, r2, _eia(my, eris, nocc))
    assert got1 is r1 and got2 is r2
    assert abs(got1 - want1).max() < 1e-12
    assert abs(got2 - want2).max() < 1e-12


# ------------------------------------------------------------------ device kernel
@pytest.mark.gpu
@pytest.mark.parametrize("kind", ["conv", "df"])
@pytest.mark.parametrize("one_per_batch", [False, True])
def test_device_terms_match_the_written_out_terms(water, kind, one_per_batch):
    """In-memory integrals (conventional) and HDF5 datasets (DF), all occupied
    indices in one batch and one per batch."""
    mf, _ref = water[kind]
    nvir = 19
    tuning = dict(ACCELERATE)
    if one_per_batch:
        tuning["ccsd_terms_batch_bytes"] = 3 * nvir ** 3 * 8
    with hyperqc.config_context(tuning=tuning):
        my = _accelerated(mf)
        eris = my.ao2mo()
        nocc = my.nocc
        assert my.nmo - nocc == nvir
        terms = eris._hyperqc_ladder.get_terms()
        assert terms is not None and terms.k_batch == (1 if one_per_batch else nocc)
        t1, t2 = _amplitudes(nocc, nvir, 5)
        job = terms.submit(t1, t2)
        early, res = job.wvoov.result(), job.result.result()
    c, r1, w = _numpy_terms(t1, t2, eris)
    assert early.shape == (nvir, nocc, nocc, nvir) and abs(early - w).max() < 1e-13
    assert abs(res.c - c).max() < 1e-12
    assert abs(res.r1 - r1).max() < 1e-12
    info = terms.info()
    assert info["device"] == "cuda" and info["calls"] == 1
    assert 0.0 < info["seconds_first"] <= info["seconds"]
    with pytest.raises(ValueError, match="amplitudes"):
        terms.submit(t1[:, :-1], t2)


@pytest.mark.gpu
def test_device_terms_reject_wrong_shapes_and_missing_vram(water):
    mf, _ref = water["conv"]
    mgr = get_memory_manager()
    with hyperqc.config_context(tuning=ACCELERATE):
        my = _accelerated(mf)
        eris = my.ao2mo()
        engine = eris._hyperqc_ladder.get()
        nocc, nvir = my.nocc, my.nmo - my.nocc
        blocks = {k: getattr(eris, k) for k in ("ovvv", "ovvo", "oovv", "ovoo")}
        reserved = mgr.reserved("vram")
        with pytest.raises(ValueError, match="ovvv"):
            DeviceTerms(nocc, nvir + 1, worker=engine, **blocks)
        with pytest.raises(ValueError, match="ovoo"):
            DeviceTerms(nocc, nvir, worker=engine, **{**blocks, "ovoo": None})
    with hyperqc.config_context(tuning={**ACCELERATE, "ccsd_terms_batch_bytes": 1}):
        with pytest.raises(HyperQCMemoryError, match="VRAM"):
            DeviceTerms(nocc, nvir, worker=engine, **blocks)
    assert mgr.reserved("vram") == reserved
    with hyperqc.config_context(tuning=ACCELERATE):
        terms = DeviceTerms(nocc, nvir, worker=engine, **blocks)
        assert mgr.reserved("vram") == reserved + terms.device_bytes
        terms.close()
        terms.close()
        assert mgr.reserved("vram") == reserved
        with pytest.raises(RuntimeError, match="closed"):
            terms.submit(*_amplitudes(nocc, nvir, 1))


# ------------------------------------------------------------------ adapter
@pytest.mark.gpu
@pytest.mark.parametrize("kind", ["conv", "df"])
def test_one_split_update_matches_pyscf(water, kind):
    mf, _ref = water[kind]
    plain = cc.CCSD(mf, frozen=1)
    nocc, nvir = plain.nocc, plain.nmo - plain.nocc
    t1, t2 = _amplitudes(nocc, nvir, 11)
    want1, want2 = plain.update_amps(t1, t2, plain.ao2mo())
    with hyperqc.config_context(tuning=ACCELERATE):
        my = _accelerated(mf)
        eris = my.ao2mo()
        with warnings.catch_warnings():
            warnings.simplefilter("error", HyperQCFallbackWarning)
            got1, got2 = my.update_amps(t1, t2, eris)
        holder = eris._hyperqc_ladder
        assert holder.terms is not None and holder.terms.info()["calls"] == 1
        assert holder.engine.info()["calls"] == 1
    assert abs(got1 - want1).max() < 1e-11
    assert abs(got2 - want2).max() < 1e-11


@pytest.mark.gpu
@pytest.mark.parametrize("kind", ["conv", "df"])
def test_split_ccsd_matches_pyscf_and_reports_its_parts(water, kind):
    mf, ref = water[kind]
    mgr = get_memory_manager()
    reserved = mgr.reserved("vram")
    with hyperqc.config_context(tuning=ACCELERATE):
        my = _accelerated(mf)
        with warnings.catch_warnings():
            warnings.simplefilter("error", HyperQCFallbackWarning)
            my.kernel()
    assert my.converged
    assert abs(my.e_corr - ref.e_corr) < 1e-10
    assert abs(my.t1 - ref.t1).max() < 1e-8 and abs(my.t2 - ref.t2).max() < 1e-8
    info = my.hyperqc_info
    assert info["route"] == "hyperqc"
    assert info["terms"]["device"] == "cuda"
    assert info["terms"]["calls"] == info["ladder"]["calls"] >= 5
    assert info["memory"]["min_block_term"] == "voov"
    # the integrals of both device kernels went away with the eris object
    assert mgr.reserved("vram") == reserved


@pytest.mark.gpu
def test_terms_switched_off_run_pyscfs_update_without_a_warning(water):
    mf, ref = water["df"]
    with hyperqc.config_context(tuning={**ACCELERATE, "ccsd_terms_gpu": False}):
        my = _accelerated(mf)
        with warnings.catch_warnings():
            warnings.simplefilter("error", HyperQCFallbackWarning)
            my.kernel()
    info = my.hyperqc_info
    assert info["terms"] == {"device": "cpu", "reason": "switched off by tuning['ccsd_terms_gpu']"}
    assert info["route"] == "hyperqc" and info["ladder"]["fp64_device"] >= 5
    assert abs(my.e_corr - ref.e_corr) < 1e-10


@pytest.mark.gpu
def test_terms_that_do_not_fit_fall_back_with_one_warning(water):
    mf, ref = water["conv"]
    with hyperqc.config_context(tuning={**ACCELERATE, "ccsd_terms_batch_bytes": 1}):
        my = _accelerated(mf)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            my.kernel()
    told = _fallbacks(caught)
    assert len(told) == 1 and "apart from the ladder" in str(told[0].message)
    info = my.hyperqc_info
    assert info["terms"]["device"] == "cpu" and "VRAM" in info["terms"]["reason"]
    assert info["route"] == "hyperqc" and info["ladder"]["fp64_device"] >= 5
    assert abs(my.e_corr - ref.e_corr) < 1e-10


@pytest.mark.gpu
@pytest.mark.parametrize("stage", ["before the hand-over", "after the hand-over"])
def test_device_failure_in_mid_run_returns_to_pyscf(water, monkeypatch, stage):
    """The third evaluation fails on the device: that iteration is evaluated
    again by PySCF, the later ones too, and the answer is unchanged."""
    mf, ref = water["df"]
    real = DeviceTerms._evaluate_parts
    calls = []

    def flaky(self, t1, t2, early):
        calls.append(1)
        if len(calls) == 3:
            if stage == "after the hand-over":
                real(self, t1, t2, early)
            raise HyperQCMemoryError("simulated device failure")
        return real(self, t1, t2, early)

    monkeypatch.setattr(DeviceTerms, "_evaluate_parts", flaky)
    with hyperqc.config_context(tuning=ACCELERATE):
        my = _accelerated(mf)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            my.kernel()
    told = _fallbacks(caught)
    assert len(told) == 1 and "simulated device failure" in str(told[0].message)
    assert len(calls) == 3
    info = my.hyperqc_info
    assert info["terms"] == {"device": "cpu", "reason": "simulated device failure"}
    assert info["ladder"]["fp64_device"] == info["ladder"]["calls"] >= 5
    assert my.converged and abs(my.e_corr - ref.e_corr) < 1e-10


@pytest.mark.gpu
def test_split_update_only_replaces_pyscfs_own_update_amps(water, monkeypatch):
    mf, ref = water["conv"]
    my = _accelerated(mf)
    assert hq_cc.split_update_reason(my) is None
    assert hq_cc.split_update_reason(_accelerated(water["df"][0])) is None
    plain = pyscf_ccsd.CCSD.update_amps
    seen = []

    def other(self, t1, t2, eris):
        seen.append(1)
        return plain(self, t1, t2, eris)

    monkeypatch.setattr(pyscf_ccsd.CCSD, "update_amps", other)
    assert "does not use pyscf.cc.ccsd.update_amps" in hq_cc.split_update_reason(my)
    with hyperqc.config_context(tuning=ACCELERATE):
        with pytest.warns(HyperQCFallbackWarning, match="apart from the ladder"):
            my.kernel()
    assert len(seen) == my.hyperqc_info["ladder"]["calls"] >= 5
    assert my.hyperqc_info["terms"]["device"] == "cpu"
    assert abs(my.e_corr - ref.e_corr) < 1e-10


# ------------------------------------------------- VRAM: terms before float32
def _budget_for_one_ladder_precision(mf):
    """A VRAM budget (GiB) in which the float64 ladder integrals and the
    device terms fit, and the float32 copy of the ladder integrals on top of
    them does not."""
    with hyperqc.config_context(tuning=ACCELERATE):
        my = _accelerated(mf)
        eris = my.ao2mo()
        engine = eris._hyperqc_ladder.get()
        plan64 = engine.plans["float64"].nbytes
        transient = engine.transient_bytes()
        del eris, engine
    nocc, nvir = my.nocc, my.nmo - my.nocc
    device, fixed, per_k = _sizes(nocc, nvir)
    smallest = device + fixed + 3 * per_k           # one occupied index per batch
    held = get_memory_manager().reserved("vram")    # by objects of earlier tests still alive
    return (held + plan64 + (smallest + transient) / 0.92 + plan64 / 4) / 2**30


@pytest.mark.gpu
@pytest.mark.parametrize("kind", ["conv", "df"])
def test_device_terms_get_the_vram_before_float32_ladder_integrals(water, kind):
    mf, ref = water[kind]
    mgr = get_memory_manager()
    gc.collect()          # objects of earlier tests that only the cycle collector frees
    reserved = mgr.reserved("vram")
    budget = _budget_for_one_ladder_precision(mf)
    # the control: without the device terms both ladder precisions fit, and the
    # terms do not fit next to them
    with hyperqc.config_context(vram_limit_gb=budget, tuning=ACCELERATE):
        my = _accelerated(mf, "balanced")
        eris = my.ao2mo()
        engine = eris._hyperqc_ladder.get()
        nocc, nvir = my.nocc, my.nmo - my.nocc
        spare = engine.reduced_precision_bytes()
        assert engine.mode == "delta" and spare > 0
        assert batch_size(nocc, nvir, engine) < 1 <= batch_size(nocc, nvir, engine, spare)
        del eris, engine
        my = _accelerated(mf, "balanced")
        with warnings.catch_warnings():
            warnings.simplefilter("error", HyperQCFallbackWarning)
            my.kernel()
    info = my.hyperqc_info
    assert info["terms"]["device"] == "cuda" and info["terms"]["calls"] >= 5
    lad = info["ladder"]
    assert lad["precision_mode"] == "balanced" and lad["scheme"] == "fp64"
    assert list(lad["plans"]) == ["float64"] and lad["fp32"] == 0
    assert lad["fp64_device"] == lad["calls"] and lad["fp64_cpu"] == 0
    assert len(lad["notes"]) == 1 and "float32 increments not used" in lad["notes"][0]
    assert abs(my.e_corr - ref.e_corr) < 1e-10
    gc.collect()          # PySCF 2.11 keeps the integrals of the control in a reference cycle
    assert mgr.reserved("vram") == reserved


@pytest.mark.gpu
def test_float32_ladder_integrals_stay_when_the_terms_would_not_fit_anyway(water):
    mf, ref = water["conv"]
    with hyperqc.config_context(tuning={**ACCELERATE, "ccsd_terms_batch_bytes": 1}):
        my = _accelerated(mf, "balanced")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            my.kernel()
    assert len(_fallbacks(caught)) == 1
    info = my.hyperqc_info
    assert info["terms"]["device"] == "cpu"
    lad = info["ladder"]
    assert lad["scheme"] == "delta" and sorted(lad["plans"]) == ["float32", "float64"]
    assert lad["fp32"] >= 5 and lad["notes"] == []
    assert abs(my.e_corr - ref.e_corr) < 1e-8


# ------------------------------------------------- the PySCF it was verified on
def test_installed_pyscf_is_one_the_split_update_was_compared_with():
    """Fails after a PySCF upgrade that touched ``update_amps`` or
    ``_add_ovvv_``.  When the other tests of this file pass with the new
    release, add the digest below to ``hq_cc.VERIFIED_UPDATE_AMPS``."""
    import pyscf

    digest = hq_cc.update_amps_digest()
    assert digest in hq_cc.VERIFIED_UPDATE_AMPS, (
        f"PySCF {pyscf.__version__}: digest {digest} is not in VERIFIED_UPDATE_AMPS")


@pytest.mark.gpu
def test_unverified_pyscf_keeps_its_own_update_amps(water, monkeypatch):
    mf, ref = water["df"]
    monkeypatch.setattr(hq_cc, "VERIFIED_UPDATE_AMPS", {"0" * 64: "0.0"})
    my = _accelerated(mf)
    reason = hq_cc.split_update_reason(my)
    assert "not one the split update was compared with (PySCF 0.0)" in reason
    with hyperqc.config_context(tuning=ACCELERATE):
        with pytest.warns(HyperQCFallbackWarning, match="apart from the ladder"):
            my.kernel()
    assert my.hyperqc_info["terms"] == {"device": "cpu", "reason": reason}
    assert my.hyperqc_info["ladder"]["fp64_device"] >= 5
    assert abs(my.e_corr - ref.e_corr) < 1e-10
    # the user's own responsibility, on request
    with hyperqc.config_context(tuning={**ACCELERATE, "ccsd_terms_unverified_pyscf": True}):
        my = _accelerated(mf)
        assert hq_cc.split_update_reason(my) is None
        with warnings.catch_warnings():
            warnings.simplefilter("error", HyperQCFallbackWarning)
            my.kernel()
    assert my.hyperqc_info["terms"]["device"] == "cuda"
    assert abs(my.e_corr - ref.e_corr) < 1e-10
