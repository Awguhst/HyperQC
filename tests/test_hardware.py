"""Hardware discovery, capabilities, thread control and the compatibility matrix."""
from __future__ import annotations

import json
import os

import pytest

import hyperqc
from hyperqc import compatibility
from hyperqc.hardware import discovery, topology
from hyperqc.hardware.capabilities import capabilities


def test_probe_reports_no_internal_errors():
    """A probe that raises is swallowed (discovery must never crash a
    calculation), which once hid a bug that silently disabled the GPU."""
    prof = discovery.detect(refresh=True)
    broken = [n for n in prof.probe_notes if "Error" in n or "Exception" in n]
    assert not broken, broken
    assert prof.cpu.physical_cores >= 1 and prof.cpu.logical_cores >= prof.cpu.physical_cores
    assert prof.memory.total_bytes > 0


@pytest.mark.gpu
def test_gpu_is_detected_when_cupy_works():
    prof = discovery.detect(refresh=True)
    assert prof.usable_gpus, prof.probe_notes
    caps = capabilities(refresh=True)
    assert caps.has_cuda and 0 < caps.vram_budget_bytes <= caps.vram_total_bytes


def test_profile_is_shareable():
    prof = discovery.detect()
    text = prof.to_json()
    data = json.loads(text)
    assert "hostname" not in data and len(data["hostname_hash"]) == 12
    for gpu in data["gpus"]:
        assert not str(gpu.get("uuid") or "").startswith("GPU-")      # no device serials
    home = os.path.expanduser("~")
    user = os.path.basename(home)
    if user and user not in ("root",) and len(user) > 2:
        assert f"/{user}/" not in text.replace("\\\\", "/")
    assert "Hardware profile" in prof.to_markdown() or prof.to_markdown().startswith("#")


def test_redact_path():
    r = discovery._redact_path
    assert r("/home/alice/work") == "/home/<user>/work"
    assert r("/mnt/c/Users/Bob/Desktop") == "/mnt/c/Users/<user>/Desktop"
    assert r("C:\\Users\\Bob\\x") == "C:\\Users\\<user>\\x"
    assert r("/tmp/scratch") == "/tmp/scratch"


def test_fingerprint_is_stable_across_calls():
    a = discovery.detect().fingerprint()
    b = discovery.detect(refresh=True).fingerprint()
    assert a == b and len(a) == 16


def test_capabilities_follow_the_configuration():
    hyperqc.configure(cpu_threads=2, ram_limit_gb=1.0, device="cpu")
    caps = capabilities()
    assert caps.cpu_threads == 2 and caps.ram_budget_bytes == 2**30
    assert not caps.has_cuda                       # device="cpu" excludes the GPU


def test_blas_limit_is_applied_and_restored():
    import numpy as np

    np.ones((4, 4)) @ np.ones((4, 4))              # make sure a BLAS is loaded
    before = {lib["filepath"]: lib["num_threads"] for lib in topology.blas_thread_state()
              if lib["user_api"] == "blas"}
    assert before
    with topology.limit_blas_threads(1):
        inside = [lib["num_threads"] for lib in topology.blas_thread_state()
                  if lib["user_api"] == "blas"]
        assert inside and all(n == 1 for n in inside)
    after = {lib["filepath"]: lib["num_threads"] for lib in topology.blas_thread_state()
             if lib["user_api"] == "blas"}
    assert after == before


def test_thread_budget_never_oversubscribes():
    for total, logical in [(1, 1), (4, 4), (4, 8), (8, 16), (6, 6)]:
        b = topology.thread_budget(gpu_active=True, total=total, logical=logical)
        assert b.cpu_compute >= 1
        assert b.cpu_compute + b.gpu_driver <= max(logical, 2)
        assert topology.thread_budget(False, total, logical).cpu_compute == total


# ------------------------------------------------------------ compatibility
def test_matrix_is_consistent():
    m = compatibility.matrix()
    ids = [e["id"] for e in m["methods"]]
    assert len(ids) == len(set(ids))
    for entry in m["methods"] + m["components"]:
        assert entry["status"] in compatibility.STATUSES
    assert hyperqc.compatibility_matrix()["methods"] == m["methods"]


def test_packaged_files_are_up_to_date():
    here = os.path.dirname(os.path.abspath(compatibility.__file__))
    with open(os.path.join(here, "compatibility.json"), encoding="utf-8") as fh:
        assert json.load(fh) == json.loads(compatibility.to_json()), \
            "run `hyperqc compatibility --write`"
    md = os.path.join(os.path.dirname(os.path.dirname(here)), "COMPATIBILITY.md")
    if os.path.isfile(md):
        with open(md, encoding="utf-8") as fh:
            assert fh.read() == compatibility.to_markdown(), "run `hyperqc compatibility --write`"


def test_lookup_resolves_the_most_specific_class(water_dimer):
    from pyscf import cc, dft, mp, scf
    from pyscf.mp import dfmp2

    mf = scf.RHF(water_dimer)
    assert compatibility.lookup(mf)["id"] == "rhf"
    assert compatibility.lookup(mf.density_fit())["id"] == "rhf"
    assert compatibility.lookup(scf.UHF(water_dimer))["id"] == "uhf"
    assert compatibility.lookup(dft.RKS(water_dimer))["id"] == "rks"
    assert compatibility.lookup(dft.UKS(water_dimer))["id"] == "uks"
    assert compatibility.lookup(scf.ROHF(water_dimer))["id"] == "scf-other"
    assert compatibility.lookup(dfmp2.DFMP2(mf))["id"] == "df-rmp2"
    assert compatibility.lookup(mp.MP2(mf))["id"] == "mp2-conventional"
    assert compatibility.lookup(cc.CCSD(mf))["id"] == "rccsd"
    assert compatibility.lookup(cc.CCSD(mf.density_fit()))["id"] == "rccsd"
    assert compatibility.lookup(cc.UCCSD(scf.UHF(water_dimer)))["id"] == "ccsd-open-shell"
    assert compatibility.lookup(object()) is None


def test_statuses_match_what_accelerate_does(water_dimer):
    """The matrix may not promise more than :func:`hyperqc.accelerate` delivers."""
    import warnings

    from pyscf import cc, mp, scf
    from pyscf.mp import dfmp2

    mf = scf.RHF(water_dimer)
    cases = [dfmp2.DFMP2(mf), mp.MP2(mf), cc.CCSD(mf), cc.UCCSD(scf.UHF(water_dimer)), mf]
    for obj in cases:
        status = compatibility.lookup(obj)["status"]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            out = hyperqc.accelerate(obj)
        fell_back = any(issubclass(w.category, hyperqc.HyperQCFallbackWarning) for w in caught)
        if status == "cpu_fallback":
            assert out is obj and fell_back, type(obj)
        else:
            assert hyperqc.api.is_accelerated(out) and not fell_back, type(obj)
