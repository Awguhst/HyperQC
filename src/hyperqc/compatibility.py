"""Machine-readable compatibility matrix.

One table, defined here, is the single source for ``compatibility.json`` (the
packaged, machine-readable copy), ``COMPATIBILITY.md`` and the fall-back
message of :func:`hyperqc.accelerate`.  ``hyperqc compatibility --write``
regenerates both files; a test fails when they are out of date.

Statuses
--------
``fully_accelerated``      HyperQC kernels on CPU, GPU and both; validated against PySCF.
``partially_accelerated``  The dominant step runs on HyperQC kernels, the rest on PySCF.
``gpu4pyscf_delegated``    Run by GPU4PySCF when it is installed and predicted to be faster.
``cpu_fallback``           Runs on stock PySCF; ``accelerate`` says so.
``experimental``           Implemented and tested on small cases only; may change.
``implemented_untested``   The code path exists but no test exercises it.
``unsupported``            Known not to work through HyperQC.

A status describes what is implemented *and tested in this repository*, not
what is planned.
"""
from __future__ import annotations

import json
import os
from typing import Any, Optional

__all__ = ["STATUSES", "matrix", "compatibility_matrix", "lookup", "to_json", "to_markdown",
           "write_files"]

STATUSES = {
    "fully_accelerated": "Fully accelerated",
    "partially_accelerated": "Partially accelerated",
    "gpu4pyscf_delegated": "GPU4PySCF delegated",
    "cpu_fallback": "CPU fallback",
    "experimental": "Experimental",
    "implemented_untested": "Implemented but untested",
    "unsupported": "Unsupported",
}

_SCF_NOTE = ("Delegated to GPU4PySCF above a measured size threshold when it is installed; "
             "otherwise stock PySCF under HyperQC's thread budget. Results are copied back "
             "as NumPy arrays.")

# ``classes``: fully qualified PySCF classes the entry applies to (an object
# matches if any class in its MRO is listed; more specific entries come first).
_ENTRIES: list[dict[str, Any]] = [
    # ----------------------------------------------------------------- MP2
    {"id": "df-rmp2", "family": "MP2", "method": "DF-MP2 / RI-MP2 energy, restricted",
     "classes": ["pyscf.mp.dfmp2.DFRMP2"],
     "status": "fully_accelerated", "devices": ["cpu", "cuda", "hybrid"],
     "precision": ["strict", "balanced", "experimental_fast"], "out_of_core": True,
     "notes": "Frozen core, SCS components, amplitudes (float64) and density matrices. "
              "Small jobs are handed to PySCF by device='auto'. Periodic, complex-orbital, "
              "force_outcore and user-supplied-integral runs fall back to PySCF with a warning.",
     "tests": "tests/test_mp2.py, tests/test_integrals.py"},
    {"id": "df-rmp2-grad", "family": "MP2", "method": "DF-MP2 gradients and relaxed densities",
     "classes": [], "status": "cpu_fallback", "devices": ["cpu"], "precision": ["strict"],
     "notes": "PySCF's code runs from the adapter object; not covered by tests."},
    {"id": "df-ump2", "family": "MP2", "method": "DF-MP2, unrestricted",
     "classes": ["pyscf.mp.dfump2.DFUMP2"], "status": "cpu_fallback", "devices": ["cpu"],
     "precision": ["strict"], "notes": "Next MP2 target: same pair kernel with two spin blocks."},
    {"id": "mp2-conventional", "family": "MP2", "method": "Conventional MP2 (four-index integrals)",
     "classes": ["pyscf.mp.mp2.RMP2", "pyscf.mp.ump2.UMP2", "pyscf.mp.gmp2.GMP2"],
     "status": "cpu_fallback", "devices": ["cpu"], "precision": ["strict"],
     "notes": "Use density fitting (mp.dfmp2.DFMP2) for the accelerated path."},
    # ----------------------------------------------------------------- SCF
    {"id": "rhf", "family": "SCF", "method": "RHF and DF-RHF",
     "classes": ["pyscf.scf.hf.RHF"], "status": "gpu4pyscf_delegated",
     "devices": ["cpu", "cuda"], "precision": ["strict"], "notes": _SCF_NOTE,
     "tests": "tests/test_scf_adapter.py"},
    {"id": "uhf", "family": "SCF", "method": "UHF and DF-UHF",
     "classes": ["pyscf.scf.uhf.UHF"], "status": "gpu4pyscf_delegated",
     "devices": ["cpu", "cuda"], "precision": ["strict"], "notes": _SCF_NOTE,
     "tests": "tests/test_scf_adapter.py"},
    {"id": "rks", "family": "SCF", "method": "RKS and DF-RKS (LDA, GGA, hybrid)",
     "classes": ["pyscf.dft.rks.RKS"], "status": "gpu4pyscf_delegated",
     "devices": ["cpu", "cuda"], "precision": ["strict"],
     "notes": _SCF_NOTE + " gpu4pyscf-libxc 0.9.0 crashed on hybrid functionals on the "
              "reference machine; use another version.",
     "tests": "tests/test_scf_adapter.py"},
    {"id": "uks", "family": "SCF", "method": "UKS and DF-UKS",
     "classes": ["pyscf.dft.uks.UKS"], "status": "implemented_untested",
     "devices": ["cpu", "cuda"], "precision": ["strict"],
     "notes": "Same delegation code as RKS; no test yet."},
    {"id": "scf-other", "family": "SCF",
     "method": "ROHF, ROKS, GHF, GKS, relativistic (DHF, X2C), solvent-wrapped SCF",
     "classes": ["pyscf.scf.rohf.ROHF", "pyscf.dft.roks.ROKS", "pyscf.scf.ghf.GHF",
                 "pyscf.dft.gks.GKS", "pyscf.scf.dhf.DHF", "pyscf.scf.hf.SCF"],
     "status": "implemented_untested",
     "devices": ["cpu", "cuda"], "precision": ["strict"],
     "notes": "The adapter tries GPU4PySCF's conversion and runs PySCF if that fails; "
              "none of these classes is covered by tests."},
    # ------------------------------------------------------------------ CC
    {"id": "rccsd", "family": "Coupled cluster",
     "method": "Closed-shell CCSD and DF-CCSD energies and amplitudes (also the lambda equations)",
     "classes": ["pyscf.cc.ccsd.CCSD", "pyscf.cc.dfccsd.RCCSD"],
     "status": "partially_accelerated", "devices": ["cpu", "cuda", "hybrid", "auto"],
     "precision": ["strict", "balanced", "experimental_fast"],
     "notes": "The particle-particle ladder, the (ov|vv) terms and one of the two chains of the "
              "(vo|ov) loop run on the GPU (hyperqc.kernels.ccsd, ccsd_terms) while the CPU "
              "evaluates the other terms of the same iteration in PySCF's formulation. balanced: "
              "float32 increments from a float64 reference with sampled float64 verification, "
              "for the ladder only, and float64 where the other GPU terms need the VRAM of the "
              "float32 integrals. The ladder integrals must fit in VRAM (symmetric plan: about "
              "150 to 160 virtuals in float64 / 185 to 190 in float32 on a 6 GB card; block plan "
              "beyond that for DF); otherwise PySCF runs with a warning. When the integrals of "
              "the other GPU terms do not fit next to them (beyond about 26 occupied / 150 "
              "virtual orbitals on that card), or the installed PySCF's update_amps is not the "
              "one the division was verified against (PySCF 2.8.0 to 2.15.1), PySCF's update_amps runs "
              "beside the GPU ladder, also with a warning. AO-direct and out-of-core-only cases "
              "fall back. device='cpu' is PySCF's implementation."},
    {"id": "ccsd-t", "family": "Coupled cluster", "method": "(T) correction, CCSD density matrices",
     "classes": [], "status": "cpu_fallback", "devices": ["cpu"], "precision": ["strict"],
     "notes": "PySCF's CPU code, called through the HyperQC CCSD object; results validated "
              "against stock PySCF."},
    {"id": "ccsd-open-shell", "family": "Coupled cluster",
     "method": "UCCSD, GCCSD, complex RCCSD",
     "classes": ["pyscf.cc.uccsd.UCCSD", "pyscf.cc.gccsd.GCCSD", "pyscf.cc.rccsd.RCCSD"],
     "status": "cpu_fallback", "devices": ["cpu"], "precision": ["strict"],
     "notes": "No HyperQC kernel."},
    {"id": "eom-cc", "family": "Coupled cluster", "method": "EOM-CCSD (IP, EA, EE, SF)",
     "classes": ["pyscf.cc.eom_rccsd.EOM", "pyscf.cc.eom_uccsd.EOM", "pyscf.cc.eom_gccsd.EOM"],
     "status": "cpu_fallback", "devices": ["cpu"], "precision": ["strict"], "notes": ""},
    # ----------------------------------------------------------- everything else
    {"id": "tdscf", "family": "Excited states", "method": "TDHF, TDA, TDDFT",
     "classes": ["pyscf.tdscf.rhf.TDBase", "pyscf.tdscf.rhf.TDA", "pyscf.tdscf.rhf.TDHF"],
     "status": "cpu_fallback", "devices": ["cpu"], "precision": ["strict"],
     "notes": "GPU4PySCF has TDDFT; delegation is not wired up."},
    {"id": "mcscf", "family": "Multireference", "method": "CASCI, CASSCF, NEVPT2",
     "classes": ["pyscf.mcscf.casci.CASBase", "pyscf.mcscf.casci.CASCI",
                 "pyscf.mcscf.mc1step.CASSCF"],
     "status": "cpu_fallback", "devices": ["cpu"], "precision": ["strict"], "notes": ""},
    {"id": "ci", "family": "Configuration interaction", "method": "CISD, FCI, selected CI",
     "classes": ["pyscf.ci.cisd.CISD", "pyscf.ci.ucisd.UCISD", "pyscf.ci.gcisd.GCISD",
                 "pyscf.fci.direct_spin1.FCIBase"],
     "status": "cpu_fallback", "devices": ["cpu"], "precision": ["strict"], "notes": ""},
    {"id": "adc-gw", "family": "Green's function methods", "method": "ADC(2), ADC(3), GW, RPA",
     "classes": ["pyscf.adc.radc.RADC", "pyscf.adc.uadc.UADC", "pyscf.gw.gw_ac.GWAC",
                 "pyscf.gw.rpa.RPA"],
     "status": "cpu_fallback", "devices": ["cpu"], "precision": ["strict"], "notes": ""},
    {"id": "grad-hess", "family": "Properties",
     "method": "Nuclear gradients, Hessians, NMR and other response properties",
     "classes": ["pyscf.grad.rhf.GradientsBase", "pyscf.hessian.rhf.HessianBase"],
     "status": "cpu_fallback", "devices": ["cpu"], "precision": ["strict"],
     "notes": "GPU4PySCF has gradients and Hessians for SCF; delegation is not wired up."},
    {"id": "pbc", "family": "Periodic systems", "method": "All pyscf.pbc methods",
     "classes": ["pyscf.pbc.scf.hf.SCF", "pyscf.pbc.mp.kmp2.KMP2", "pyscf.pbc.cc.kccsd_rhf.RCCSD"],
     "status": "cpu_fallback", "devices": ["cpu"], "precision": ["strict"],
     "notes": "Periodic SCF objects are not delegated."},
]

# Infrastructure that is not a PySCF method but is part of the public surface.
_COMPONENTS: list[dict[str, Any]] = [
    {"id": "einsum", "component": "hyperqc.backend.einsum / contract",
     "status": "fully_accelerated",
     "notes": "Pairwise contractions as GEMM on CPU, GPU or split across both; tiled to the "
              "VRAM budget; cuTENSOR for non-GEMM patterns. tests/test_contractions.py, "
              "tests/test_dispatcher.py"},
    {"id": "memory", "component": "Hierarchical memory (VRAM, RAM, pinned, disk)",
     "status": "fully_accelerated",
     "notes": "Budgets, reservations, tiled tensors, device tile cache with eviction, "
              "memory-mapped out-of-core tensors. tests/test_memory.py"},
    {"id": "scheduler", "component": "Calibrated cost model and CPU+GPU work sharing",
     "status": "fully_accelerated",
     "notes": "tests/test_scheduler.py; used by the tensor backend and DF-MP2."},
    {"id": "task-graph", "component": "General task-dependency-graph executor",
     "status": "unsupported",
     "notes": "Not implemented. The two-device work queue covers the kernels that exist; a "
              "general graph executor is on the roadmap."},
    {"id": "linalg-fft-sparse", "component": "Accelerated eigensolvers, FFT, sparse kernels",
     "status": "unsupported",
     "notes": "Not implemented; dense eigenproblems run on SciPy or, inside delegated SCF, "
              "on GPU4PySCF's cuSOLVER path."},
    {"id": "windows-native", "component": "Native Windows (no WSL)",
     "status": "implemented_untested",
     "notes": "Pure-Python package with no POSIX-only calls on the CPU path, but the test "
              "suite has only been run under WSL2. GPU4PySCF has no Windows wheel."},
]


def matrix() -> dict[str, Any]:
    """The whole matrix as plain data."""
    from . import __version__

    return {"hyperqc_version": __version__, "statuses": dict(STATUSES),
            "methods": [dict(e) for e in _ENTRIES], "components": [dict(c) for c in _COMPONENTS]}


compatibility_matrix = matrix          # the name exported as hyperqc.compatibility_matrix


def lookup(obj: Any) -> Optional[dict[str, Any]]:
    """The entry for a PySCF method object (matched through its class hierarchy)."""
    for cls in type(obj).__mro__:              # most specific class first
        name = f"{cls.__module__}.{cls.__qualname__}"
        for entry in _ENTRIES:
            if name in entry["classes"]:
                return dict(entry)
    return None


def to_json() -> str:
    return json.dumps(matrix(), indent=1, sort_keys=False) + "\n"


def to_markdown() -> str:
    out = ["# Compatibility matrix", "",
           "Generated from `src/hyperqc/compatibility.py` by `hyperqc compatibility --write`; "
           "the machine-readable copy is `src/hyperqc/compatibility.json`.", "",
           "A status describes what is implemented and tested in this repository. Anything not "
           "listed runs on stock PySCF: `hyperqc.accelerate()` returns the object unchanged and "
           "warns.", "", "| Status | Meaning |", "|---|---|",
           "| Fully accelerated | HyperQC kernels on CPU, GPU and both; validated against PySCF |",
           "| Partially accelerated | The dominant step runs on HyperQC kernels, the rest on PySCF |",
           "| GPU4PySCF delegated | Run by GPU4PySCF when installed and predicted to be faster |",
           "| CPU fallback | Runs on stock PySCF; `accelerate` says so |",
           "| Experimental | Implemented, tested on small cases only |",
           "| Implemented but untested | The code path exists but no test exercises it |",
           "| Unsupported | Known not to work through HyperQC |", "",
           "## Methods", "",
           "| Family | Method | Status | Devices | Precision modes | Out of core | Notes |",
           "|---|---|---|---|---|---|---|"]
    for e in _ENTRIES:
        out.append(f"| {e['family']} | {e['method']} | **{STATUSES[e['status']]}** | "
                   f"{', '.join(e.get('devices', []))} | {', '.join(e.get('precision', []))} | "
                   f"{'yes' if e.get('out_of_core') else 'no'} | {e.get('notes', '')} |")
    out += ["", "## Runtime components", "", "| Component | Status | Notes |", "|---|---|---|"]
    for c in _COMPONENTS:
        out.append(f"| {c['component']} | **{STATUSES[c['status']]}** | {c['notes']} |")
    counts: dict[str, int] = {}
    for e in _ENTRIES:
        counts[e["status"]] = counts.get(e["status"], 0) + 1
    out += ["", "## Summary", "",
            ", ".join(f"{STATUSES[s]}: {n}" for s, n in counts.items()) + " (method rows).", "",
            "HyperQC does not accelerate all of PySCF. One correlated method has its own "
            "kernels; mean-field methods are delegated; everything else is PySCF.", ""]
    return "\n".join(out)


def write_files(root: Optional[str] = None) -> list[str]:
    """Regenerate ``compatibility.json`` (next to this module) and, when ``root``
    is a source checkout, ``COMPATIBILITY.md``."""
    here = os.path.dirname(os.path.abspath(__file__))
    written = [os.path.join(here, "compatibility.json")]
    with open(written[0], "w", encoding="utf-8", newline="\n") as fh:
        fh.write(to_json())
    if root is None:
        cand = os.path.dirname(os.path.dirname(here))
        root = cand if os.path.isfile(os.path.join(cand, "pyproject.toml")) else None
    if root is not None:
        written.append(os.path.join(root, "COMPATIBILITY.md"))
        with open(written[1], "w", encoding="utf-8", newline="\n") as fh:
            fh.write(to_markdown())
    return written
