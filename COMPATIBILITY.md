# Compatibility matrix

Generated from `src/hyperqc/compatibility.py` by `hyperqc compatibility --write`; the machine-readable copy is `src/hyperqc/compatibility.json`.

A status describes what is implemented and tested in this repository. Anything not listed runs on stock PySCF: `hyperqc.accelerate()` returns the object unchanged and warns.

| Status | Meaning |
|---|---|
| Fully accelerated | HyperQC kernels on CPU, GPU and both; validated against PySCF |
| Partially accelerated | The dominant step runs on HyperQC kernels, the rest on PySCF |
| GPU4PySCF delegated | Run by GPU4PySCF when installed and predicted to be faster |
| CPU fallback | Runs on stock PySCF; `accelerate` says so |
| Experimental | Implemented, tested on small cases only |
| Implemented but untested | The code path exists but no test exercises it |
| Unsupported | Known not to work through HyperQC |

## Methods

| Family | Method | Status | Devices | Precision modes | Out of core | Notes |
|---|---|---|---|---|---|---|
| MP2 | DF-MP2 / RI-MP2 energy, restricted | **Fully accelerated** | cpu, cuda, hybrid | strict, balanced, experimental_fast | yes | Frozen core, SCS components, amplitudes (float64) and density matrices. Small jobs are handed to PySCF by device='auto'. Periodic, complex-orbital, force_outcore and user-supplied-integral runs fall back to PySCF with a warning. |
| MP2 | DF-MP2 gradients and relaxed densities | **CPU fallback** | cpu | strict | no | PySCF's code runs from the adapter object; not covered by tests. |
| MP2 | DF-MP2, unrestricted | **CPU fallback** | cpu | strict | no | Next MP2 target: same pair kernel with two spin blocks. |
| MP2 | Conventional MP2 (four-index integrals) | **CPU fallback** | cpu | strict | no | Use density fitting (mp.dfmp2.DFMP2) for the accelerated path. |
| SCF | RHF and DF-RHF | **GPU4PySCF delegated** | cpu, cuda | strict | no | Delegated to GPU4PySCF above a measured size threshold when it is installed; otherwise stock PySCF under HyperQC's thread budget. Results are copied back as NumPy arrays. |
| SCF | UHF and DF-UHF | **GPU4PySCF delegated** | cpu, cuda | strict | no | Delegated to GPU4PySCF above a measured size threshold when it is installed; otherwise stock PySCF under HyperQC's thread budget. Results are copied back as NumPy arrays. |
| SCF | RKS and DF-RKS (LDA, GGA, hybrid) | **GPU4PySCF delegated** | cpu, cuda | strict | no | Delegated to GPU4PySCF above a measured size threshold when it is installed; otherwise stock PySCF under HyperQC's thread budget. Results are copied back as NumPy arrays. gpu4pyscf-libxc 0.9.0 crashed on hybrid functionals on the reference machine; use another version. |
| SCF | UKS and DF-UKS | **Implemented but untested** | cpu, cuda | strict | no | Same delegation code as RKS; no test yet. |
| SCF | ROHF, ROKS, GHF, GKS, relativistic (DHF, X2C), solvent-wrapped SCF | **Implemented but untested** | cpu, cuda | strict | no | The adapter tries GPU4PySCF's conversion and runs PySCF if that fails; none of these classes is covered by tests. |
| Coupled cluster | Closed-shell CCSD and DF-CCSD energies and amplitudes (also the lambda equations) | **Partially accelerated** | cpu, cuda, hybrid, auto | strict, balanced, experimental_fast | no | The particle-particle ladder, the (ov|vv) terms and one of the two chains of the (vo|ov) loop run on the GPU (hyperqc.kernels.ccsd, ccsd_terms) while the CPU evaluates the other terms of the same iteration in PySCF's formulation. balanced: float32 increments from a float64 reference with sampled float64 verification, for the ladder only, and float64 where the other GPU terms need the VRAM of the float32 integrals. The ladder integrals must fit in VRAM (symmetric plan: about 150 to 160 virtuals in float64 / 185 to 190 in float32 on a 6 GB card; block plan beyond that for DF); otherwise PySCF runs with a warning. When the integrals of the other GPU terms do not fit next to them (beyond about 26 occupied / 150 virtual orbitals on that card), or the installed PySCF's update_amps is not the one the division was verified against (PySCF 2.8.0 to 2.15.1), PySCF's update_amps runs beside the GPU ladder, also with a warning. AO-direct and out-of-core-only cases fall back. device='cpu' is PySCF's implementation. |
| Coupled cluster | (T) correction, CCSD density matrices | **CPU fallback** | cpu | strict | no | PySCF's CPU code, called through the HyperQC CCSD object; results validated against stock PySCF. |
| Coupled cluster | UCCSD, GCCSD, complex RCCSD | **CPU fallback** | cpu | strict | no | No HyperQC kernel. |
| Coupled cluster | EOM-CCSD (IP, EA, EE, SF) | **CPU fallback** | cpu | strict | no |  |
| Excited states | TDHF, TDA, TDDFT | **CPU fallback** | cpu | strict | no | GPU4PySCF has TDDFT; delegation is not wired up. |
| Multireference | CASCI, CASSCF, NEVPT2 | **CPU fallback** | cpu | strict | no |  |
| Configuration interaction | CISD, FCI, selected CI | **CPU fallback** | cpu | strict | no |  |
| Green's function methods | ADC(2), ADC(3), GW, RPA | **CPU fallback** | cpu | strict | no |  |
| Properties | Nuclear gradients, Hessians, NMR and other response properties | **CPU fallback** | cpu | strict | no | GPU4PySCF has gradients and Hessians for SCF; delegation is not wired up. |
| Periodic systems | All pyscf.pbc methods | **CPU fallback** | cpu | strict | no | Periodic SCF objects are not delegated. |

## Runtime components

| Component | Status | Notes |
|---|---|---|
| hyperqc.backend.einsum / contract | **Fully accelerated** | Pairwise contractions as GEMM on CPU, GPU or split across both; tiled to the VRAM budget; cuTENSOR for non-GEMM patterns. tests/test_contractions.py, tests/test_dispatcher.py |
| Hierarchical memory (VRAM, RAM, pinned, disk) | **Fully accelerated** | Budgets, reservations, tiled tensors, device tile cache with eviction, memory-mapped out-of-core tensors. tests/test_memory.py |
| Calibrated cost model and CPU+GPU work sharing | **Fully accelerated** | tests/test_scheduler.py; used by the tensor backend and DF-MP2. |
| General task-dependency-graph executor | **Unsupported** | Not implemented. The two-device work queue covers the kernels that exist; a general graph executor is on the roadmap. |
| Accelerated eigensolvers, FFT, sparse kernels | **Unsupported** | Not implemented; dense eigenproblems run on SciPy or, inside delegated SCF, on GPU4PySCF's cuSOLVER path. |
| Native Windows (no WSL) | **Implemented but untested** | Pure-Python package with no POSIX-only calls on the CPU path, but the test suite has only been run under WSL2. GPU4PySCF has no Windows wheel. |

## Summary

Fully accelerated: 1, CPU fallback: 12, GPU4PySCF delegated: 3, Implemented but untested: 2, Partially accelerated: 1 (method rows).

HyperQC does not accelerate all of PySCF. One correlated method has its own kernels; mean-field methods are delegated; everything else is PySCF.
