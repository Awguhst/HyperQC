# Roadmap

Milestones follow the project brief. "Done" means implemented, tested against PySCF and
benchmarked on the reference machine; anything less is listed as partial with what is missing.

| Milestone | State | Notes |
|---|---|---|
| M1 Research and environment | Done | `research/`, isolated WSL2 environment, hardware profile, calibration |
| M2 Baselines | Done | Benchmark worker and suites for PySCF (three CPU configurations) and GPU4PySCF |
| M3 Mathematical backend | Partial | `einsum`/pairwise contraction and dense linear algebra with CPU, GPU and hybrid placement. No FFT, sparse or accelerated iterative eigensolvers |
| M4 Memory | Done for the kernels that exist | Budgets per tier, tiled tensors in VRAM/RAM/disk, pinned staging, LRU device cache, OOM fallback |
| M5 Heterogeneous execution | Partial | Shared two-device work queue, asynchronous integral pipeline, term-level CPU/GPU split. No general task graph |
| M6 HF / DFT / MP2 | Done for closed shell | DF-RMP2 on HyperQC kernels; RHF/UHF/RKS delegated to GPU4PySCF above measured sizes. UMP2 and gradients: PySCF |
| M7 CCSD / (T) | Partial | Closed-shell CCSD and DF-CCSD: ladder, `(ov|vv)` terms and one `(vo|ov)` chain on the GPU, the rest concurrently on the CPU. (T): PySCF |
| M8 Extended methods | Not started | EOM-CC, TDDFT, CASSCF, periodic: PySCF fallback with warning |
| M9 Advanced optimisation | Partial | Mixed precision with verification (MP2, CCSD ladder), streamed fit, online CPU-kernel selection. No autotuner module, no emulated FP64 |
| M10 Production readiness | Partial | CLI, tests, documentation, wheel builds locally. No CI run, no release, one test machine |

## Next steps, in order of expected benefit

1. **CCSD: what is left of an iteration.** The `ovvv` terms and one `voov` chain are on the
   GPU (D-080: one DF-CCSD iteration of naphthalene/cc-pVDZ went from about 11 s to about
   4.8 s; in the benchmarks DF-CCSD is 3.8 to 14.9 times faster than the best PySCF
   configuration on five systems and conventional CCSD 1.4 to 2.6 times on the four that are
   not left to PySCF). The CPU share
   (4.3 s) now limits large systems, the integral transformation is about half of a
   conventional CCSD step, and systems whose `(ov|vv)` integrals do not fit in VRAM next to
   the ladder keep the old division: on the 6 GB card everything beyond about 26 occupied
   and 150 virtual orbitals. Candidates, in this order: a blocked device plan (it decides
   whether larger systems gain at all), the small terms of the CPU share on the device, the
   integral transformation. Also: verify the division against other PySCF releases (D-082).
2. **Start-up cost.** A job that is routed to PySCF costs about 0.8 s more than PySCF alone in
   a fresh process; caching the hardware profile between processes should remove most of
   that. The first accelerated call costs about 2 s more than a warm one (CUDA context,
   cuBLAS, kernel compilation, page-locked buffers); a persistent kernel cache and smaller
   staging buffers are the candidates there (D-073, D-074).
3. **Derive the constant thresholds from the calibration** (SCF delegation, CCSD routing,
   BLAS thread rule) and confirm them on a second machine.
4. **Hybrid three-centre integrals** for DF-MP2 (CPU and GPU generating blocks concurrently).
5. **(T) with float32 GEMMs** and float64 accumulation.
6. **UMP2** on the existing pair-block kernel; **UCCSD ladders** on the existing engine.
7. **Replay a contraction trace** against static placement policies (hypothesis 8).
8. **Continuous integration** on a CPU-only runner; GPU tests on a self-hosted runner.
9. **Release engineering:** a second test machine, native Windows run, PyPI publication (only
   with the maintainer's explicit approval).
