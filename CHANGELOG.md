# Changelog

## 0.1.0.dev0 (unreleased)

First development snapshot. Nothing has been published.

### Added
- Hardware discovery, calibration and capability budgets; `hyperqc doctor | hardware |
  calibrate | validate | benchmark | report | compatibility`.
- Tensor backend with CPU, GPU and split execution, VRAM-aware tiling and CPU fallback.
- Memory manager with budgets per tier, tiled tensors (VRAM / RAM / disk), pinned transfers,
  LRU device cache.
- Closed-shell DF-MP2 on HyperQC kernels: streamed integral transformation and metric fit,
  pair-block energies on GPU, CPU or both, `balanced` float32 mode with float64 verification.
- Closed-shell CCSD and DF-CCSD with the particle-particle ladder on the GPU, concurrent with
  PySCF's remaining terms; float32 increment scheme with float64 references.
- SCF wrapper: delegation to GPU4PySCF above measured sizes, corrected thread configuration
  for PySCF below them.
- Compatibility matrix (Python, JSON, Markdown), precision policies, fallback warnings.
- Benchmark worker, suites and report generator; research index, literature review and
  decision log.
- Benchmarks record the machine state (power source, suspends, CPU and GPU speed probes),
  wait for mains power, and run GPU4PySCF both as installed and with cuTENSOR loaded.
- `HyperQCPerformanceWarning` when `max_memory` leaves PySCF only small blocks next to the
  GPU runtime in an accelerated CCSD; `tuning['ovl_stream_block_bytes']`,
  `tuning['ccsd_blas_threads']`.

### Changed
- CCSD: an amplitude update is divided by term between GPU and CPU. The `(ov|vv)` terms and
  one of the two chains of the `(vo|ov)` loop run on the GPU next to the ladder
  (`kernels/ccsd_terms.py`), the other chain and the small terms on the CPU at the same time
  (`adapters/cc_cpu.py`, adapted from PySCF's `update_amps`). `tuning['ccsd_terms_gpu']`,
  `tuning['ccsd_terms_batch_bytes']`, `hyperqc_info['terms']`,
  `hyperqc_info['memory']['min_block_term']` (D-080). When the integrals of these terms do
  not fit in VRAM, PySCF's `update_amps` runs beside the GPU ladder as before, with a
  warning.
- CCSD, `precision="balanced"`: when the GPU terms of the update do not fit next to the
  ladder integrals in both precisions, the float32 copy is freed and the ladder runs in
  float64 (D-081). Before, those terms fell back to PySCF and the mode took about twice as
  long as `strict` for naphthalene/cc-pVDZ.
- CCSD: the divided amplitude update is used only with a PySCF whose `update_amps` and
  `_add_ovvv_` are the ones it was compared with (source digest; PySCF 2.15.1). Any other
  release keeps PySCF's `update_amps` beside the GPU ladder, with a warning, until
  `tests/test_ccsd_terms.py` has been run with it (`tuning['ccsd_terms_unverified_pyscf']`
  overrides; D-082).
- Hardware discovery closes the `/sys` files it reads (no `ResourceWarning`).
- PySCF 2.10 or later is required (was 2.8): the DF-MP2 adapter builds on
  `pyscf.mp.dfmp2.DFRMP2`, which older releases do not have. With an older PySCF,
  `accelerate()` returns a DF-MP2 object unchanged with a warning; before, the failed import
  broke it for every method (D-085).
- Benchmarks: `scripts/host_load.ps1` and `run_suite.py --host-load`. Under WSL2 the runner
  waits until other Windows programs leave the machine alone, records their load with every
  case and measures a case again when they did not; the report marks a case above the limit
  as not comparable (D-084).
- CCSD: a step whose route HyperQC chooses runs with one NumPy/SciPy BLAS thread
  (`tuning['ccsd_blas_threads']`, default 1), and the routing thresholds are measured: DF-CCSD
  uses the GPU ladder from about water/cc-pVTZ size (`tuning['ccsd_df_upstream_below_s']`),
  conventional CCSD from about water/cc-pVQZ size (`tuning['ccsd_upstream_below_s']`, now
  0.17). Measured on small molecules: DF-CCSD 3 to 10 times faster than before, conventional
  CCSD 1.2 to 2.6 times (`DECISIONS.md`, D-079). The thread limit is lifted for the rest of
  a calculation when `max_memory` squeezes PySCF's blocks.
- The first accelerated call of a process is about 2.5 s shorter (integral-stream blocks
  capped at 64 MiB; calibration key without a CUDA context; compiler lookup only for the
  full hardware report). Jobs that `device="auto"` routes to PySCF no longer import CuPy or
  GPU4PySCF.
