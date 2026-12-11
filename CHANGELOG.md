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
