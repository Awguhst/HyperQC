# TODO

Concrete, small-to-medium items. Larger directions are in `ROADMAP.md`.

## In progress (2026-12-11)
- [ ] Local branch `startup-cost` (on top of `3891414`, not merged): integral-stream blocks
      capped at 64 MiB, calibration key computed without a CUDA context, compiler lookup only
      in the full hardware report, an optional BLAS-thread limit for offloaded CCSD iterations
      (`tuning['ccsd_blas_threads']`, off), and a `cc` suite with three warm runs for the
      small systems. Its tests pass. It waits for old-against-new measurements on mains
      power; after a merge the HyperQC engines of every suite must be measured again.

## Correctness and robustness
- [ ] Run the test suite on native Windows (CPU and CuPy paths) and on a CPU-only Linux machine.
- [ ] Test the SCF wrapper for UKS, ROHF and X2C objects, or mark them as fallback.
- [ ] CCSD: handle a device failure in the middle of an iteration when the ladder runs
      concurrently (today the float64 path falls back to PySCF per call; the float32 path
      switches to float64).
- [ ] Spot-check the remaining literature entries that were catalogued from bibliographic
      records only (`research/references/README.md`).

## Performance
- [ ] Cache the hardware profile on disk (keyed by stable hardware facts, with an expiry).
- [ ] CCSD: tell the user when PySCF's remaining `max_memory` (after the GPU runtime's
      resident memory) forces minimum-size blocks; consider an opt-in compensation.
- [ ] Pinned staging buffers for the CCSD ladder's `tau` and `H` copies (about 0.1 s per
      float32 call is transfer and host arithmetic).
- [ ] Use the pair symmetry `(ac|bd) = (bd|ac)` in the CCSD block plan (halves the assembly).
- [ ] Measure the BLAS thread rule above 1000 basis functions.
- [ ] Locate the CCSD routing break-even (`tuning['ccsd_upstream_below_s']`) by a scan.
- [ ] Batch the DF-MP2 float64 verification on the GPU for systems with many occupied pairs.

## Tooling and documentation
- [ ] Execute the CI workflow once and fix what it finds.
- [ ] Interactive (HTML) benchmark report with hover values; today: Markdown, CSV, JSON, PNG.
- [ ] `hyperqc benchmark --suite` as a front end to `benchmarks/run_suite.py`.
- [ ] API reference generated from the docstrings.
