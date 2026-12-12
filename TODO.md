# TODO

Concrete, small-to-medium items. Larger directions are in `ROADMAP.md`.

## Correctness and robustness
- [ ] Run the test suite on native Windows (CPU and CuPy paths) and on a CPU-only Linux machine.
- [ ] Test the SCF wrapper for UKS, ROHF and X2C objects, or mark them as fallback.
- [ ] CCSD: handle a device failure in the middle of an iteration when the ladder runs
      concurrently (today the float64 path falls back to PySCF per call; the float32 path
      switches to float64).
- [ ] Spot-check the remaining literature entries that were catalogued from bibliographic
      records only (`research/references/README.md`).

## Performance
- [ ] Cache the hardware profile on disk (keyed by stable hardware facts, with an expiry), and
      break down the 0.8 s that a job routed to PySCF still costs in a fresh process (D-074).
- [x] CCSD: tell the user when PySCF's remaining `max_memory` (after the GPU runtime's
      resident memory) leaves only small blocks (`HyperQCPerformanceWarning`,
      `hyperqc_info["memory"]`). Not planned: raising `max_memory` on the user's behalf.
- [ ] CCSD: the resident memory of the GPU runtime (about 0.7 GB) is what pushes PySCF's
      blocks down at a tight `max_memory`; check whether loading fewer CUDA libraries
      (cuSOLVER, cuSPARSE and cuTENSOR are not needed by the ladder) lowers it.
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
