# TODO

Concrete, small-to-medium items. Larger directions are in `ROADMAP.md`.

## Correctness and robustness
- [ ] Run the test suite on native Windows (CPU and CuPy paths) and on a CPU-only Linux machine.
- [ ] Test the SCF wrapper for UKS, ROHF and X2C objects, or mark them as fallback.
- [ ] CCSD: handle a device failure in the middle of an iteration when the ladder runs
      concurrently (today the float64 path falls back to PySCF per call; the float32 path
      switches to float64).
- [x] Run the tests with other PySCF releases: 2.8.0 to 2.15.1 share the digest of D-082;
      PySCF 2.10 or later is required (D-085). Repeat for each new release.
- [ ] Run the test suite with Python 3.10 and 3.11.
- [ ] Literature catalogued without its full text: OpenAlex lists open copies for four of the
      eleven entries; two of them have been read (2026-12-13). The open copies of
      `augonnet2011_starpu` (HAL) and `pokhilko2018_single-precision-cc` (ChemRxiv) refuse
      scripted requests and need a browser; the other seven are paywalled without an open
      copy and stay at abstract or bibliographic record.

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
- [ ] CCSD: move the small terms of the CPU share (`o^2 v^3` and `o^4 v^2` contractions,
      about 1.8 s of 4.3 s per iteration for naphthalene) to the device where it has time
      left (D-080).
- [ ] CCSD: a blocked device plan for the `(ov|vv)` terms and the `wVooV` chain when their
      integrals do not fit in VRAM next to the ladder (today: PySCF's `update_amps` beside
      the GPU ladder, with a warning). On the 6 GB card that is everything beyond about 26
      occupied and 150 virtual orbitals.
- [ ] CCSD, `balanced`: the float32 ladder integrals and the GPU terms on the card, with the
      float64 references on the CPU, would hold 879 MiB less VRAM for naphthalene than
      float64 ladder integrals and the terms (D-081; not tried, and without a gain while the
      CPU part limits the iteration).
- [ ] CCSD: the split update holds two more arrays of the size of `t2` on the host per
      iteration than PySCF's loop; at a tight `max_memory` that is block size (D-080).
- [ ] Use the pair symmetry `(ac|bd) = (bd|ac)` in the CCSD block plan (halves the assembly).
- [ ] Measure the BLAS thread rule above 1000 basis functions.
- [x] Locate the CCSD routing break-even: measured on seven molecules, separate thresholds
      for conventional and density-fitted integrals (D-079).
- [ ] CCSD routing does not ask whether CUDA is already running in the process; when it is,
      the GPU ladder also pays for smaller conventional jobs (D-079). Measure a conventional
      system between the estimates 0.083 s and 0.26 s to check the 0.17 s threshold.
- [ ] `device="cpu"` CCSD keeps PySCF's thread configuration. One BLAS thread is faster for
      conventional integrals at every size measured and slower for density-fitted ones at
      benzene size (D-079); a rule per integral kind and size is not implemented.
- [ ] Batch the DF-MP2 float64 verification on the GPU for systems with many occupied pairs.
- [ ] Find out why PySCF's DF-CCSD step is so much slower than its conventional one for
      butane (64 s against 12 s) and butadiene (44 s against 5 s) than for benzene (32.5 s
      against 18.5 s);
      HyperQC's DF-CCSD gain is the size of that difference.

## Benchmarks
- [ ] GPU4PySCF's CCSD energy for naphthalene/cc-pVDZ is 1.5e-4 Eh below PySCF's after the
      same eleven iterations, with and without cuTENSOR; water and benzene agree to 6e-13 Eh.
      Not investigated.
- [ ] A benchmark that forces the out-of-core DF-MP2 path: in `mp2-memory` the fitted tensor
      (0.18 GiB) fits under the smallest RAM limit (0.25 GiB).
- [ ] Repeat the three CCSD suites in one pass at one commit with the host-load gate
      (D-083, D-084); the documented CCSD rows mix times of day.
- [ ] More than one warm run for the naphthalene CCSD cases, and a second look at the cases
      whose CPU probe was low (the reports name them).

## Tooling and documentation
- [ ] Execute the CI workflow once and fix what it finds.
- [ ] Interactive (HTML) benchmark report with hover values; today: Markdown, CSV, JSON, PNG.
- [ ] `hyperqc benchmark --suite` as a front end to `benchmarks/run_suite.py`.
- [ ] API reference generated from the docstrings.
