# Research gaps and what has been measured since

`LITERATURE_REVIEW.md` ends with eight hypotheses that could be tested on the reference
machine (4-core Ryzen 5 7235HS, RTX 3050 Laptop 6 GB, WSL2). This file records what became of
each, then lists the questions that are still open. Measured numbers are from
`reports/calibration_wsl.json`, the benchmark reports in `reports/benchmarks/` and the decision
log (`DECISIONS.md`); nothing here is an estimate unless it says so.

## Status of the hypotheses

| # | Hypothesis | Status | Evidence |
|---|---|---|---|
| 1 | FP64 is device-neutral on this hardware: GPU-only at most ~1.5x over the CPU, CPU+GPU at most ~2x | **Supported** | Calibrated sustained FP64 GEMM: CPU 89.9 GFLOP/s, GPU 130.4 GFLOP/s (1.45x); the measured gain of running both over the faster one alone is 1.28x. DF-MP2 in the `mp2` suite: HyperQC's GPU-only mode is 1.48 to 1.68 times and its CPU+GPU mode 1.59 to 2.30 times as fast as its CPU-only mode, and GPU4PySCF in float64 is 0.65 to 1.22 times as fast as the best PySCF configuration. Where HyperQC gains more than these bounds in float64, the gain comes from doing less work (streamed fit, fused reduction, packed symmetric ladder), not from the device |
| 2 | FP32 correlation contractions with FP64 accumulation / clean-up reproduce FP64 energies | **Supported, with a stronger result for CC** | DF-MP2 `balanced`: deviations of 1e-9 to 5e-8 Eh with a sampled float64 bound attached to every result. CCSD `balanced`: float32 *increments* from a float64 reference reach the float64 answer to about 1e-12 Eh with one or two float64 ladder evaluations per calculation, instead of the "converge in FP32, then one FP64 iteration" recipe of [deprince2011_ccd-gpu] (D-062) |
| 3 | Adaptive-precision SCF reaches the FP64 energy without extra iterations | **Not tested** | SCF is delegated to GPU4PySCF (D-003); testing this needs new CUDA integral code |
| 4 | Emulated FP64 GEMM beats native FP64 on this card | **Not tested** | The documented workspace bound of the cuBLAS emulation exceeds 6 GB for the matrix sizes that matter here; no experiment was run |
| 5 | TF32 is usable only as a preconditioner precision | **Half-tested** | TF32's measured relative error (2.9e-4) rules it out for correlation energies (D-032). The SCF experiment was not run |
| 6 | Out-of-core work needs explicit tiles, not unified memory | **Supported** | Unified-memory oversubscription is unavailable under WSL2; the tiled tensor with pinned staging reaches 12.4 GiB/s host-to-device. The `mp2-memory` suite measures the cost of small VRAM and RAM budgets |
| 7 | Splitting work by suitability beats sharing one kernel across devices | **Supported for the two cases built** | DF-MP2 `balanced`: integrals and float64 verification on the CPU, float32 GEMMs on the GPU. CCSD: the ladder on the GPU, all other terms concurrently on the CPU (D-061). Sharing the *same* float64 kernel across both devices gave at most the 1.28x of hypothesis 1 |
| 8 | A calibrated per-call cost model beats the best static policy by more than 5 % | **Open** | Device choice is made per call and the measured crossovers (small-problem routing D-004, SCF delegation D-003, CCSD routing D-063) show that a static "always GPU" policy loses on small systems, but no contraction trace has been replayed against the best static policy |

## What turned out differently from the literature

- **Thread oversubscription dominates small SCF timings.** Stock PySCF runs NumPy's and SciPy's
  pthread OpenBLAS pools next to its own OpenMP pool; limiting the BLAS pools made DF-RHF up to
  an order of magnitude faster on a five-water cluster (D-064). No paper in the review mentions
  this, and it changes where the GPU crossover lies.
- **GPU4PySCF's CCSD is slower than PySCF's CPU CCSD on this card**: 0.03 to 0.77 times the
  speed of the best PySCF configuration on three systems, with cuTENSOR loaded or not (D-066).
  Its integral-direct ladder is float64 on a GPU whose float64 rate is close to the CPU's. The
  published GPU-CC speed-ups come from data-centre cards.
- **Driver memory behaviour matters more than GEMM speed in some regimes.** Under WSL2 an
  over-committed card does not report out-of-memory; it spills into shared system memory and
  becomes an order of magnitude slower. Cached-but-free pool blocks count towards that limit
  (found while measuring the CCSD ladder; the engine now returns them to the driver).

## Open questions

Ordered by expected benefit on this class of hardware.

1. **The CPU terms of CCSD.** After the ladder is offloaded, one DF-CCSD iteration of
   naphthalene/cc-pVDZ spends about 4 s in the `ovvv` terms and 5.7 s in the `voov` terms on the
   CPU while the GPU is busy for about 1.2 s. Moving the `ovvv` contractions to the GPU would
   roughly halve the iteration again. They are not GEMM-bound on the CPU (unpacking and
   transposition dominate), which is where a GPU helps even in float64.
2. **Hybrid three-centre integrals.** libcint is about 60 % of the float32-mode DF-MP2 time
   (D-043). GPU4PySCF's integral code is fast but only reachable through private interfaces.
3. **(T) on this hardware.** The triples correction is GEMM-bound with small matrices and
   tolerates float32 well according to the literature; nothing was built.
4. **Per-call selection against a static policy** (hypothesis 8), on a recorded trace.
5. **BLAS thread policy above ~1000 basis functions.** The single-BLAS-thread rule for SCF was
   measured up to vitamin C/def2-TZVPP (484 basis functions); the regime where threaded diagonalisation pays was not
   reached within the memory of the machine.
6. **Emulated FP64 and adaptive-precision SCF** (hypotheses 3 and 4).
7. **Open-shell methods.** UMP2 and UCCSD run on PySCF; the DF-MP2 kernel generalises to the
   three spin cases, the ladder engine to the same-spin and opposite-spin ladders.
8. **Other hardware.** Everything was measured on one laptop. The calibration makes the
   crossovers hardware-dependent by construction, but no second machine has confirmed that the
   decisions transfer; a card with fast FP64 would shift most of them.
9. **Native Windows.** HyperQC's own kernels have no Linux-only dependency, but the test suite
   has only been run under WSL2 (GPU4PySCF has no Windows wheel).
