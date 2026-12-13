# Benchmark suite `mp2-memory`

DF-MP2 with artificially small VRAM / RAM budgets (tiled and out-of-core execution) against the unconstrained run.

- Generated 2026-12-12 14:12 from 5 case records (0 failed); measured 2026-12-12.
- Hardware: AMD Ryzen 5 7235HS (4 cores / 8 threads), 7.6 GiB RAM visible to the OS, NVIDIA GeForce RTX 3050 6GB Laptop GPU (6 GiB VRAM), Linux (Ubuntu 24.04.4 LTS) under WSL2.
- Software: python 3.12.3, numpy 2.5.5, scipy 1.18.1, pyscf 2.15.1, cupy-cuda12x 14.2.0, gpu4pyscf-cuda12x 1.9.3, cutensor-cu12 2.9.0, hyperqc 0.1.0.dev0.
- HyperQC commit: `b8d844864482`.
- Protocol: one process per case, cases strictly sequential; one cold run, then 2 warm runs with a fresh method object each; times are wall-clock seconds. Speed-ups are ratios of warm medians (>1: faster than the reference).
- DF-MP2: only the correlation step is timed (three-centre integrals, transformation, fit, pair energies; no amplitudes stored) on a converged DF-RHF reference computed beforehand with PySCF; identical RI basis and frozen core for every engine.
- PySCF `max_memory`: 3000 MB (the same for every engine of a case).
- Machine state: 5 of 5 cases ran entirely on mains power without a suspend.
- CPU speed probe taken before and after every case (all hardware threads; lower of the two): median 389, range 385 to 468 million evaluations per second.
- GPU speed probe before every case (float32 GEMM, separate process): median 4588, range 4537 to 4730 GFLOP/s.
- GPU speed probe before every case (float64 GEMM, separate process): median 125, range 124 to 126 GFLOP/s.
- 1-minute load average when the cases started: median 2.27, maximum 2.45. Cases follow each other directly, so this mostly reflects the case that had just ended, not foreign load. Expect run-to-run scatter of several percent on a laptop, more for sub-second cases; min and max are listed for that reason.

![df-mp2: warm wall time per engine](mp2-memory_df-mp2_times.png)

## DF-MP2: speed-up summary

| system | basis | N_ao | auto vs PySCF as installed | auto vs best PySCF | auto vs GPU4PySCF as installed | auto vs best GPU4PySCF | balanced vs best GPU4PySCF | balanced vs GPU4PySCF FP32 | best GPU4PySCF vs best PySCF |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| anthracene | cc-pvtz | 560 | – | – | – | – | – | – | – |
| **geometric mean** | | | – | – | – | – | – | – | – |

HyperQC *auto* computes in float64 throughout (precision `strict`); *balanced* runs the pair GEMMs in float32 and verifies a sample of pairs in float64 before accepting the result.

## DF-MP2: all measurements

### anthracene / cc-pvtz (N_ao = 560, active occupied = 33, virtual = 513, N_aux = 1434)

| engine | cold s | warm median s | min | max | vs best PySCF | vs best GPU4PySCF | ΔE vs PySCF (Eh) | peak RSS GiB | peak VRAM GiB | what ran |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| HyperQC cpu [RAM 0.25 GiB] | 9.78 | 8.206 | 8.177 | 8.236 | – | – | – | 0.83 | 1.03 | pairs: cpu; B in ram |
| HyperQC auto | 6.06 | 3.806 | 3.755 | 3.857 | – | – | – | 0.98 | 2.03 | pairs: hybrid (CPU 46 % / GPU 54 %); float64; B in vram |
| HyperQC auto [VRAM 0.25 GiB] | 6.61 | 4.552 | 4.551 | 4.553 | – | – | – | 0.92 | 1.83 | pairs: hybrid (CPU 43 % / GPU 57 %); float64; B in ram; 2 tile evictions |
| HyperQC auto [VRAM 0.25 GiB, RAM 0.25 GiB] | 6.61 | 4.793 | 4.744 | 4.842 | – | – | – | 0.92 | 1.79 | pairs: hybrid (CPU 40 % / GPU 60 %); float64; B in ram; 2 tile evictions |
| HyperQC auto [VRAM 0.5 GiB] | 6.46 | 4.326 | 4.288 | 4.363 | – | – | – | 0.98 | 2.23 | pairs: hybrid (CPU 46 % / GPU 54 %); float64; B in ram |

## Accuracy

| engine | cases | max \|ΔE\| vs PySCF (Eh) |
|---|---:|---:|

Peak VRAM is read from the device (all processes), so it includes whatever the desktop session had allocated; peak RSS is this process' resident set.
