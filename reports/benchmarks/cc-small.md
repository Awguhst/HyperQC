# Benchmark suite `cc-small`

Frozen-core closed-shell CCSD and DF-CCSD on two small molecules (same protocol as 'cc'; GPU4PySCF's CCSD is covered there).

- Generated 2026-12-12 22:28 from 12 case records (0 failed); measured 2026-12-12.
- Hardware: AMD Ryzen 5 7235HS (4 cores / 8 threads), 7.6 GiB RAM visible to the OS, NVIDIA GeForce RTX 3050 6GB Laptop GPU (6 GiB VRAM), Linux (Ubuntu 24.04.4 LTS) under WSL2.
- Software: python 3.12.3, numpy 2.5.5, scipy 1.18.1, pyscf 2.15.1, cupy-cuda12x 14.2.0, gpu4pyscf-cuda12x 1.9.3, cutensor-cu12 2.9.0, hyperqc 0.1.0.dev0.
- HyperQC commits: `1bd908e1519c` (8 cases), `0fb3bf35f80f` (4 cases). The suite was not measured at a single commit; see `BENCHMARK_RESULTS.md` for what changed between them.
- Protocol: one process per case, cases strictly sequential; one cold run, then 3 warm runs with a fresh method object each; times are wall-clock seconds. Speed-ups are ratios of warm medians (>1: faster than the reference).
- CCSD: the whole coupled-cluster step is timed (integral transformation and iterations to PySCF's default thresholds, conv_tol 1e-7 Eh and 1e-5 on the amplitudes) on a converged RHF reference; frozen core. GPU4PySCF's CCSD is integral-direct on the GPU and exists for conventional integrals only. For conventional CCSD the CPU engines start with the AO integrals in memory whenever PySCF would have kept them after the SCF (it then transforms them in core), as in a script that runs SCF and CCSD in one process.
- PySCF `max_memory`: 3000 MB (the same for every engine of a case).
- Machine state: 12 of 12 cases ran entirely on mains power without a suspend.
- CPU speed probe taken before and after every case (all hardware threads; lower of the two): median 370, range 317 to 494 million evaluations per second.
- GPU speed probe before every case (float32 GEMM, separate process): median 4638, range 4565 to 5145 GFLOP/s.
- GPU speed probe before every case (float64 GEMM, separate process): median 126, range 121 to 139 GFLOP/s.
- 1-minute load average when the cases started: median 4.30, maximum 7.88. Cases follow each other directly, so this mostly reflects the case that had just ended, not foreign load. Expect run-to-run scatter of several percent on a laptop, more for sub-second cases; min and max are listed for that reason.

![ccsd: warm wall time per engine](cc-small_ccsd_times.png)

![ccsd: speed-up against problem size](cc-small_ccsd_speedup.png)

![df-ccsd: warm wall time per engine](cc-small_df-ccsd_times.png)

![df-ccsd: speed-up against problem size](cc-small_df-ccsd_speedup.png)

## CCSD: speed-up summary

| system | basis | N_ao | auto vs best PySCF |
|---|---|---:|---:|
| water | cc-pvqz | 115 | 2.27x |
| alkane4 | cc-pvdz | 106 | 2.26x |
| **geometric mean** | | | **2.26x** |

## CCSD: all measurements

### water / cc-pvqz (N_ao = 115)

| engine | cold s | warm median s | min | max | vs best PySCF | vs best GPU4PySCF | ΔE vs PySCF (Eh) | peak RSS GiB | peak VRAM GiB | what ran |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| PySCF (AVX2 BLAS kernels), 10 iterations | 7.53 | 8.996 | 7.218 | 9.102 | 0.77x | – | +0.0e+00 | 0.99 | 0.92 |  |
| PySCF (tuned: AVX2 kernels, 1 BLAS thread), 10 iterations | 6.10 | 6.950 | 6.508 | 7.173 | 1.00x | – | +0.0e+00 | 0.96 | 0.92 |  |
| HyperQC auto, 10 iterations | 4.57 | 3.068 | 2.972 | 3.222 | 2.27x | – | +0.0e+00 | 1.38 | 2.16 | ladder on GPU (float64: packed-symmetric); (ov|vv) terms and one (vo|ov) chain on GPU (0.3 s); other terms concurrently on CPU; 10 float64 evaluations, 0.5 s |

### alkane4 / cc-pvdz (N_ao = 106)

| engine | cold s | warm median s | min | max | vs best PySCF | vs best GPU4PySCF | ΔE vs PySCF (Eh) | peak RSS GiB | peak VRAM GiB | what ran |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| PySCF (AVX2 BLAS kernels), 10 iterations | 13.15 | 12.898 | 12.725 | 13.177 | 0.93x | – | +0.0e+00 | 0.85 | 0.92 |  |
| PySCF (tuned: AVX2 kernels, 1 BLAS thread), 10 iterations | 12.22 | 12.028 | 11.939 | 12.032 | 1.00x | – | +0.0e+00 | 0.83 | 0.92 |  |
| HyperQC auto, 10 iterations | 7.34 | 5.320 | 5.092 | 5.428 | 2.26x | – | +0.0e+00 | 1.13 | 1.67 | ladder on GPU (float64: packed-symmetric); (ov|vv) terms and one (vo|ov) chain on GPU (1.3 s); other terms concurrently on CPU; 10 float64 evaluations, 0.6 s |

## DF-CCSD: speed-up summary

| system | basis | N_ao | auto vs best PySCF |
|---|---|---:|---:|
| water | cc-pvqz | 115 | 10.99x |
| alkane4 | cc-pvdz | 106 | 14.94x |
| **geometric mean** | | | **12.81x** |

## DF-CCSD: all measurements

### water / cc-pvqz (N_ao = 115, active occupied = 4, virtual = 110, N_aux = 242)

| engine | cold s | warm median s | min | max | vs best PySCF | vs best GPU4PySCF | ΔE vs PySCF (Eh) | peak RSS GiB | peak VRAM GiB | what ran |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| PySCF (AVX2 BLAS kernels), 10 iterations | 16.20 | 16.019 | 15.904 | 16.086 | 0.94x | – | +0.0e+00 | 0.38 | 0.92 |  |
| PySCF (tuned: AVX2 kernels, 1 BLAS thread), 10 iterations | 15.13 | 15.023 | 14.588 | 15.173 | 1.00x | – | +0.0e+00 | 0.38 | 0.92 |  |
| HyperQC auto, 10 iterations | 3.23 | 1.367 | 1.283 | 1.428 | 10.99x | – | +0.0e+00 | 0.68 | 2.10 | ladder on GPU (float64: packed-symmetric); (ov|vv) terms and one (vo|ov) chain on GPU (0.2 s); other terms concurrently on CPU; 10 float64 evaluations, 0.4 s |

### alkane4 / cc-pvdz (N_ao = 106, active occupied = 13, virtual = 89, N_aux = 364)

| engine | cold s | warm median s | min | max | vs best PySCF | vs best GPU4PySCF | ΔE vs PySCF (Eh) | peak RSS GiB | peak VRAM GiB | what ran |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| PySCF (AVX2 BLAS kernels), 10 iterations | 61.35 | 65.093 | 64.008 | 71.413 | 0.98x | – | +0.0e+00 | 0.67 | 0.95 |  |
| PySCF (tuned: AVX2 kernels, 1 BLAS thread), 10 iterations | 62.87 | 63.698 | 63.246 | 64.620 | 1.00x | – | +0.0e+00 | 0.64 | 0.95 |  |
| HyperQC auto, 10 iterations | 6.31 | 4.263 | 4.170 | 4.411 | 14.94x | – | +0.0e+00 | 0.87 | 1.66 | ladder on GPU (float64: packed-symmetric); (ov|vv) terms and one (vo|ov) chain on GPU (1.4 s); other terms concurrently on CPU; 10 float64 evaluations, 0.6 s |

## Accuracy

| engine | cases | max \|ΔE\| vs PySCF (Eh) |
|---|---:|---:|
| PySCF (AVX2 BLAS kernels) | 4 | 0.0e+00 |
| PySCF (tuned: AVX2 kernels, 1 BLAS thread) | 4 | 0.0e+00 |
| HyperQC auto | 4 | 0.0e+00 |

Peak VRAM is read from the device (all processes), so it includes whatever the desktop session had allocated; peak RSS is this process' resident set.
