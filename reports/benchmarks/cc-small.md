# Benchmark suite `cc-small`

Frozen-core closed-shell CCSD and DF-CCSD on two small molecules (same protocol as 'cc'; GPU4PySCF's CCSD is covered there).

- Generated 2026-12-12 16:25 from 12 case records (0 failed); measured 2026-12-12.
- Hardware: AMD Ryzen 5 7235HS (4 cores / 8 threads), 7.6 GiB RAM visible to the OS, NVIDIA GeForce RTX 3050 6GB Laptop GPU (6 GiB VRAM), Linux (Ubuntu 24.04.4 LTS) under WSL2.
- Software: python 3.12.3, numpy 2.5.5, scipy 1.18.1, pyscf 2.15.1, cupy-cuda12x 14.2.0, gpu4pyscf-cuda12x 1.9.3, cutensor-cu12 2.9.0, hyperqc 0.1.0.dev0.
- HyperQC commit: `1bd908e1519c`.
- Protocol: one process per case, cases strictly sequential; one cold run, then 3 warm runs with a fresh method object each; times are wall-clock seconds. Speed-ups are ratios of warm medians (>1: faster than the reference).
- CCSD: the whole coupled-cluster step is timed (integral transformation and iterations to PySCF's default thresholds, conv_tol 1e-7 Eh and 1e-5 on the amplitudes) on a converged RHF reference; frozen core. GPU4PySCF's CCSD is integral-direct on the GPU and exists for conventional integrals only. For conventional CCSD the CPU engines start with the AO integrals in memory whenever PySCF would have kept them after the SCF (it then transforms them in core), as in a script that runs SCF and CCSD in one process.
- PySCF `max_memory`: 3000 MB (the same for every engine of a case).
- Machine state: 12 of 12 cases ran entirely on mains power without a suspend.
- CPU speed probe taken before and after every case (all hardware threads; lower of the two): median 370, range 317 to 494 million evaluations per second.
- GPU speed probe before every case (float32 GEMM, separate process): median 4603, range 4457 to 4828 GFLOP/s.
- GPU speed probe before every case (float64 GEMM, separate process): median 122, range 121 to 132 GFLOP/s.
- 1-minute load average when the cases started: median 5.29, maximum 7.88. Cases follow each other directly, so this mostly reflects the case that had just ended, not foreign load. Expect run-to-run scatter of several percent on a laptop, more for sub-second cases; min and max are listed for that reason.

![ccsd: warm wall time per engine](cc-small_ccsd_times.png)

![ccsd: speed-up against problem size](cc-small_ccsd_speedup.png)

![df-ccsd: warm wall time per engine](cc-small_df-ccsd_times.png)

![df-ccsd: speed-up against problem size](cc-small_df-ccsd_speedup.png)

## CCSD: speed-up summary

| system | basis | N_ao | auto vs best PySCF |
|---|---|---:|---:|
| water | cc-pvqz | 115 | 1.78x |
| alkane4 | cc-pvdz | 106 | 1.29x |
| **geometric mean** | | | **1.52x** |

## CCSD: all measurements

### water / cc-pvqz (N_ao = 115)

| engine | cold s | warm median s | min | max | vs best PySCF | vs best GPU4PySCF | ΔE vs PySCF (Eh) | peak RSS GiB | peak VRAM GiB | what ran |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| PySCF (AVX2 BLAS kernels), 10 iterations | 7.53 | 8.996 | 7.218 | 9.102 | 0.77x | – | +0.0e+00 | 0.99 | 0.92 |  |
| PySCF (tuned: AVX2 kernels, 1 BLAS thread), 10 iterations | 6.10 | 6.950 | 6.508 | 7.173 | 1.00x | – | +0.0e+00 | 0.96 | 0.92 |  |
| HyperQC auto, 10 iterations | 5.60 | 3.902 | 3.751 | 4.222 | 1.78x | – | +0.0e+00 | 1.36 | 1.90 | ladder on GPU (float64: packed-symmetric); other terms concurrently on CPU; 10 float64 evaluations, 0.5 s |

### alkane4 / cc-pvdz (N_ao = 106)

| engine | cold s | warm median s | min | max | vs best PySCF | vs best GPU4PySCF | ΔE vs PySCF (Eh) | peak RSS GiB | peak VRAM GiB | what ran |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| PySCF (AVX2 BLAS kernels), 10 iterations | 13.15 | 12.898 | 12.725 | 13.177 | 0.93x | – | +0.0e+00 | 0.85 | 0.92 |  |
| PySCF (tuned: AVX2 kernels, 1 BLAS thread), 10 iterations | 12.22 | 12.028 | 11.939 | 12.032 | 1.00x | – | +0.0e+00 | 0.83 | 0.92 |  |
| HyperQC auto, 10 iterations | 12.14 | 9.314 | 9.233 | 9.762 | 1.29x | – | +0.0e+00 | 1.21 | 1.43 | ladder on GPU (float64: packed-symmetric); other terms concurrently on CPU; 10 float64 evaluations, 1.0 s |

## DF-CCSD: speed-up summary

| system | basis | N_ao | auto vs best PySCF |
|---|---|---:|---:|
| water | cc-pvqz | 115 | 5.74x |
| alkane4 | cc-pvdz | 106 | 7.02x |
| **geometric mean** | | | **6.35x** |

## DF-CCSD: all measurements

### water / cc-pvqz (N_ao = 115, active occupied = 4, virtual = 110, N_aux = 242)

| engine | cold s | warm median s | min | max | vs best PySCF | vs best GPU4PySCF | ΔE vs PySCF (Eh) | peak RSS GiB | peak VRAM GiB | what ran |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| PySCF (AVX2 BLAS kernels), 10 iterations | 16.20 | 16.019 | 15.904 | 16.086 | 0.94x | – | +0.0e+00 | 0.38 | 0.92 |  |
| PySCF (tuned: AVX2 kernels, 1 BLAS thread), 10 iterations | 15.13 | 15.023 | 14.588 | 15.173 | 1.00x | – | +0.0e+00 | 0.38 | 0.92 |  |
| HyperQC auto, 10 iterations | 4.44 | 2.618 | 2.588 | 2.837 | 5.74x | – | +0.0e+00 | 0.75 | 1.86 | ladder on GPU (float64: packed-symmetric); other terms concurrently on CPU; 10 float64 evaluations, 0.4 s |

### alkane4 / cc-pvdz (N_ao = 106, active occupied = 13, virtual = 89, N_aux = 364)

| engine | cold s | warm median s | min | max | vs best PySCF | vs best GPU4PySCF | ΔE vs PySCF (Eh) | peak RSS GiB | peak VRAM GiB | what ran |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| PySCF (AVX2 BLAS kernels), 10 iterations | 61.35 | 65.093 | 64.008 | 71.413 | 0.98x | – | +0.0e+00 | 0.67 | 0.95 |  |
| PySCF (tuned: AVX2 kernels, 1 BLAS thread), 10 iterations | 62.87 | 63.698 | 63.246 | 64.620 | 1.00x | – | +0.0e+00 | 0.64 | 0.95 |  |
| HyperQC auto, 10 iterations | 10.43 | 9.072 | 8.849 | 9.096 | 7.02x | – | +0.0e+00 | 1.00 | 1.42 | ladder on GPU (float64: packed-symmetric); other terms concurrently on CPU; 10 float64 evaluations, 1.0 s |

## Accuracy

| engine | cases | max \|ΔE\| vs PySCF (Eh) |
|---|---:|---:|
| PySCF (AVX2 BLAS kernels) | 4 | 0.0e+00 |
| PySCF (tuned: AVX2 kernels, 1 BLAS thread) | 4 | 0.0e+00 |
| HyperQC auto | 4 | 0.0e+00 |

Peak VRAM is read from the device (all processes), so it includes whatever the desktop session had allocated; peak RSS is this process' resident set.
