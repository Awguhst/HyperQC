# Benchmark suite `scf`

- Generated 2026-12-12 08:27 from 42 case records (0 failed); measured 2026-12-12.
- Hardware: AMD Ryzen 5 7235HS (4 cores / 8 threads), 7.6 GiB RAM visible to the OS, NVIDIA GeForce RTX 3050 6GB Laptop GPU (6 GiB VRAM), Linux (Ubuntu 24.04.4 LTS) under WSL2.
- Software: python 3.12.3, numpy 2.5.5, scipy 1.18.1, pyscf 2.15.1, cupy-cuda12x 14.2.0, gpu4pyscf-cuda12x 1.9.3, cutensor-cu12 2.9.0, hyperqc 0.1.0.dev0.
- HyperQC commit: `77c48e3ab917`.
- Protocol: one process per case, cases strictly sequential; one cold run, then 2 warm runs with a fresh method object each; times are wall-clock seconds. Speed-ups are ratios of warm medians (>1: faster than the reference).
- PySCF `max_memory`: 3000 MB (the same for every engine of a case).
- GPU4PySCF contraction backend, recorded per case: cuTENSOR in 6 of 12 GPU4PySCF cases, `cupy.einsum` in 6. The *as installed* rows show what the pip wheels give on this machine: the loader does not find the cuTENSOR libraries, `import cupyx.cutensor` fails and GPU4PySCF falls back with a one-line warning. The other GPU4PySCF rows pre-load the libraries first (the same pre-load HyperQC does in its own processes), and ratios "vs best GPU4PySCF" use the faster of the two.
- Machine state: 42 of 42 cases ran entirely on mains power without a suspend.
- CPU speed probe taken before and after every case (all hardware threads; lower of the two): median 446, range 284 to 497 million evaluations per second; more than 15 % below the median for water/def2-tzvpp df-rks pyscf@tuned, water10/def2-tzvpp df-rhf hyperqc-auto (the machine was slower then: read those rows with care).
- GPU speed probe before every case (float32 GEMM, separate process): median 4758, range 4720 to 4974 GFLOP/s.
- GPU speed probe before every case (float64 GEMM, separate process): median 129, range 128 to 134 GFLOP/s.
- 1-minute load average when the cases started: median 3.88, maximum 9.80. Cases follow each other directly, so this mostly reflects the case that had just ended, not foreign load. Expect run-to-run scatter of several percent on a laptop, more for sub-second cases; min and max are listed for that reason.

![df-rhf: warm wall time per engine](scf_df-rhf_times.png)

![df-rhf: speed-up against problem size](scf_df-rhf_speedup.png)

![df-rks: warm wall time per engine](scf_df-rks_times.png)

## DF-RHF: speed-up summary

| system | basis | N_ao | auto vs PySCF as installed | auto vs best PySCF | auto vs GPU4PySCF as installed | auto vs best GPU4PySCF | cpu vs PySCF as installed | best GPU4PySCF vs best PySCF |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| water | def2-tzvpp | 59 | 2.12x | 0.97x | 6.94x | 5.77x | 1.63x | 0.17x |
| water5 | def2-svp | 120 | 8.99x | 0.98x | 1.46x | 1.37x | 8.93x | 0.71x |
| benzene | def2-tzvpp | 270 | 3.89x | 1.08x | 1.13x | 0.95x | 3.49x | 1.13x |
| vitamin_c | def2-tzvpp | 484 | 2.33x | 1.64x | 1.39x | 1.01x | 1.45x | 1.62x |
| water10 | def2-tzvpp | 590 | 2.41x | 1.67x | 1.34x | 0.99x | 1.45x | 1.69x |
| **geometric mean** | | | **3.34x** | **1.23x** | **1.84x** | **1.50x** | **2.54x** | **0.82x** |


## DF-RHF: all measurements

### water / def2-tzvpp (N_ao = 59)

| engine | cold s | warm median s | min | max | vs best PySCF | vs best GPU4PySCF | ΔE vs PySCF (Eh) | peak RSS GiB | peak VRAM GiB | what ran |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| PySCF (as installed) | 0.37 | 0.181 | 0.163 | 0.198 | 0.46x | 2.73x | +2.0e-13 | 0.13 | 0.60 |  |
| PySCF (AVX2 BLAS kernels) | 0.31 | 0.170 | 0.166 | 0.175 | 0.48x | 2.89x | +0.0e+00 | 0.13 | 0.60 |  |
| PySCF (tuned: AVX2 kernels, 1 BLAS thread) | 0.30 | 0.082 | 0.080 | 0.085 | 1.00x | 5.98x | +1.6e-13 | 0.13 | 0.60 |  |
| GPU4PySCF (as installed) | 2.46 | 0.593 | 0.524 | 0.662 | 0.14x | 0.83x | +1.1e-12 | 0.76 | 0.87 | contractions: cupy.einsum |
| GPU4PySCF (cuTENSOR loaded) | 3.09 | 0.493 | 0.472 | 0.514 | 0.17x | 1.00x | +1.1e-12 | 1.42 | 0.98 | contractions: cutensor |
| HyperQC cpu | 0.78 | 0.111 | 0.108 | 0.114 | 0.74x | 4.44x | +1.1e-13 | 0.13 | 0.60 | ran on pyscf: device='cpu' |
| HyperQC auto | 1.83 | 0.085 | 0.084 | 0.086 | 0.97x | 5.77x | +1.4e-13 | 0.52 | 0.68 | ran on pyscf: 59 basis functions < measured GPU crossover for HF (200) |

### water5 / def2-svp (N_ao = 120)

| engine | cold s | warm median s | min | max | vs best PySCF | vs best GPU4PySCF | ΔE vs PySCF (Eh) | peak RSS GiB | peak VRAM GiB | what ran |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| PySCF (as installed) | 4.85 | 4.512 | 4.355 | 4.670 | 0.11x | 0.15x | +0.0e+00 | 0.19 | 0.60 |  |
| PySCF (AVX2 BLAS kernels) | 4.45 | 4.607 | 4.596 | 4.617 | 0.11x | 0.15x | +0.0e+00 | 0.19 | 0.60 |  |
| PySCF (tuned: AVX2 kernels, 1 BLAS thread) | 0.63 | 0.490 | 0.404 | 0.575 | 1.00x | 1.40x | -2.3e-13 | 0.18 | 0.60 |  |
| GPU4PySCF (as installed) | 2.46 | 0.733 | 0.697 | 0.769 | 0.67x | 0.94x | +3.3e-11 | 0.75 | 0.98 | contractions: cupy.einsum |
| GPU4PySCF (cuTENSOR loaded) | 3.26 | 0.687 | 0.653 | 0.722 | 0.71x | 1.00x | +3.3e-11 | 1.42 | 1.07 | contractions: cutensor |
| HyperQC cpu | 1.27 | 0.505 | 0.492 | 0.518 | 0.97x | 1.36x | -2.3e-13 | 0.18 | 0.60 | ran on pyscf: device='cpu' |
| HyperQC auto | 2.21 | 0.502 | 0.484 | 0.520 | 0.98x | 1.37x | -1.1e-12 | 0.57 | 0.68 | ran on pyscf: 120 basis functions < measured GPU crossover for HF (200) |

### benzene / def2-tzvpp (N_ao = 270)

| engine | cold s | warm median s | min | max | vs best PySCF | vs best GPU4PySCF | ΔE vs PySCF (Eh) | peak RSS GiB | peak VRAM GiB | what ran |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| PySCF (as installed) | 5.63 | 5.719 | 5.660 | 5.778 | 0.28x | 0.24x | -5.7e-14 | 0.43 | 0.60 |  |
| PySCF (AVX2 BLAS kernels) | 5.28 | 5.467 | 5.030 | 5.904 | 0.29x | 0.26x | +0.0e+00 | 0.45 | 0.60 |  |
| PySCF (tuned: AVX2 kernels, 1 BLAS thread) | 2.02 | 1.585 | 1.548 | 1.622 | 1.00x | 0.88x | +5.7e-14 | 0.42 | 0.60 |  |
| GPU4PySCF (as installed) | 3.44 | 1.660 | 1.659 | 1.662 | 0.95x | 0.84x | +1.5e-11 | 0.76 | 1.38 | contractions: cupy.einsum |
| GPU4PySCF (cuTENSOR loaded) | 3.97 | 1.400 | 1.376 | 1.424 | 1.13x | 1.00x | +1.5e-11 | 1.43 | 1.29 | contractions: cutensor |
| HyperQC cpu | 2.49 | 1.640 | 1.575 | 1.705 | 0.97x | 0.85x | +0.0e+00 | 0.45 | 0.60 | ran on pyscf: device='cpu' |
| HyperQC auto | 4.67 | 1.471 | 1.435 | 1.508 | 1.08x | 0.95x | +1.5e-11 | 1.43 | 1.29 | ran on gpu4pyscf: 270 basis functions |

### vitamin_c / def2-tzvpp (N_ao = 484)

| engine | cold s | warm median s | min | max | vs best PySCF | vs best GPU4PySCF | ΔE vs PySCF (Eh) | peak RSS GiB | peak VRAM GiB | what ran |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| PySCF (as installed) | 27.25 | 26.164 | 25.641 | 26.688 | 0.70x | 0.43x | +1.8e-12 | 1.68 | 0.60 |  |
| PySCF (AVX2 BLAS kernels) | 23.98 | 22.883 | 22.224 | 23.543 | 0.80x | 0.50x | +0.0e+00 | 1.68 | 0.60 |  |
| PySCF (tuned: AVX2 kernels, 1 BLAS thread) | 18.92 | 18.381 | 18.057 | 18.705 | 1.00x | 0.62x | +2.7e-12 | 1.66 | 0.60 |  |
| GPU4PySCF (as installed) | 17.63 | 15.642 | 15.601 | 15.683 | 1.18x | 0.73x | +8.6e-12 | 0.76 | 2.81 | contractions: cupy.einsum |
| GPU4PySCF (cuTENSOR loaded) | 13.88 | 11.354 | 11.334 | 11.374 | 1.62x | 1.00x | +8.6e-12 | 1.44 | 2.68 | contractions: cutensor |
| HyperQC cpu | 22.15 | 17.984 | 17.733 | 18.234 | 1.02x | 0.63x | +2.7e-12 | 1.66 | 0.61 | ran on pyscf: device='cpu' |
| HyperQC auto | 14.89 | 11.224 | 11.210 | 11.238 | 1.64x | 1.01x | +9.1e-12 | 1.45 | 2.68 | ran on gpu4pyscf: 484 basis functions |

### water10 / def2-tzvpp (N_ao = 590)

| engine | cold s | warm median s | min | max | vs best PySCF | vs best GPU4PySCF | ΔE vs PySCF (Eh) | peak RSS GiB | peak VRAM GiB | what ran |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| PySCF (as installed) | 33.09 | 32.652 | 32.314 | 32.991 | 0.69x | 0.41x | -1.4e-12 | 2.07 | 0.60 |  |
| PySCF (AVX2 BLAS kernels) | 28.41 | 26.008 | 25.524 | 26.492 | 0.87x | 0.52x | +0.0e+00 | 2.06 | 0.60 |  |
| PySCF (tuned: AVX2 kernels, 1 BLAS thread) | 24.25 | 22.674 | 22.418 | 22.930 | 1.00x | 0.59x | +0.0e+00 | 2.05 | 0.60 |  |
| GPU4PySCF (as installed) | 20.32 | 18.118 | 18.105 | 18.131 | 1.25x | 0.74x | +1.1e-10 | 0.76 | 3.59 | contractions: cupy.einsum |
| GPU4PySCF (cuTENSOR loaded) | 15.96 | 13.428 | 13.423 | 13.433 | 1.69x | 1.00x | +1.1e-10 | 1.43 | 2.88 | contractions: cutensor |
| HyperQC cpu | 25.11 | 22.593 | 22.586 | 22.601 | 1.00x | 0.59x | +0.0e+00 | 2.05 | 0.60 | ran on pyscf: device='cpu' |
| HyperQC auto | 17.16 | 13.556 | 13.504 | 13.608 | 1.67x | 0.99x | +1.1e-10 | 1.43 | 2.88 | ran on gpu4pyscf: 590 basis functions |

## DF-RKS: speed-up summary

| system | basis | N_ao | auto vs PySCF as installed | auto vs best PySCF | auto vs GPU4PySCF as installed | auto vs best GPU4PySCF | cpu vs PySCF as installed | best GPU4PySCF vs best PySCF |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| water (b3lyp) | def2-tzvpp | 59 | 1.95x | 0.94x | 1.04x | 0.96x | 2.30x | 0.99x |
| **geometric mean** | | | **1.95x** | **0.94x** | **1.04x** | **0.96x** | **2.30x** | **0.99x** |


## DF-RKS: all measurements

### water / def2-tzvpp / b3lyp (N_ao = 59)

| engine | cold s | warm median s | min | max | vs best PySCF | vs best GPU4PySCF | ΔE vs PySCF (Eh) | peak RSS GiB | peak VRAM GiB | what ran |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| PySCF (as installed) | 1.46 | 1.408 | 1.391 | 1.424 | 0.48x | 0.49x | +9.9e-14 | 0.20 | 0.61 |  |
| PySCF (AVX2 BLAS kernels) | 1.53 | 1.564 | 1.443 | 1.684 | 0.44x | 0.44x | +0.0e+00 | 0.20 | 0.61 |  |
| PySCF (tuned: AVX2 kernels, 1 BLAS thread) | 0.80 | 0.682 | 0.622 | 0.741 | 1.00x | 1.01x | +7.1e-14 | 0.20 | 0.61 |  |
| GPU4PySCF (as installed) | 2.77 | 0.749 | 0.728 | 0.770 | 0.91x | 0.92x | -5.3e-13 | 0.88 | 0.88 | contractions: cupy.einsum |
| GPU4PySCF (cuTENSOR loaded) | 3.37 | 0.690 | 0.675 | 0.706 | 0.99x | 1.00x | -4.4e-13 | 1.54 | 0.99 | contractions: cutensor |
| HyperQC cpu | 1.26 | 0.612 | 0.578 | 0.645 | 1.11x | 1.13x | +2.8e-14 | 0.20 | 0.60 | ran on pyscf: device='cpu' |
| HyperQC auto | 2.29 | 0.722 | 0.602 | 0.843 | 0.94x | 0.96x | +4.3e-14 | 0.60 | 0.68 | ran on pyscf: 59 basis functions < measured GPU crossover for DFT (60) |

## Accuracy

| engine | cases | max \|ΔE\| vs PySCF (Eh) |
|---|---:|---:|
| PySCF (as installed) | 6 | 1.8e-12 |
| PySCF (AVX2 BLAS kernels) | 6 | 0.0e+00 |
| PySCF (tuned: AVX2 kernels, 1 BLAS thread) | 6 | 2.7e-12 |
| GPU4PySCF (as installed) | 6 | 1.1e-10 |
| GPU4PySCF (cuTENSOR loaded) | 6 | 1.1e-10 |
| HyperQC cpu | 6 | 2.7e-12 |
| HyperQC auto | 6 | 1.1e-10 |

Peak VRAM is read from the device (all processes), so it includes whatever the desktop session had allocated; peak RSS is this process' resident set.
