# Benchmark suite `cc`

Frozen-core closed-shell CCSD to PySCF's default convergence on a converged RHF reference: integral transformation plus iterations (HyperQC: particle-particle ladder on the GPU, the other terms concurrently on the CPU).

- Generated 2026-12-12 18:20 from 35 case records (0 failed); measured 2026-12-12.
- Hardware: AMD Ryzen 5 7235HS (4 cores / 8 threads), 7.6 GiB RAM visible to the OS, NVIDIA GeForce RTX 3050 6GB Laptop GPU (6 GiB VRAM), Linux (Ubuntu 24.04.4 LTS) under WSL2.
- Software: python 3.12.3, numpy 2.5.5, scipy 1.18.1, pyscf 2.15.1, cupy-cuda12x 14.2.0, gpu4pyscf-cuda12x 1.9.3, cutensor-cu12 2.9.0, hyperqc 0.1.0.dev0.
- HyperQC commits: `85b345fc6ac1` (21 cases), `f3bcb3d7ac9a` (10 cases), `1bd908e1519c` (4 cases). The suite was not measured at a single commit; see `BENCHMARK_RESULTS.md` for what changed between them.
- Protocol: one process per case, cases strictly sequential; one cold run, then 1 to 3 (fewer for the long cases) warm runs with a fresh method object each; times are wall-clock seconds. Speed-ups are ratios of warm medians (>1: faster than the reference).
- CCSD: the whole coupled-cluster step is timed (integral transformation and iterations to PySCF's default thresholds, conv_tol 1e-7 Eh and 1e-5 on the amplitudes) on a converged RHF reference; frozen core. GPU4PySCF's CCSD is integral-direct on the GPU and exists for conventional integrals only. For conventional CCSD the CPU engines start with the AO integrals in memory whenever PySCF would have kept them after the SCF (it then transforms them in core), as in a script that runs SCF and CCSD in one process.
- Cases marked *single run* were executed once (no warm repetitions); their one wall time takes the place of the warm median, so they carry no information about scatter.
- PySCF `max_memory`: 3000 MB (the same for every engine of a case).
- Note: GPU4PySCF: get_e_hf() replaced by the reference SCF energy.
- GPU4PySCF contraction backend, recorded per case: cuTENSOR in 3 of 6 GPU4PySCF cases, `cupy.einsum` in 3. The *as installed* rows show what the pip wheels give on this machine: the loader does not find the cuTENSOR libraries, `import cupyx.cutensor` fails and GPU4PySCF falls back with a one-line warning. The other GPU4PySCF rows pre-load the libraries first (the same pre-load HyperQC does in its own processes), and ratios "vs best GPU4PySCF" use the faster of the two.
- Machine state: 35 of 35 cases ran entirely on mains power without a suspend.
- CPU speed probe taken before and after every case (all hardware threads; lower of the two): median 378, range 218 to 477 million evaluations per second; more than 15 % below the median for benzene/cc-pvdz ccsd hyperqc-auto, benzene/cc-pvdz df-ccsd pyscf@tuned, naphthalene/cc-pvdz ccsd hyperqc-balanced, naphthalene/cc-pvdz df-ccsd pyscf@stock (the machine was slower then: read those rows with care).
- GPU speed probe before every case (float32 GEMM, separate process): median 4573, range 4375 to 4826 GFLOP/s.
- GPU speed probe before every case (float64 GEMM, separate process): median 124, range 115 to 130 GFLOP/s.
- 1-minute load average when the cases started: median 5.11, maximum 7.19. Cases follow each other directly, so this mostly reflects the case that had just ended, not foreign load. Expect run-to-run scatter of several percent on a laptop, more for sub-second cases; min and max are listed for that reason.

![ccsd: warm wall time per engine](cc_ccsd_times.png)

![ccsd: speed-up against problem size](cc_ccsd_speedup.png)

![df-ccsd: warm wall time per engine](cc_df-ccsd_times.png)

![df-ccsd: speed-up against problem size](cc_df-ccsd_speedup.png)

## CCSD: speed-up summary

| system | basis | N_ao | auto vs PySCF as installed | auto vs best PySCF | balanced vs best PySCF | auto vs GPU4PySCF as installed | auto vs best GPU4PySCF | best GPU4PySCF vs best PySCF |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| water | cc-pvtz | 58 | 3.02x | 0.89x | 0.64x | 27.65x | 27.56x | 0.03x |
| benzene | cc-pvdz | 114 | 1.68x | 1.22x | 1.24x | 3.47x | 3.39x | 0.36x |
| naphthalene | cc-pvdz | 180 | – | 1.11x | 0.81x | 1.47x | 1.43x | 0.77x |
| **geometric mean** | | | **2.25x** | **1.07x** | **0.86x** | **5.20x** | **5.11x** | **0.21x** |

## CCSD: all measurements

### water / cc-pvtz (N_ao = 58)

| engine | cold s | warm median s | min | max | vs best PySCF | vs best GPU4PySCF | ΔE vs PySCF (Eh) | peak RSS GiB | peak VRAM GiB | what ran |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| PySCF (as installed), 10 iterations | 1.86 | 1.800 | 1.620 | 1.824 | 0.30x | 9.12x | +0.0e+00 | 0.19 | 0.95 |  |
| PySCF (AVX2 BLAS kernels), 10 iterations | 1.81 | 1.856 | 1.668 | 1.944 | 0.29x | 8.85x | +0.0e+00 | 0.19 | 0.95 |  |
| PySCF (tuned: AVX2 kernels, 1 BLAS thread), 10 iterations | 0.60 | 0.532 | 0.512 | 0.692 | 1.00x | 30.83x | +0.0e+00 | 0.19 | 0.95 |  |
| GPU4PySCF (as installed), 10 iterations | 17.24 | 16.468 | 16.392 | 16.488 | 0.03x | 1.00x | +2.8e-14 | 0.61 | 1.16 | contractions: cupy.einsum |
| GPU4PySCF (cuTENSOR loaded), 10 iterations | 17.99 | 16.416 | 16.399 | 16.666 | 0.03x | 1.00x | +2.8e-14 | 1.30 | 1.26 | contractions: cutensor |
| HyperQC auto, 10 iterations | 1.27 | 0.596 | 0.559 | 0.850 | 0.89x | 27.56x | +0.0e+00 | 0.19 | 0.78 | handed to PySCF (small problem) |
| HyperQC balanced (FP32, verified), 10 iterations | 1.29 | 0.827 | 0.821 | 0.929 | 0.64x | 19.85x | +0.0e+00 | 0.19 | 0.79 | handed to PySCF (small problem) |

### benzene / cc-pvdz (N_ao = 114)

| engine | cold s | warm median s | min | max | vs best PySCF | vs best GPU4PySCF | ΔE vs PySCF (Eh) | peak RSS GiB | peak VRAM GiB | what ran |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| PySCF (as installed), 10 iterations | 25.52 | 25.470 | 24.193 | 26.041 | 0.73x | 2.02x | +0.0e+00 | 1.07 | 0.95 |  |
| PySCF (AVX2 BLAS kernels), 10 iterations | 20.50 | 20.438 | 19.998 | 20.726 | 0.91x | 2.52x | +0.0e+00 | 1.06 | 0.95 |  |
| PySCF (tuned: AVX2 kernels, 1 BLAS thread), 10 iterations | 19.11 | 18.531 | 17.866 | 18.604 | 1.00x | 2.78x | +0.0e+00 | 1.07 | 0.95 |  |
| GPU4PySCF (as installed), 10 iterations | 53.37 | 52.633 | 52.477 | 53.074 | 0.35x | 0.98x | -6.0e-13 | 1.14 | 1.84 | contractions: cupy.einsum |
| GPU4PySCF (cuTENSOR loaded), 10 iterations | 53.54 | 51.485 | 51.309 | 51.706 | 0.36x | 1.00x | -6.0e-13 | 1.84 | 1.87 | contractions: cutensor |
| HyperQC auto, 10 iterations | 16.60 | 15.177 | 14.722 | 15.842 | 1.22x | 3.39x | +0.0e+00 | 1.45 | 1.36 | ladder on GPU (float64: packed-symmetric); other terms concurrently on CPU; 10 float64 evaluations, 1.3 s |
| HyperQC balanced (FP32, verified), 10 iterations | 17.05 | 14.988 | 14.453 | 15.319 | 1.24x | 3.44x | +2.0e-10 | 1.54 | 1.38 | ladder on GPU (float32: packed-symmetric, float64: packed-symmetric); other terms concurrently on CPU; 10 float32 increments, 1 float64 references, 0.7 s; last float32 error / change 8.7e-07 |

### naphthalene / cc-pvdz (N_ao = 180)

| engine | cold s | warm median s | min | max | vs best PySCF | vs best GPU4PySCF | ΔE vs PySCF (Eh) | peak RSS GiB | peak VRAM GiB | what ran |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| PySCF (AVX2 BLAS kernels), 11 iterations | 237.72 | 225.974 | 225.974 | 225.974 | 1.00x | 1.29x | +0.0e+00 | 3.09 | 0.80 |  |
| PySCF (tuned: AVX2 kernels, 1 BLAS thread), 11 iterations | 254.10 | 253.005 | 253.005 | 253.005 | 0.89x | 1.15x | +0.0e+00 | 3.09 | 1.16 |  |
| GPU4PySCF (as installed) (single run), 11 iterations | 299.18 | 299.180 | – | – | 0.76x | 0.98x | -1.5e-04 | 3.68 | 4.40 | contractions: cupy.einsum |
| GPU4PySCF (cuTENSOR loaded) (single run), 11 iterations | 291.74 | 291.736 | – | – | 0.77x | 1.00x | -1.5e-04 | 4.37 | 4.38 | contractions: cutensor |
| HyperQC auto, 11 iterations | 203.27 | 204.019 | 204.019 | 204.019 | 1.11x | 1.43x | +0.0e+00 | 3.51 | 3.42 | ladder on GPU (float64: packed-symmetric); other terms concurrently on CPU; 11 float64 evaluations, 17.9 s; **PySCF's blocks squeezed by max_memory** (down to 14 of 146 virtual orbitals, headroom 296 MB) |
| HyperQC balanced (FP32, verified), 11 iterations | 231.81 | 279.123 | 279.123 | 279.123 | 0.81x | 1.05x | +1.6e-10 | 3.58 | 4.20 | ladder on GPU (float32: packed-symmetric, float64: packed-symmetric); other terms concurrently on CPU; 11 float32 increments, 1 float64 references, 6.8 s; last float32 error / change 2.9e-06; **PySCF's blocks squeezed by max_memory** (down to 4 of 146 virtual orbitals, headroom 120 MB) |

## DF-CCSD: speed-up summary

| system | basis | N_ao | auto vs PySCF as installed | auto vs best PySCF | balanced vs best PySCF |
|---|---|---:|---:|---:|---:|
| water | cc-pvtz | 58 | 5.78x | 3.86x | 4.57x |
| benzene | cc-pvdz | 114 | 2.62x | 2.29x | 2.24x |
| naphthalene | cc-pvdz | 180 | 2.36x | 1.75x | 1.78x |
| **geometric mean** | | | **3.30x** | **2.49x** | **2.63x** |

## DF-CCSD: all measurements

### water / cc-pvtz (N_ao = 58, active occupied = 4, virtual = 53, N_aux = 141)

| engine | cold s | warm median s | min | max | vs best PySCF | vs best GPU4PySCF | ΔE vs PySCF (Eh) | peak RSS GiB | peak VRAM GiB | what ran |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| PySCF (as installed), 10 iterations | 7.41 | 4.467 | 4.071 | 5.505 | 0.67x | – | +0.0e+00 | 0.15 | 0.95 |  |
| PySCF (AVX2 BLAS kernels), 10 iterations | 4.41 | 4.404 | 3.926 | 4.599 | 0.68x | – | +0.0e+00 | 0.15 | 0.95 |  |
| PySCF (tuned: AVX2 kernels, 1 BLAS thread), 10 iterations | 2.84 | 2.982 | 2.866 | 3.733 | 1.00x | – | +0.0e+00 | 0.15 | 0.95 |  |
| HyperQC auto, 10 iterations | 2.73 | 0.773 | 0.714 | 1.019 | 3.86x | – | +0.0e+00 | 0.54 | 0.92 | ladder on GPU (float64: packed-symmetric); other terms concurrently on CPU; 10 float64 evaluations, 0.1 s |
| HyperQC balanced (FP32, verified), 10 iterations | 2.64 | 0.652 | 0.625 | 0.740 | 4.57x | – | -1.6e-12 | 0.61 | 0.94 | ladder on GPU (float32: packed-symmetric, float64: packed-symmetric); other terms concurrently on CPU; 10 float32 increments, 1 float64 references, 0.0 s; last float32 error / change 4.7e-07 |

### benzene / cc-pvdz (N_ao = 114, active occupied = 15, virtual = 93, N_aux = 420)

| engine | cold s | warm median s | min | max | vs best PySCF | vs best GPU4PySCF | ΔE vs PySCF (Eh) | peak RSS GiB | peak VRAM GiB | what ran |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| PySCF (as installed), 10 iterations | 35.52 | 37.236 | 37.091 | 37.908 | 0.87x | – | +0.0e+00 | 0.78 | 0.95 |  |
| PySCF (AVX2 BLAS kernels), 10 iterations | 31.04 | 32.541 | 32.531 | 33.079 | 1.00x | – | +0.0e+00 | 0.78 | 0.90 |  |
| PySCF (tuned: AVX2 kernels, 1 BLAS thread), 10 iterations | 30.86 | 37.091 | 36.269 | 44.452 | 0.88x | – | +0.0e+00 | 0.78 | 0.94 |  |
| HyperQC auto, 10 iterations | 15.79 | 14.195 | 13.998 | 14.233 | 2.29x | – | +0.0e+00 | 1.15 | 1.33 | ladder on GPU (float64: packed-symmetric); other terms concurrently on CPU; 10 float64 evaluations, 1.3 s |
| HyperQC balanced (FP32, verified), 10 iterations | 15.76 | 14.532 | 13.593 | 15.028 | 2.24x | – | -3.1e-10 | 1.31 | 1.38 | ladder on GPU (float32: packed-symmetric, float64: packed-symmetric); other terms concurrently on CPU; 10 float32 increments, 1 float64 references, 0.9 s; last float32 error / change 9.7e-07 |

### naphthalene / cc-pvdz (N_ao = 180, active occupied = 24, virtual = 146, N_aux = 672)

| engine | cold s | warm median s | min | max | vs best PySCF | vs best GPU4PySCF | ΔE vs PySCF (Eh) | peak RSS GiB | peak VRAM GiB | what ran |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| PySCF (as installed), 11 iterations | 321.92 | 313.137 | 313.137 | 313.137 | 0.74x | – | +0.0e+00 | 2.67 | 0.94 |  |
| PySCF (AVX2 BLAS kernels), 11 iterations | 232.32 | 232.084 | 232.084 | 232.084 | 1.00x | – | +0.0e+00 | 2.67 | 0.76 |  |
| PySCF (tuned: AVX2 kernels, 1 BLAS thread), 11 iterations | 278.07 | 267.215 | 267.215 | 267.215 | 0.87x | – | +0.0e+00 | 2.66 | 1.31 |  |
| HyperQC auto, 11 iterations | 139.42 | 132.510 | 132.510 | 132.510 | 1.75x | – | +0.0e+00 | 2.78 | 3.52 | ladder on GPU (float64: packed-symmetric); other terms concurrently on CPU; 11 float64 evaluations, 16.8 s |
| HyperQC balanced (FP32, verified), 11 iterations | 133.33 | 130.102 | 130.102 | 130.102 | 1.78x | – | -1.5e-10 | 2.87 | 3.87 | ladder on GPU (float32: packed-symmetric, float64: packed-symmetric); other terms concurrently on CPU; 11 float32 increments, 1 float64 references, 6.2 s; last float32 error / change 4.4e-06 |

## Accuracy

| engine | cases | max \|ΔE\| vs PySCF (Eh) |
|---|---:|---:|
| PySCF (as installed) | 5 | 0.0e+00 |
| PySCF (AVX2 BLAS kernels) | 6 | 0.0e+00 |
| PySCF (tuned: AVX2 kernels, 1 BLAS thread) | 6 | 0.0e+00 |
| GPU4PySCF (as installed) | 3 | 1.5e-04 |
| GPU4PySCF (cuTENSOR loaded) | 3 | 1.5e-04 |
| HyperQC auto | 6 | 0.0e+00 |
| HyperQC balanced (FP32, verified) | 6 | 3.1e-10 |

Peak VRAM is read from the device (all processes), so it includes whatever the desktop session had allocated; peak RSS is this process' resident set.
