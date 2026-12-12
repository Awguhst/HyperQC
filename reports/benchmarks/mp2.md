# Benchmark suite `mp2`

Frozen-core DF-MP2 energy on a converged DF-RHF reference, small to medium systems.

- Generated 2026-12-12 08:27 from 55 case records (0 failed); measured 2026-12-12.
- Hardware: AMD Ryzen 5 7235HS (4 cores / 8 threads), 7.6 GiB RAM visible to the OS, NVIDIA GeForce RTX 3050 6GB Laptop GPU (6 GiB VRAM), Linux (Ubuntu 24.04.4 LTS) under WSL2.
- Software: python 3.12.3, numpy 2.5.5, scipy 1.18.1, pyscf 2.15.1, cupy-cuda12x 14.2.0, gpu4pyscf-cuda12x 1.9.3, cutensor-cu12 2.9.0, hyperqc 0.1.0.dev0.
- HyperQC commit: `77c48e3ab917`.
- Protocol: one process per case, cases strictly sequential; one cold run, then 3 warm runs with a fresh method object each; times are wall-clock seconds. Speed-ups are ratios of warm medians (>1: faster than the reference).
- DF-MP2: only the correlation step is timed (three-centre integrals, transformation, fit, pair energies; no amplitudes stored) on a converged DF-RHF reference computed beforehand with PySCF; identical RI basis and frozen core for every engine.
- PySCF `max_memory`: 3000 MB (the same for every engine of a case).
- Note: GPU4PySCF: get_e_hf() replaced by the reference SCF energy so that its kernel() does not re-evaluate Hartree-Fock inside the timed region.
- GPU4PySCF contraction backend, recorded per case: cuTENSOR in 10 of 15 GPU4PySCF cases, `cupy.einsum` in 5. The *as installed* rows show what the pip wheels give on this machine: the loader does not find the cuTENSOR libraries, `import cupyx.cutensor` fails and GPU4PySCF falls back with a one-line warning. The other GPU4PySCF rows pre-load the libraries first (the same pre-load HyperQC does in its own processes), and ratios "vs best GPU4PySCF" use the faster of the two.
- Machine state: 55 of 55 cases ran entirely on mains power without a suspend.
- CPU speed probe taken before and after every case (all hardware threads; lower of the two): median 398, range 314 to 495 million evaluations per second; more than 15 % below the median for anthracene/cc-pvtz df-mp2 hyperqc-balanced, anthracene/cc-pvtz df-mp2 hyperqc-hybrid, coronene/cc-pvdz df-mp2 pyscf@tuned (the machine was slower then: read those rows with care).
- GPU speed probe before every case (float32 GEMM, separate process): median 4855, range 4740 to 5164 GFLOP/s.
- GPU speed probe before every case (float64 GEMM, separate process): median 131, range 128 to 136 GFLOP/s.
- 1-minute load average when the cases started: median 2.60, maximum 6.30. Cases follow each other directly, so this mostly reflects the case that had just ended, not foreign load. Expect run-to-run scatter of several percent on a laptop, more for sub-second cases; min and max are listed for that reason.

![df-mp2: warm wall time per engine](mp2_df-mp2_times.png)

![df-mp2: speed-up against problem size](mp2_df-mp2_speedup.png)

## DF-MP2: speed-up summary

| system | basis | N_ao | auto vs PySCF as installed | auto vs best PySCF | auto vs GPU4PySCF as installed | auto vs best GPU4PySCF | balanced vs best GPU4PySCF | balanced vs GPU4PySCF FP32 | best GPU4PySCF vs best PySCF |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| benzene | cc-pvtz | 264 | 1.98x | 1.20x | 1.60x | 1.42x | 1.68x | 1.60x | 0.84x |
| water10 | cc-pvdz | 240 | 3.48x | 1.82x | 2.85x | 2.80x | 4.52x | 2.48x | 0.65x |
| naphthalene | cc-pvtz | 412 | 2.91x | 1.93x | 2.04x | 1.58x | 3.18x | 1.68x | 1.22x |
| anthracene | cc-pvtz | 560 | 3.86x | 2.10x | 2.25x | 1.89x | 4.04x | 1.43x | 1.11x |
| coronene | cc-pvdz | 396 | 3.72x | 2.17x | 2.29x | 2.08x | 4.82x | 1.74x | 1.04x |
| **geometric mean** | | | **3.10x** | **1.80x** | **2.17x** | **1.90x** | **3.42x** | **1.75x** | **0.95x** |

HyperQC *auto* computes in float64 throughout (precision `strict`); *balanced* runs the pair GEMMs in float32 and verifies a sample of pairs in float64 before accepting the result.

## DF-MP2: all measurements

### benzene / cc-pvtz (N_ao = 264, active occupied = 15, virtual = 243, N_aux = 666)

| engine | cold s | warm median s | min | max | vs best PySCF | vs best GPU4PySCF | ΔE vs PySCF (Eh) | peak RSS GiB | peak VRAM GiB | what ran |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| PySCF (as installed) | 0.73 | 0.691 | 0.564 | 0.778 | 0.61x | 0.72x | +0.0e+00 | 0.51 | 0.84 |  |
| PySCF (AVX2 BLAS kernels) | 0.65 | 0.621 | 0.565 | 0.693 | 0.67x | 0.80x | +0.0e+00 | 0.51 | 0.84 |  |
| PySCF (tuned: AVX2 kernels, 1 BLAS thread) | 0.63 | 0.418 | 0.391 | 0.493 | 1.00x | 1.19x | +0.0e+00 | 0.49 | 0.84 |  |
| GPU4PySCF (as installed) | 1.10 | 0.556 | 0.534 | 0.572 | 0.75x | 0.89x | -3.7e-13 | 0.68 | 2.69 | contractions: cupy.einsum |
| GPU4PySCF (cuTENSOR loaded) | 1.91 | 0.496 | 0.485 | 0.544 | 0.84x | 1.00x | -3.7e-13 | 1.33 | 2.22 | contractions: cutensor |
| GPU4PySCF FP32 (cuTENSOR loaded) | 2.12 | 0.472 | 0.469 | 0.491 | 0.89x | 1.05x | -7.6e-09 | 1.42 | 2.21 | contractions: cutensor |
| HyperQC cpu | 1.88 | 0.459 | 0.442 | 0.550 | 0.91x | 1.08x | +0.0e+00 | 0.65 | 0.92 | pairs: cpu; B in ram |
| HyperQC cuda | 2.10 | 0.309 | 0.305 | 0.449 | 1.35x | 1.60x | +0.0e+00 | 0.64 | 1.37 | pairs: cuda; float64; B in vram |
| HyperQC hybrid | 2.03 | 0.289 | 0.276 | 0.311 | 1.45x | 1.72x | +0.0e+00 | 0.66 | 1.37 | pairs: hybrid (CPU 45 % / GPU 55 %); float64; B in vram |
| HyperQC auto | 2.17 | 0.349 | 0.274 | 0.349 | 1.20x | 1.42x | +0.0e+00 | 0.67 | 1.38 | pairs: hybrid (CPU 24 % / GPU 76 %); float64; B in vram |
| HyperQC balanced (FP32, verified) | 2.18 | 0.296 | 0.289 | 0.310 | 1.41x | 1.60x (FP32) | +0.0e+00 | 0.66 | 1.38 | pairs: hybrid (CPU 45 % / GPU 55 %); float64; B in vram |

### water10 / cc-pvdz (N_ao = 240, active occupied = 40, virtual = 190, N_aux = 840)

| engine | cold s | warm median s | min | max | vs best PySCF | vs best GPU4PySCF | ΔE vs PySCF (Eh) | peak RSS GiB | peak VRAM GiB | what ran |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| PySCF (as installed) | 1.59 | 2.010 | 1.996 | 2.082 | 0.52x | 0.80x | +0.0e+00 | 0.58 | 0.85 |  |
| PySCF (AVX2 BLAS kernels) | 1.38 | 1.122 | 1.092 | 1.635 | 0.94x | 1.44x | +0.0e+00 | 0.59 | 0.85 |  |
| PySCF (tuned: AVX2 kernels, 1 BLAS thread) | 1.18 | 1.049 | 0.891 | 1.131 | 1.00x | 1.54x | +0.0e+00 | 0.59 | 0.84 |  |
| GPU4PySCF (as installed) | 2.42 | 1.647 | 1.624 | 1.693 | 0.64x | 0.98x | +0.0e+00 | 0.68 | 2.50 | contractions: cupy.einsum |
| GPU4PySCF (cuTENSOR loaded) | 3.52 | 1.615 | 1.611 | 1.687 | 0.65x | 1.00x | +0.0e+00 | 1.33 | 2.09 | contractions: cutensor |
| GPU4PySCF FP32 (cuTENSOR loaded) | 2.50 | 0.884 | 0.818 | 0.977 | 1.19x | 1.83x | +7.2e-08 | 1.42 | 2.04 | contractions: cutensor |
| HyperQC cpu | 2.52 | 1.154 | 1.113 | 1.250 | 0.91x | 1.40x | +0.0e+00 | 0.69 | 0.93 | pairs: cpu; B in ram |
| HyperQC cuda | 2.49 | 0.759 | 0.747 | 0.863 | 1.38x | 2.13x | +0.0e+00 | 0.65 | 1.40 | pairs: cuda; float64; B in vram |
| HyperQC hybrid | 2.41 | 0.630 | 0.622 | 0.684 | 1.66x | 2.56x | +0.0e+00 | 0.74 | 1.40 | pairs: hybrid (CPU 18 % / GPU 82 %); float64; B in vram |
| HyperQC auto | 2.55 | 0.577 | 0.571 | 0.692 | 1.82x | 2.80x | +0.0e+00 | 0.74 | 1.40 | pairs: hybrid (CPU 42 % / GPU 58 %); float64; B in vram |
| HyperQC balanced (FP32, verified) | 2.52 | 0.357 | 0.347 | 0.400 | 2.94x | 2.48x (FP32) | +5.1e-08 | 0.73 | 1.43 | pairs: cuda; float32; verified bound 2.4e-07 Eh; B in vram |

### naphthalene / cc-pvtz (N_ao = 412, active occupied = 24, virtual = 378, N_aux = 1050)

| engine | cold s | warm median s | min | max | vs best PySCF | vs best GPU4PySCF | ΔE vs PySCF (Eh) | peak RSS GiB | peak VRAM GiB | what ran |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| PySCF (as installed) | 3.31 | 3.401 | 3.344 | 3.437 | 0.66x | 0.54x | +0.0e+00 | 1.60 | 0.80 |  |
| PySCF (AVX2 BLAS kernels) | 3.16 | 2.411 | 2.209 | 2.462 | 0.94x | 0.77x | +0.0e+00 | 1.61 | 0.79 |  |
| PySCF (tuned: AVX2 kernels, 1 BLAS thread) | 2.65 | 2.257 | 2.225 | 2.272 | 1.00x | 0.82x | +0.0e+00 | 1.60 | 0.79 |  |
| GPU4PySCF (as installed) | 3.51 | 2.385 | 2.265 | 2.459 | 0.95x | 0.77x | -5.1e-13 | 0.69 | 5.56 | contractions: cupy.einsum |
| GPU4PySCF (cuTENSOR loaded) | 3.39 | 1.847 | 1.814 | 1.874 | 1.22x | 1.00x | -5.1e-13 | 1.36 | 4.93 | contractions: cutensor |
| GPU4PySCF FP32 (cuTENSOR loaded) | 2.76 | 0.977 | 0.962 | 1.023 | 2.31x | 1.89x | +2.2e-08 | 1.44 | 4.96 | contractions: cutensor |
| HyperQC cpu | 3.74 | 2.138 | 2.103 | 2.201 | 1.06x | 0.86x | +0.0e+00 | 0.98 | 0.76 | pairs: cpu; B in ram |
| HyperQC cuda | 3.11 | 1.375 | 1.344 | 1.479 | 1.64x | 1.34x | +0.0e+00 | 0.66 | 1.71 | pairs: cuda; float64; B in vram |
| HyperQC hybrid | 3.07 | 1.297 | 1.187 | 1.317 | 1.74x | 1.42x | +0.0e+00 | 0.88 | 1.71 | pairs: hybrid (CPU 16 % / GPU 84 %); float64; B in vram |
| HyperQC auto | 3.02 | 1.170 | 1.125 | 1.312 | 1.93x | 1.58x | +0.0e+00 | 0.88 | 1.71 | pairs: hybrid (CPU 59 % / GPU 41 %); float64; B in vram |
| HyperQC balanced (FP32, verified) | 2.79 | 0.581 | 0.578 | 0.709 | 3.88x | 1.68x (FP32) | -5.5e-09 | 0.75 | 1.34 | pairs: cuda; float32; verified bound 2.7e-07 Eh; B in vram |

### anthracene / cc-pvtz (N_ao = 560, active occupied = 33, virtual = 513, N_aux = 1434)

| engine | cold s | warm median s | min | max | vs best PySCF | vs best GPU4PySCF | ΔE vs PySCF (Eh) | peak RSS GiB | peak VRAM GiB | what ran |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| PySCF (as installed) | 13.10 | 13.885 | 13.079 | 13.919 | 0.54x | 0.49x | +0.0e+00 | 2.15 | 0.64 |  |
| PySCF (AVX2 BLAS kernels) | 8.76 | 8.012 | 7.823 | 8.152 | 0.94x | 0.85x | +0.0e+00 | 2.16 | 0.64 |  |
| PySCF (tuned: AVX2 kernels, 1 BLAS thread) | 8.32 | 7.546 | 7.496 | 7.724 | 1.00x | 0.90x | +0.0e+00 | 2.16 | 0.64 |  |
| GPU4PySCF (as installed) | 10.18 | 8.108 | 8.066 | 8.191 | 0.93x | 0.84x | -6.8e-13 | 0.68 | 5.63 | contractions: cupy.einsum |
| GPU4PySCF (cuTENSOR loaded) | 8.21 | 6.792 | 6.784 | 6.843 | 1.11x | 1.00x | -6.8e-13 | 1.35 | 4.87 | contractions: cutensor |
| GPU4PySCF FP32 (cuTENSOR loaded) | 4.04 | 2.407 | 2.374 | 2.413 | 3.13x | 2.82x | +5.2e-08 | 1.42 | 4.90 | contractions: cutensor |
| HyperQC cpu | 9.23 | 8.341 | 8.140 | 8.760 | 0.90x | 0.81x | +0.0e+00 | 1.46 | 0.70 | pairs: cpu; B in ram |
| HyperQC cuda | 6.88 | 4.966 | 4.930 | 4.992 | 1.52x | 1.37x | +0.0e+00 | 0.70 | 1.82 | pairs: cuda; float64; B in vram |
| HyperQC hybrid | 5.54 | 3.623 | 3.503 | 3.820 | 2.08x | 1.87x | +0.0e+00 | 0.98 | 1.82 | pairs: hybrid (CPU 35 % / GPU 65 %); float64; B in vram |
| HyperQC auto | 5.56 | 3.602 | 3.506 | 3.820 | 2.10x | 1.89x | +0.0e+00 | 0.98 | 1.82 | pairs: hybrid (CPU 46 % / GPU 54 %); float64; B in vram |
| HyperQC balanced (FP32, verified) | 3.85 | 1.682 | 1.629 | 1.703 | 4.49x | 1.43x (FP32) | +1.0e-08 | 0.78 | 1.96 | pairs: cuda; float32; verified bound 1.0e-06 Eh; B in vram |

### coronene / cc-pvdz (N_ao = 396, active occupied = 54, virtual = 318, N_aux = 1512)

| engine | cold s | warm median s | min | max | vs best PySCF | vs best GPU4PySCF | ΔE vs PySCF (Eh) | peak RSS GiB | peak VRAM GiB | what ran |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| PySCF (as installed) | 12.40 | 12.078 | 12.003 | 12.138 | 0.58x | 0.56x | +0.0e+00 | 2.27 | 0.68 |  |
| PySCF (AVX2 BLAS kernels) | 8.07 | 7.491 | 7.272 | 7.622 | 0.94x | 0.90x | +0.0e+00 | 2.25 | 0.68 |  |
| PySCF (tuned: AVX2 kernels, 1 BLAS thread) | 7.71 | 7.044 | 6.917 | 7.271 | 1.00x | 0.96x | +0.0e+00 | 2.26 | 0.68 |  |
| GPU4PySCF (as installed) | 9.43 | 7.457 | 7.305 | 7.766 | 0.94x | 0.91x | +1.3e-12 | 0.68 | 5.58 | contractions: cupy.einsum |
| GPU4PySCF (cuTENSOR loaded) | 8.13 | 6.763 | 6.746 | 6.807 | 1.04x | 1.00x | +1.3e-12 | 1.34 | 4.91 | contractions: cutensor |
| GPU4PySCF FP32 (cuTENSOR loaded) | 3.99 | 2.442 | 2.380 | 2.546 | 2.88x | 2.77x | +4.1e-08 | 1.42 | 4.98 | contractions: cutensor |
| HyperQC cpu | 9.10 | 7.322 | 7.288 | 7.364 | 0.96x | 0.92x | +0.0e+00 | 1.17 | 0.73 | pairs: cpu; B in ram |
| HyperQC cuda | 6.76 | 4.803 | 4.793 | 4.893 | 1.47x | 1.41x | +0.0e+00 | 0.70 | 1.87 | pairs: cuda; float64; B in vram |
| HyperQC hybrid | 5.38 | 3.267 | 3.243 | 3.390 | 2.16x | 2.07x | +0.0e+00 | 0.98 | 1.87 | pairs: hybrid (CPU 47 % / GPU 53 %); float64; B in vram |
| HyperQC auto | 5.54 | 3.249 | 3.241 | 3.263 | 2.17x | 2.08x | +0.0e+00 | 0.98 | 1.87 | pairs: hybrid (CPU 47 % / GPU 53 %); float64; B in vram |
| HyperQC balanced (FP32, verified) | 3.57 | 1.404 | 1.328 | 1.510 | 5.02x | 1.74x (FP32) | -1.3e-08 | 0.78 | 2.00 | pairs: cuda; float32; verified bound 1.5e-06 Eh; B in vram |

## Accuracy

| engine | cases | max \|ΔE\| vs PySCF (Eh) |
|---|---:|---:|
| PySCF (as installed) | 5 | 0.0e+00 |
| PySCF (AVX2 BLAS kernels) | 5 | 0.0e+00 |
| PySCF (tuned: AVX2 kernels, 1 BLAS thread) | 5 | 0.0e+00 |
| GPU4PySCF (as installed) | 5 | 1.3e-12 |
| GPU4PySCF (cuTENSOR loaded) | 5 | 1.3e-12 |
| GPU4PySCF FP32 (cuTENSOR loaded) | 5 | 7.2e-08 |
| HyperQC cpu | 5 | 0.0e+00 |
| HyperQC cuda | 5 | 0.0e+00 |
| HyperQC hybrid | 5 | 0.0e+00 |
| HyperQC auto | 5 | 0.0e+00 |
| HyperQC balanced (FP32, verified) | 5 | 5.1e-08 |

Peak VRAM is read from the device (all processes), so it includes whatever the desktop session had allocated; peak RSS is this process' resident set.
