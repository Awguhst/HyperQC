# Benchmark suite `cc-memory`

Conventional CCSD on naphthalene/cc-pVDZ with max_memory = 4000 MB instead of the 3000 MB of the 'cc' suite (same protocol otherwise).

- Generated 2026-12-12 22:28 from 4 case records (0 failed); measured 2026-12-12.
- Hardware: AMD Ryzen 5 7235HS (4 cores / 8 threads), 7.6 GiB RAM visible to the OS, NVIDIA GeForce RTX 3050 6GB Laptop GPU (6 GiB VRAM), Linux (Ubuntu 24.04.4 LTS) under WSL2.
- Software: python 3.12.3, numpy 2.5.5, scipy 1.18.1, pyscf 2.15.1, cupy-cuda12x 14.2.0, gpu4pyscf-cuda12x 1.9.3, cutensor-cu12 2.9.0, hyperqc 0.1.0.dev0.
- HyperQC commits: `0fb3bf35f80f` (1 cases), `6122bd6a5d91` (1 cases), `f3bcb3d7ac9a` (1 cases), `85b345fc6ac1` (1 cases). The suite was not measured at a single commit; see `BENCHMARK_RESULTS.md` for what changed between them.
- Protocol: one process per case, cases strictly sequential; one cold run, then one warm run with a fresh method object each; times are wall-clock seconds. Speed-ups are ratios of warm medians (>1: faster than the reference).
- CCSD: the whole coupled-cluster step is timed (integral transformation and iterations to PySCF's default thresholds, conv_tol 1e-7 Eh and 1e-5 on the amplitudes) on a converged RHF reference; frozen core. GPU4PySCF's CCSD is integral-direct on the GPU and exists for conventional integrals only. For conventional CCSD the CPU engines start with the AO integrals in memory whenever PySCF would have kept them after the SCF (it then transforms them in core), as in a script that runs SCF and CCSD in one process.
- PySCF `max_memory`: 4000 MB (the same for every engine of a case).
- Machine state: 4 of 4 cases ran entirely on mains power without a suspend.
- CPU speed probe taken before and after every case (all hardware threads; lower of the two): median 353, range 292 to 372 million evaluations per second; more than 15 % below the median for naphthalene/cc-pvdz ccsd hyperqc-balanced (the machine was slower then: read those rows with care).
- GPU speed probe before every case (float32 GEMM, separate process): median 4664, range 4578 to 4760 GFLOP/s.
- GPU speed probe before every case (float64 GEMM, separate process): median 121, range 120 to 125 GFLOP/s.
- 1-minute load average when the cases started: median 3.39, maximum 4.87. Cases follow each other directly, so this mostly reflects the case that had just ended, not foreign load. Expect run-to-run scatter of several percent on a laptop, more for sub-second cases; min and max are listed for that reason.

![ccsd: warm wall time per engine](cc-memory_ccsd_times.png)

## CCSD: speed-up summary

| system | basis | N_ao | auto vs best PySCF | balanced vs best PySCF |
|---|---|---:|---:|---:|
| naphthalene | cc-pvdz | 180 | 2.01x | 2.16x |

## CCSD: all measurements

### naphthalene / cc-pvdz (N_ao = 180)

| engine | cold s | warm median s | min | max | vs best PySCF | vs best GPU4PySCF | ΔE vs PySCF (Eh) | peak RSS GiB | peak VRAM GiB | what ran |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| PySCF (AVX2 BLAS kernels), 11 iterations | 242.46 | 246.263 | 246.263 | 246.263 | 0.97x | – | +0.0e+00 | 3.61 | 0.75 |  |
| PySCF (tuned: AVX2 kernels, 1 BLAS thread), 11 iterations | 233.99 | 240.051 | 240.051 | 240.051 | 1.00x | – | +5.7e-14 | 3.61 | 0.83 |  |
| HyperQC auto, 11 iterations | 130.09 | 119.370 | 119.370 | 119.370 | 2.01x | – | +0.0e+00 | 3.65 | 4.36 | ladder on GPU (float64: packed-symmetric); (ov|vv) terms and one (vo|ov) chain on GPU (30.3 s); other terms concurrently on CPU; 11 float64 evaluations, 14.4 s |
| HyperQC balanced (FP32, verified), 11 iterations | 128.37 | 111.219 | 111.219 | 111.219 | 2.16x | – | +0.0e+00 | 3.65 | 4.51 | ladder on GPU (float64: packed-symmetric); (ov|vv) terms and one (vo|ov) chain on GPU (30.4 s); other terms concurrently on CPU; 11 float64 evaluations, 14.2 s; float32 increments not used: the device memory of the float32 integrals went to the other CCSD terms on the GPU |

## Accuracy

| engine | cases | max \|ΔE\| vs PySCF (Eh) |
|---|---:|---:|
| PySCF (AVX2 BLAS kernels) | 1 | 0.0e+00 |
| PySCF (tuned: AVX2 kernels, 1 BLAS thread) | 1 | 5.7e-14 |
| HyperQC auto | 1 | 0.0e+00 |
| HyperQC balanced (FP32, verified) | 1 | 0.0e+00 |

Peak VRAM is read from the device (all processes), so it includes whatever the desktop session had allocated; peak RSS is this process' resident set.
