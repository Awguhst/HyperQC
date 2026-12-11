# Hardware profile

Generated: 2026-12-11T08:08:13+00:00 (UTC)  
Operating system: Linux (Ubuntu 24.04.4 LTS) — kernel/release `6.6.87.2-microsoft-standard-WSL2`  (WSL2 guest)

## CPU

| Property | Value |
|---|---|
| Model | AMD Ryzen 5 7235HS |
| Architecture | x86_64 |
| Cores (physical / logical) | 4 / 8 |
| Max frequency | 3193.9170000000004 MHz |
| L1d / L2 / L3 cache | 32 KiB / 512 KiB / 8192 KiB |
| SIMD | SSE2, SSE3, SSSE3, SSE41, SSE42, POPCNT, F16C, AVX, FMA3, AVX2 |
| AVX2 / AVX-512 / FMA3 | True / False / True |
| NUMA nodes | 1 |

## Memory

| Property | Value |
|---|---|
| Total RAM visible | 7.60 GiB (VM/container allotment) |
| Available at probe time | 7.12 GiB |
| Swap / pagefile | 2.00 GiB |

## GPUs

### GPU 0: NVIDIA GeForce RTX 3050 6GB Laptop GPU

| Property | Value |
|---|---|
| CUDA usable from this environment | True |
| Driver | 591.66 |
| Compute capability | 8.6 |
| VRAM total / free at probe | 6.00 GiB / 5.03 GiB |
| Streaming multiprocessors | 20 |
| Tensor Cores / TF32 | True / True (inferred from compute capability + name) |
| PCIe link (current / max) | gen 4 x8 / gen 4 x16 |
| Power limit | n/a W |

## Storage

| Path | Kind | Filesystem | Total | Free |
|---|---|---|---|---|
| `/mnt/c/Users/<user>/Desktop/HyperQC` | 9p (WSL host mount) | 9p | 475.77 GiB | 78.80 GiB |
| `/tmp` | virtual disk (WSL2 VHDX on host storage) | ext4 | 1006.85 GiB | 945.79 GiB |
| `/tmp/hyperqc_scratch` | virtual disk (WSL2 VHDX on host storage) | ext4 | 1006.85 GiB | 945.79 GiB |

## Software

| Component | Version |
|---|---|
| Python | CPython 3.12.3 |
| numpy | 2.5.5 |
| scipy | 1.18.1 |
| h5py | 3.16.0 |
| psutil | 7.2.2 |
| threadpoolctl | 3.8.0 |
| pyscf | 2.15.1 |
| cupy-cuda12x | 14.2.0 |
| cutensor-cu12 | 2.9.0 |
| gpu4pyscf-cuda12x | 1.9.3 |
| gpu4pyscf-libxc-cuda12x | 0.9.0 |
| opt_einsum | 3.4.0 |
| hyperqc | 0.1.0.dev0 |
| NumPy BLAS (build) | scipy-openblas 0.3.34.237.2 |
| SciPy BLAS (build) | scipy-openblas 0.3.31.dev |
| CUDA runtime (CuPy) | 12.9 |
| Driver max CUDA (nvidia-smi) | 13.1 |
| cuTENSOR | 2.9.0 |
| GPU4PySCF importable | True |

### Loaded BLAS / OpenMP runtimes (threadpoolctl)

| API | Library | Version | Threading | Kernel arch | Threads |
|---|---|---|---|---|---|
| openmp | openmp | None | None | None | 8 |
| blas | openblas | 0.3.31.dev | pthreads | Haswell | 8 |
| blas | openblas | None | disabled | Haswell | 1 |
| blas | openblas | 0.3.34.237.2 | pthreads | Haswell | 8 |

### Toolchain

| Tool | Path |
|---|---|
| gcc | /usr/bin/gcc |
| g++ | /usr/bin/g++ |
| gfortran | not found |
| clang | not found |
| cl | not found |
| nvcc | not found |
| cmake | not found |
| ninja | not found |
| make | /usr/bin/make |

### Python interpreters found

- `python3.12 -> /root/.venvs/hyperqc/bin/python3.12`

## Probe notes

- running under WSL2: RAM figures are the VM allotment, not the physical machine; CUDA goes through the GPU-PV (dxgkrnl) path
