# Installation

HyperQC is a Python package on top of PySCF. The CPU-only installation is complete on its own;
the GPU stack is optional and is installed entirely inside a virtual environment. Nothing is
installed system-wide, and no driver or operating-system setting is changed.

## Requirements

| | |
|---|---|
| Python | 3.10 - 3.12 |
| CPU-only | NumPy, SciPy, h5py, psutil, threadpoolctl, PySCF >= 2.10 |
| GPU | An NVIDIA GPU with a working driver, CuPy for CUDA 12 (`cupy-cuda12x`), cuTENSOR (optional) |
| Delegation / reference | GPU4PySCF (`gpu4pyscf-cuda12x`), Linux only |

Tested configuration: Ubuntu 24.04 under WSL2, Python 3.12.3, PySCF 2.15.1, CuPy 14.2.0,
GPU4PySCF 1.9.3, CUDA 12.9 runtime from pip wheels (`reports/environment_freeze_linux.txt`).
The test suite has also been run with PySCF 2.10.0 to 2.15.0 and with older NumPy and SciPy
releases; PySCF 2.10 to 2.13 need NumPy 2.2 and SciPy 1.15 or older (D-085,
`KNOWN_LIMITATIONS.md`).

## Linux and WSL2

```bash
git clone <this repository> HyperQC && cd HyperQC
bash scripts/setup_env.sh          # creates ~/.venvs/hyperqc; add HYPERQC_CPU_ONLY=1 for no GPU
source ~/.venvs/hyperqc/bin/activate
pip install -e .
hyperqc doctor
```

`scripts/setup_env.sh` installs the CUDA 12 user-space libraries from NVIDIA's pip wheels when
`nvidia-smi` sees a GPU. On WSL2 the virtual environment is created on the Linux file system
even when the repository is on `/mnt/c`, because the Windows mount is slow for many small files.

By hand, the equivalent is:

```bash
pip install -e .                    # CPU only
pip install -e ".[cuda]"            # + CuPy, CUDA runtime wheels, cuTENSOR
pip install -e ".[cuda,gpu4pyscf]"  # + GPU4PySCF (Linux)
pip install -e ".[dev]"             # + pytest, matplotlib, opt_einsum
```

## Three things to check after installing

1. **BLAS kernels.** PySCF's wheels bundle OpenBLAS 0.3.3, which does not recognise recent AMD
   CPUs and falls back to slow kernels. `hyperqc doctor` reports this. Setting
   `OPENBLAS_CORETYPE=Haswell` (AVX2 CPUs) *before Python starts* fixes it; it cannot be done
   from inside the process. See `performance_tuning.md`.
2. **GPU4PySCF's XC library.** `gpu4pyscf-libxc-cuda12x` 0.9.0 crashes on hybrid functionals
   with GPU4PySCF 1.9.3. The setup script installs 0.8.1; `hyperqc doctor` flags 0.9.0.
3. **cuTENSOR.** With the pip wheels of the tested configuration, a plain Python process
   cannot import `cupyx.cutensor` (the loader does not find the cuTENSOR libraries), and
   GPU4PySCF then prints `using cupy as the tensor contraction engine`. In the benchmark
   suites it was up to 1.38 times slower that way in 16 of 17 cases and 1.10 times faster in
   one (`BENCHMARK_RESULTS.md`). HyperQC pre-loads the libraries whenever it
   touches the GPU, so calculations started through `hyperqc.accelerate()` are not affected.
   A script that uses GPU4PySCF directly can do the same before importing it:
   `from hyperqc._cuda_env import ensure_cuda_libraries; ensure_cuda_libraries()`.

## Verifying

```bash
hyperqc doctor        # versions, GPU, thread pools, known problems; exit status 1 on a problem
hyperqc validate      # HyperQC against PySCF on small molecules, every device and precision mode
python -m pytest tests -q
```

GPU tests are skipped, and reported as skipped, on a machine without a usable CUDA device.

## Calibration

The scheduler works from measured rates. The first calculation runs a short calibration
(a few seconds) and caches it per hardware configuration; `hyperqc calibrate --full` takes a
more careful measurement and `hyperqc calibrate --write reports` stores a copy.

## Windows and macOS

Not tested. HyperQC's own code has no Linux-only dependency, but GPU4PySCF has no Windows
wheel, so the delegated SCF path and the GPU reference benchmarks need Linux or WSL2.
