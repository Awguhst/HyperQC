# Known limitations

What does not work, works only partly, or has only been measured in a narrow setting. The
status of every method is in `COMPATIBILITY.md`; open research questions are in
`research/RESEARCH_GAPS.md`.

## Coverage

- **Accelerated by HyperQC's own kernels:** closed-shell DF-MP2 energies (fully) and
  closed-shell CCSD / DF-CCSD (the particle-particle ladder only). Nothing else.
- **Delegated:** RHF, UHF and RKS above a measured size run on GPU4PySCF when it is installed.
  UKS and other SCF variants go through the same wrapper but are not covered by tests.
- **Everything else runs on stock PySCF** and `hyperqc.accelerate()` says so with a warning:
  open-shell MP2 and CC, (T), gradients and Hessians, EOM-CC, TDDFT, CASSCF, periodic systems.
- Complex orbitals, periodic density fitting, AO-direct CCSD and user-supplied MP2 integral
  files fall back to PySCF.
- The universal backend (`hyperqc.get_backend().einsum`) handles pairwise contractions and
  basic linear algebra; there is no accelerated FFT, sparse or eigensolver layer beyond what
  CuPy provides, and no general task-graph executor.

## Performance

- **Everything was measured on one machine** (Ryzen 5 7235HS, RTX 3050 Laptop 6 GB, WSL2).
  The thresholds that are constants rather than calibration outputs (SCF delegation at 200 / 60
  basis functions, the single-BLAS-thread rule below 1000 basis functions, the CCSD routing
  threshold) may be wrong elsewhere. On a GPU with fast FP64 most crossovers move.
- **Start-up cost.** The first accelerated calculation of a process initialises CUDA, cuBLAS
  and the GPU kernels and page-locks its staging buffers: measured 1.7 to 2.6 s more than a
  warm call for DF-MP2 on four systems (naphthalene/cc-pVTZ 3.3 s against 1.3 s), and 3.9 s
  more in one of the eight runs. One medium-sized calculation in a fresh
  process can therefore be slower with HyperQC than with PySCF although its warm time is
  shorter. A job that `device="auto"` routes to PySCF no longer initialises CUDA, but still
  costs about 0.8 s more than PySCF alone in a fresh process (2.4-2.6 s against 1.6-1.9 s).
  The hardware profile is not cached between processes (`DECISIONS.md`, D-073, D-074).
- **CCSD is still CPU-bound.** With the ladder on the GPU, the `ovvv` and `voov` terms on the
  CPU are about 80 % of an iteration; the GPU idles most of the time. The speed-up over PySCF is
  correspondingly modest (see `BENCHMARK_RESULTS.md`).
- **The GPU runtime counts against PySCF's `max_memory`.** CuPy, the CUDA context and cuBLAS
  add about 0.4 GB of resident memory, and PySCF subtracts the resident set from `max_memory`
  when it sizes the blocks of the CCSD terms that stay on the CPU. With a tight limit those
  terms slow down. HyperQC warns once per calculation when the resident memory has reached
  `max_memory` and records the smallest headroom in `hyperqc_info["memory"]`; it does not warn
  about a merely small headroom and does not compensate (`docs/performance_tuning.md`,
  section 3).
- **CCSD ladder integrals must fit in VRAM.** The fast (symmetric) plan needs `2 P^2` numbers,
  `P = nvir (nvir + 1) / 2`: roughly 215 virtual orbitals in float32 and 180 in float64 on a
  6 GB card. The block plan reaches further for DF-CCSD at about four times the float64 cost
  per call. Beyond that PySCF runs, with a warning. There is no out-of-core ladder.
- **DF-MP2 integrals are generated on the CPU** (libcint) and are about 60 % of the
  `balanced`-mode time for the larger benchmark systems.
- **The host is a laptop running a desktop session.** Benchmark scatter of several percent is
  normal; the reports list minimum and maximum next to the median.
- **Multi-GPU is untested.** The configuration accepts several devices; only one was ever
  present.

## Precision

- `balanced` and `experimental_fast` exist for DF-MP2 and the CCSD ladder only. For SCF the
  precision argument is accepted and has no effect: SCF always runs in float64.
- The float32 error bound of DF-MP2 is extrapolated from a sample of pairs; it is designed to
  be pessimistic but it is a statistical statement, not a proof.
- `experimental_fast` does not control its error. It reports it.
- TF32 and emulated FP64 are not used.

## Platform

- Developed and tested under WSL2 (Ubuntu 24.04, Python 3.12, CUDA 12 wheels). Native Windows
  and macOS have not been tested; GPU4PySCF has no Windows wheel.
- Under WSL2 an over-committed GPU does not report out-of-memory but becomes very slow. HyperQC
  plans against a VRAM budget and returns cached memory to the driver, but other processes on
  the card can still push it over.
- PySCF's wheels bundle an OpenBLAS that selects slow kernels on recent AMD CPUs unless
  `OPENBLAS_CORETYPE` is set before Python starts (`hyperqc doctor` reports this;
  `docs/performance_tuning.md`).
- `gpu4pyscf-libxc-cuda12x` 0.9.0 crashes on hybrid functionals with GPU4PySCF 1.9.3; use 0.8.1.
- With the pip-installed CUDA libraries, cuTENSOR can only be imported after HyperQC's
  pre-load (`_cuda_env.py`). GPU4PySCF used outside HyperQC falls back to `cupy.einsum`
  (measured 1.02 to 1.38 times slower) unless the script does the same pre-load
  (`docs/installation.md`). The pre-load has only been tested with CuPy 14.2 and
  `cutensor-cu12` 2.9.

## Packaging

- Not published to PyPI. `pip install -e .` from a checkout is the only tested way to install;
  no wheel has been installed on a second machine.
- No continuous integration has run. `.github/workflows/ci.yml` describes a CPU-only job and
  has never been executed.
