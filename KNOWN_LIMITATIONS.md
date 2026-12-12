# Known limitations

What does not work, works only partly, or has only been measured in a narrow setting. The
status of every method is in `COMPATIBILITY.md`; open research questions are in
`research/RESEARCH_GAPS.md`.

## Coverage

- **Accelerated by HyperQC's own kernels:** closed-shell DF-MP2 energies (fully) and
  closed-shell CCSD / DF-CCSD (in every iteration the particle-particle ladder, the `(ov|vv)`
  terms and one of the two `(vo|ov)` chains on the GPU; the rest of the iteration on the CPU
  in code adapted from PySCF; integral transformation and (T) are PySCF's). Nothing else.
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
  basis functions, the single-BLAS-thread rules for SCF and CCSD, the CCSD routing thresholds
  and the start-up cost of CUDA they assume) may be wrong elsewhere. On a GPU with fast FP64
  most crossovers move.
- **Start-up cost.** The first accelerated calculation of a process initialises CUDA, cuBLAS
  and the GPU kernels and page-locks its staging buffers: 1.8 to 2.3 s more than a warm call
  for DF-MP2 in the final benchmark round. One calculation in a fresh process can therefore
  be slower with HyperQC than with PySCF although its warm time is shorter (DF-MP2 on
  benzene/cc-pVTZ: 2.2 s against 0.6 s). A job that `device="auto"` routes to PySCF does not
  initialise CUDA, but HyperQC reads the hardware profile and its calibration before it
  decides: a small SCF took 1.0 to 1.2 s in a fresh process against 0.3 to 0.8 s for tuned
  PySCF. The hardware profile is not cached between processes (`DECISIONS.md`, D-073, D-074).
- **CCSD: the CPU part and the integral transformation limit it.** With the ladder, the
  `(ov|vv)` terms and one `(vo|ov)` chain on the GPU, an iteration of naphthalene/cc-pVDZ
  waits for the CPU part (4.3 to 4.4 s; the GPU needs 3.7 s), and for conventional integrals
  PySCF's integral transformation is about half of the step at that size (`DECISIONS.md`,
  D-080). The smallest benchmark system is left to PySCF and is slower than tuned PySCF
  (0.64 s against 0.53 s).
- **The GPU terms of CCSD must fit in VRAM next to the ladder.** Their integrals and work
  arrays take 1.2 GiB for naphthalene/cc-pVDZ (24 occupied, 146 virtual orbitals), the
  largest system measured. By the sizes the planner uses, 26 occupied and 150 virtual
  orbitals still fit on the 6 GB card of the reference machine and 28 and 155 do not
  (computed, not run). Then PySCF's `update_amps` runs beside the GPU ladder, with a warning:
  the division that gained 1.1 to 1.8 times for conventional CCSD before D-080. There is no
  blocked plan for these terms.
- **Float32 increments bring no speed-up for CCSD** on the reference machine: the ladder is
  not what limits the iteration. Where VRAM is short, `balanced` gives the memory to the
  other GPU terms and runs the ladder in float64 (D-081).
- **The divided CCSD update is tied to PySCF 2.15.1.** The CPU part is adapted from that
  release's `pyscf.cc.ccsd.update_amps`. With any other source of `update_amps` or
  `_add_ovvv_` (another release, a patched installation, a PySCF class with its own
  `update_amps`) PySCF's function runs beside the GPU ladder, with a warning: the division
  before D-080. No other PySCF release has been tried, so it is not known which of them
  have the same two functions. `tests/test_ccsd_terms.py` compares the update term by term
  with the installed PySCF and tells how to enable it for a new release (D-082).
- **The GPU runtime counts against PySCF's `max_memory`.** A process that has run an
  accelerated CCSD holds about 0.7 GB more resident memory than PySCF alone, and PySCF
  subtracts the resident set from `max_memory` when it sizes the blocks of the CCSD terms that
  stay on the CPU (HyperQC's CPU part keeps PySCF's rule). With a tight limit those terms
  slow down. Conventional CCSD on naphthalene/cc-pVDZ at 3000 MB took 108 to 159 s in
  single runs, where PySCF alone took 226 s; at 4000 MB it took 111 and 119 s
  against 240 s. A second calculation in the same process finds less headroom than the
  first. HyperQC
  warns once per calculation when PySCF's blocks fall below an eighth of the virtual orbitals
  and records the smallest block in `hyperqc_info["memory"]`; it does not change the limit
  (`docs/performance_tuning.md`, section 3; `DECISIONS.md`, D-078).
- **CCSD ladder integrals must fit in VRAM.** The fast (symmetric) plan holds `2 P^2` numbers,
  `P = nvir (nvir + 1) / 2`, and needs `3 P^2` while it is built: by the planner's conditions
  roughly 150 to 160 virtual orbitals in float64 and 185 to 190 in float32 within the
  4.07 GiB budget of the 6 GB card (computed; the largest system run has 146). An earlier
  version of this file gave 180 and 215, from the steady-state size alone. The block plan
  reaches further for DF-CCSD at about four times the float64 cost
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
- The package metadata allows PySCF 2.8 or later and Python 3.10 to 3.12. Only PySCF 2.15.1
  with Python 3.12 has been run.
- Under WSL2 an over-committed GPU does not report out-of-memory but becomes very slow. HyperQC
  plans against a VRAM budget and returns cached memory to the driver, but other processes on
  the card can still push it over.
- PySCF's wheels bundle an OpenBLAS that selects slow kernels on recent AMD CPUs unless
  `OPENBLAS_CORETYPE` is set before Python starts (`hyperqc doctor` reports this;
  `docs/performance_tuning.md`).
- `gpu4pyscf-libxc-cuda12x` 0.9.0 crashes on hybrid functionals with GPU4PySCF 1.9.3; use 0.8.1.
- With the pip-installed CUDA libraries, cuTENSOR can only be imported after HyperQC's
  pre-load (`_cuda_env.py`). GPU4PySCF used outside HyperQC falls back to `cupy.einsum`
  (up to 1.38 times slower in 16 of the 17 benchmark cases, 1.10 times faster in one) unless
  the script does the same pre-load (`docs/installation.md`). The pre-load has only been tested with CuPy 14.2 and
  `cutensor-cu12` 2.9.

## Packaging

- Not published to PyPI. `pip install -e .` from a checkout is the only tested way to install;
  no wheel has been installed on a second machine.
- No continuous integration has run. `.github/workflows/ci.yml` describes a CPU-only job and
  has never been executed.
