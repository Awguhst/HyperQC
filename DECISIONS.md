# Decision log

Significant engineering decisions, each with the evidence it rests on. Numbers were measured on
the reference machine (`reports/hardware_profile_wsl.md`) unless a source is given. The
research-level rationale is in `research/ARCHITECTURE_DECISIONS.md`.

Status: **adopted**, **rejected**, or **open** (decided for now, to be revisited).

## Integration with PySCF

### D-001 Adapters are subclasses of PySCF classes; nothing is patched globally (adopted)
`hyperqc.accelerate(obj)` returns a view of the object as a HyperQC subclass
(`pyscf.mp.dfmp2.DFRMP2` → `hyperqc.adapters.mp.DFRMP2`) that overrides only the expensive
steps (`ao2mo`, `init_amps`). Everything else (frozen orbitals, density matrices, `to_gpu`)
is inherited, and `to_pyscf()` returns the stock object.
Alternative considered: replacing functions inside `pyscf.lib` or `numpy`. Rejected because it
changes behaviour for code that never asked for it and cannot be made safe across PySCF versions.

### D-002 Unsupported objects are returned unchanged, with a warning (adopted)
`accelerate()` on a method without an adapter returns the same object and emits
`HyperQCFallbackWarning`; the fallback is also recorded in `performance_report()`.
A silent fallback would let a user believe a calculation was accelerated.

### D-003 SCF is delegated to GPU4PySCF, not reimplemented (adopted; crossover still to be measured)
GPU4PySCF's direct and density-fitted J/K builds are mature CUDA kernels. Its integral
kernels are float64 and a reduced-precision path would mean new CUDA integral code
(`research/EXISTING_IMPLEMENTATIONS.md` §2). HyperQC therefore wraps an SCF object, runs
GPU4PySCF when it is installed and the system is large enough, and otherwise runs PySCF.
Open: the size threshold in `adapters/scf.py` is a placeholder until the `scf` benchmark
suite has been run.

### D-004 Small DF-MP2 jobs are handed to PySCF's own loop (adopted)
HyperQC's streamed pipeline has a fixed cost of 0.05-0.1 s per calculation. Measured warm
times (PySCF vs HyperQC `auto` before this rule): water/cc-pVDZ 0.007 vs 0.045 s,
water/cc-pVTZ 0.03-0.1 vs 0.12-0.15 s, benzene/cc-pVDZ 0.15 vs 0.15 s, water5/cc-pVTZ
0.85 vs 0.55 s, water10/cc-pVDZ 1.7 vs 0.9 s. Break-even is where the pair GEMMs amount to
about 1.5e9 FLOP, i.e. 0.02 s at the calibrated CPU rate. Below that, `device="auto"` calls
the inherited PySCF code and records the decision (no warning: nothing is unsupported).
An explicit `device="cpu"|"cuda"|"hybrid"` is always honoured. `tuning['mp2_upstream_below_s']`.

## Measurement and scheduling

### D-010 Calibration reports sustained means, not the best of N (adopted)
Best-of-N timing of float64 GEMM on the laptop GPU over-reported its rate; the mean over a
sustained run is what a long contraction gets. Calibrated values: CPU float64 GEMM
89.9 GFLOP/s, GPU float64 130.4, GPU float32 3752, CPU float32 175.9; host-to-device
12.4 GiB/s pinned and 4.4 pageable.

### D-011 The cost model learns from its own timings, within bounds (adopted)
Predictions are corrected by an exponentially weighted ratio of observed to predicted time.
After tiny contractions (dominated by first-call compilation) had driven the GPU correction
to about 3000×, three guards were added: observations of operations predicted below 20 ms are
ignored, one observation moves the factor by at most 2×, and the factor stays within
[0.25, 4].

### D-012 Hybrid work is shared through a double-ended queue (adopted)
Blocks are sorted by size; the GPU takes from the large end, the CPU from the small end, until
they meet. The split therefore follows the devices' actual speeds, including thermal
throttling and other load, instead of a precomputed ratio. The cost model is used only to
decide whether a second device is worth starting (`hybrid_min_gain`) and, for diagnostics, to
predict the split: anthracene/cc-pVTZ DF-MP2 predicted 64.8 % of the pair work on the GPU,
measured 65.2 %.

### D-013 The GPU driver thread waits by polling, not by spinning (adopted)
`stream.synchronize()` spins on a CPU core. During concurrent execution that cost the CPU
GEMM a third of its throughput: 24.9 GFLOP/s with a spinning wait, 37.9 with event polling at
an adaptive interval (`hardware/calibration.py: gpu_wait`). Measured concurrent throughput
with polling: 160.9 GFLOP/s combined, a 1.28× gain over the better single device for float64.

### D-014 BLAS pools are limited to physical cores; OpenMP pools are left alone (adopted)
With all 8 hardware threads, pthreads OpenBLAS factorised a 1434² matrix in 0.14-0.87 s,
erratically; with 4 threads, 0.03-0.05 s every time. libcint, in contrast, was as fast with 8
OpenMP threads as with 4. `limit_blas_threads()` wraps the adapter's linear algebra.
`OMP_WAIT_POLICY=passive` was tried and did not help.

### D-015 The thread-pool controller is cached (adopted)
Constructing a `threadpoolctl` controller scans the process' shared libraries (6 ms). Three
per calculation was a quarter of a small job. The controller is rebuilt only after further
modules have been imported.

### D-016 The calibration cache key contains only stable hardware facts (adopted)
The first key hashed the list of loaded BLAS libraries, which depends on import order, so most
processes recalibrated (21 s cold start). The key is now CPU model, core counts, RAM rounded
to GiB, OS, NumPy version and GPU names.

## Memory

### D-020 Budgets and explicit tiles, not unified memory (adopted)
CUDA managed-memory oversubscription is not available under WSL2 (literature review §7).
Every large tensor is a `TiledTensor` with a home tier (VRAM, RAM or a memory-mapped file)
chosen against a budget; kernels address it tile by tile and a least-recently-used device
cache holds the tiles in use. A GPU out-of-memory error inside a kernel is caught, the
remaining blocks continue on the CPU and the fallback is reported.

### D-021 The fitted DF tensor takes at most 35 % of free VRAM as its home (open)
The kernels that consume the tensor need workspace of their own. The fraction is a
conservative choice that has not been tuned.

## Precision

### D-030 Float64 is the default; reduced precision is opt-in and verified (adopted)
`precision="strict"` computes everything in float64. `"balanced"` runs the DF-MP2 pair GEMMs
in float32 with the energy accumulated in float64, then recomputes sampled rows of sampled
pairs in float64, turns the observed error into a bound on the total energy and compares it
with the policy tolerance (1e-6 Eh × max(1, |E_corr|)). If the bound exceeds the tolerance the
whole step is repeated in float64 and `HyperQCPrecisionWarning` is raised.
`"experimental_fast"` relaxes the tolerance to 1e-4 Eh and does not revert.
Measured: anthracene/cc-pVTZ, |ΔE| = 4.3e-8 Eh, verified bound 1.1e-6 Eh.

### D-031 Reduced precision is skipped when float64 is already fast (adopted)
Verification costs a few tens of milliseconds. When the float64 pair stage is predicted to
take less than 0.25 s, `balanced` runs in float64 (`tuning['mp2_fp32_min_seconds']`).

### D-032 TF32 is not used (rejected)
Tensor-Core TF32 GEMM gave a relative error of 2.9e-4 on this GPU, three to four orders of
magnitude above float32 rounding, and no quantum-chemistry literature supports it.

### D-033 The fit accumulates in float64 even when the result is stored in float32 (adopted)
Partial sums of `(ia|P) W^T` over fitting-function blocks can be much larger than the result
when the metric is ill-conditioned, so the streamed fit keeps a float64 accumulator and rounds
once at the end.

## DF-MP2 kernel

### D-040 Pair blocks with a fused reduction kernel (adopted)
GPU4PySCF 1.9.3 evaluates one occupied pair at a time from Python, with two blocking scalar
reads per pair. HyperQC forms a rectangle of pairs with one GEMM and reduces it with one
CUDA kernel (denominator in double, sums in double), reading results back once at the end.

### D-041 The CPU pair kernel is chosen by measurement (adopted)
PySCF's `libmp.MP2_contract_d` reached 40-61 GFLOP/s with AVX2 BLAS kernels but 15-30 with the
kernel PySCF's bundled OpenBLAS selects by default on this CPU; a batched NumPy kernel reached
30-55 regardless. The first blocks try both and the faster one does the rest.

### D-042 The metric fit is streamed inside the integral loop (adopted)
With the Cholesky factor, block `P` of the raw integrals only contributes to columns `≥ P` of
the fitted tensor, so each transformed block is folded in immediately through one cuBLAS call
on a column window. The fit overlaps with libcint instead of following it. anthracene/cc-pVTZ:
integral stage about 2.0 s → about 1.6 s. Used when the tensor lives in VRAM; otherwise the fit is done
tile by tile afterwards.

### D-043 Three-centre integrals stay on libcint (open)
After D-042 libcint is about 60 % of the float32-mode time (1.0-1.2 s of 1.9-2.2 s for
anthracene/cc-pVTZ). GPU4PySCF's GPU integral generator produces the same integrals in
roughly 0.4-0.9 s there including its set-up (by its own timers), but only through internal interfaces that return a compressed
Cartesian layout and have changed between its releases. Depending on them was judged too
fragile for the possible gain of about 0.5 s; a hybrid CPU+GPU integral build is listed in
`research/RESEARCH_GAPS.md`.

## Environment

### D-050 Development and benchmarks run under WSL2; nothing is installed system-wide (adopted)
GPU4PySCF publishes no Windows wheel, so a fair comparison needs Linux. All packages live in
a virtual environment; CUDA 12.9 libraries come from pip wheels inside it.

### D-051 The BLAS kernel problem is reported, not silently worked around (adopted)
PySCF's manylinux wheels bundle OpenBLAS 0.3.3, which does not recognise this CPU and selects
SSE3-era "Barcelona" kernels. `OPENBLAS_CORETYPE=Haswell`, set before Python starts, restores
AVX2 kernels. `scripts/wsl_run.sh` sets it for development, `hyperqc doctor` reports it, and
the benchmarks include PySCF both ways so that HyperQC is compared with the stronger baseline.

### D-052 One process per benchmark case (adopted)
Importing GPU4PySCF replaces CuPy's memory allocator for the whole process, and BLAS kernels
are selected when the library loads, so engines cannot share a process without affecting each
other.

### D-053 GPU4PySCF is not charged for re-evaluating the Hartree-Fock energy (adopted)
The DF-MP2 benchmark discards the SCF's fitting tensor so that no engine benefits from it.
GPU4PySCF's `kernel()` then rebuilds it to recompute the HF energy (1.7 s for
anthracene/cc-pVTZ), which PySCF and HyperQC do not do. The benchmark gives GPU4PySCF the
reference energy instead, so only the correlation step is timed for every engine. Numbers
quoted before this correction overstated HyperQC's advantage and are not used anywhere.
