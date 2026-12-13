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

### D-003 SCF is delegated to GPU4PySCF above a measured size, not reimplemented (adopted)
GPU4PySCF's direct and density-fitted J/K builds are mature CUDA kernels. Its integral
kernels are float64 and a reduced-precision path would mean new CUDA integral code
(`research/EXISTING_IMPLEMENTATIONS.md` §2). HyperQC therefore wraps an SCF object, runs
GPU4PySCF when it is installed and the system is large enough, and otherwise runs PySCF under
the thread budget of D-064. The thresholds were measured against thread-governed PySCF
(warm, DF, seconds PySCF / GPU4PySCF):

| | N_ao | RHF | | N_ao | RKS-B3LYP |
|---|---:|---|---|---:|---|
| benzene/def2-SVP | 114 | 0.43 / 0.68 | water/def2-TZVPP | 59 | 0.68 / 0.77 |
| water5/def2-SVP | 120 | 0.46 / 0.77 | water5/def2-SVP | 120 | 5.5 / 2.0 |
| benzene/def2-TZVPP | 222 | 2.1 / 1.7 | benzene/def2-TZVPP | 222 | 13 / 4.3 |
| water10/def2-SVP | 240 | 4.9 / 3.6 | | | |
| water5/def2-TZVPP | 295 | 2.6 / 2.2 | | | |

Hence delegation from 200 basis functions for Hartree-Fock and from 60 for DFT
(`DELEGATE_MIN_NAO`, `DELEGATE_MIN_NAO_DFT` in `adapters/scf.py`; `tuning['scf_delegate_min_nao']`
overrides both). The thresholds are specific to this machine; they are not derived from the
calibration yet.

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
to GiB, OS, NumPy version and GPU names. Since D-074 it is computed without initialising CUDA.

### D-074 The calibration key and the routing of small jobs do not initialise CUDA (adopted)
Looking up the calibration needed the full hardware profile, and the profile probed the GPU
through CuPy: every process that touched HyperQC paid for a CUDA context (about 1.5 s and
0.4 GB of resident memory), including jobs that `device="auto"` then handed to PySCF. D-063
claimed the opposite; that claim was wrong until this change. `machine_fingerprint()` now
builds the same key (verified identical: the existing calibration file is found) from the CPU,
the memory size and `nvidia-smi`'s device list, and the full profile is only built when a GPU
path is actually taken. The profile also looked for nine compilers on `PATH`, which costs
0.6 s under WSL2 because `PATH` contains the Windows directories; that lookup now happens
only for the full profile that `hyperqc hardware` writes. (The component times in this paragraph
were measured on battery and are indicative; the totals below were measured on mains.)
Measured on mains power, fresh process, CCSD of a small molecule that `auto` routes to PySCF
(three runs each): PySCF alone 1.6-1.9 s; HyperQC before 3.8-5.2 s with CuPy imported and
551 MB resident; after 2.4-2.6 s, CuPy not imported, 182 MB resident. About 0.8 s of
start-up remains and has not been broken down.
The SCF adapter had the same flaw in another place: it asked whether GPU4PySCF can be
imported before it looked at the size of the system, so an SCF that `auto` keeps on PySCF
still loaded GPU4PySCF, CuPy and the CUDA libraries (first run of a process 1.8 s for
water/def2-TZVPP DF-RHF against 0.3 s for PySCF and 0.8 s with `device="cpu"`; 0.52 GiB
resident against 0.13 GiB). The size check now comes first
(`test_small_scf_in_auto_mode_does_not_import_gpu4pyscf`).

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

### D-073 The blocks of the integral stream are capped at 64 MiB (adopted)
The CPU-to-GPU stream of three-index integrals stages every block in page-locked host memory
(two slots). Blocks held up to 512 auxiliary functions, which is 0.3 to 1.3 GB per slot for
the benchmark systems, and page-locking costs about 2.7 s per GiB on this machine (pageable
first-touch: 0.8-0.9 s per GiB; both measured on battery, so indicative). The first DF-MP2
call of a process therefore spent 1.3 s (benzene/cc-pVTZ) to several seconds locking memory
that a warm call reuses. Blocks are now
limited to `tuning['ovl_stream_block_bytes']` (64 MiB). A scan on naphthalene/cc-pVTZ (taken on
battery, so only the trend counts): first call 9.4 s without the cap, 5.5 s at 128 MiB, 5.2 s
at 64 MiB, 4.8 s at 32 MiB, 4.7 s at 16 MiB; warm calls 1.4-1.6 s for every setting.
Together with D-074, on mains power, first call of a process, old against new code (two runs
each; warm times unchanged):

| | old | new |
|---|---|---|
| benzene/cc-pVTZ | 4.5, 5.1 s | 2.5, 4.2 s |
| naphthalene/cc-pVTZ | 6.2, 6.3 s | 3.3, 3.4 s |
| coronene/cc-pVDZ | 8.2, 8.4 s | 5.7, 6.2 s |
| anthracene/cc-pVTZ | 8.2, 8.4 s | 5.5, 5.8 s |

What remains of the first-call cost is mostly the CUDA context, cuBLAS start-up and kernel
compilation.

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

### D-077 GPU4PySCF is benchmarked with cuTENSOR loaded, and as installed (adopted)
With the pip wheels of this environment (CuPy 14.2, `cutensor-cu12` 2.9) a plain Python
process cannot import `cupyx.cutensor`: the loader does not find `libcutensor.so.2` /
`libcutensorMg.so.2`. GPU4PySCF then sets its contraction engine to `cupy.einsum` and prints
one warning line. HyperQC pre-loads the two libraries in its own processes
(`_cuda_env.py`), so every GPU4PySCF calculation started *through* HyperQC had cuTENSOR, and
every GPU4PySCF calculation started by the benchmark worker did not. Found on 2026-12-11
because HyperQC's delegated DF-RHF runs were 1.2 to 1.36 times faster than GPU4PySCF called
directly, with identical iteration counts and energies, which delegation cannot explain; the
resident memory differed too (1.43 GiB against 0.76 GiB: cuTENSOR).
All GPU4PySCF records measured until then were discarded. The worker now performs the same
pre-load for the GPU4PySCF engines, `gpu4pyscf@stock` keeps the installation as it is (and
PySCF's stock BLAS kernels), every record stores the contraction backend GPU4PySCF reports,
and ratios are taken against the faster configuration. Measured in the final round (warm
medians, as installed / with cuTENSOR): DF-MP2 float64 0.56 / 0.50 s (benzene/cc-pVTZ) to
8.11 / 6.79 s (anthracene/cc-pVTZ), 1.02 to 1.29 times; DF-RHF 0.73 / 0.69 s
(water5/def2-SVP) to 18.1 / 13.4 s (water10/def2-TZVPP), 1.07 to 1.38 times; DF-RKS/B3LYP
0.75 / 0.69 s (water/def2-TZVPP) to 32.6 / 28.3 s (vitamin C/def2-TZVPP), 0.91 to 1.15 times
(one case, water5/def2-SVP, was faster without cuTENSOR: 2.05 / 2.25 s, its two cuTENSOR runs
being 2.09 and 2.41 s); conventional CCSD 1.00 to 1.03 times. With cuTENSOR loaded on both
sides, HyperQC's delegated SCF takes the same time as GPU4PySCF (HyperQC / GPU4PySCF, DF-RHF:
1.47 / 1.40 s, 11.2 / 11.4 s, 13.6 / 13.4 s; DF-RKS: 2.38 / 2.25 s, 4.00 / 3.97 s, 28.3 /
28.3 s).
The lesson is the one of D-053 and D-071: a baseline has to be run in the state its own
documentation recommends, and the harness has to record enough to show that it was.

### D-054 `gpu4pyscf-libxc-cuda12x` 0.9.0 is excluded (adopted)
With 0.9.0, GPU4PySCF 1.9.3 crashes with a segmentation fault in `libgdft.GDFT_xc_gga` for
hybrid functionals (`hyb_gga_xc_b3lyp`; LDA and GGA functionals work), with or without HyperQC
loaded. 0.8.1 works. `scripts/setup_env.sh` pins 0.8.1, the `gpu4pyscf` extra excludes 0.9.0,
and `hyperqc doctor` reports the broken combination.

## Self-consistent field

### D-064 PySCF SCF runs with one BLAS thread below 1000 basis functions (adopted)
NumPy and SciPy bring their own pthread OpenBLAS pools (8 threads here), which run next to
PySCF's OpenMP pool and oversubscribe the 4 cores. Measured, DF-RHF, default against one BLAS
thread: water5/def2-SVP 4.8 s -> 0.5 s, water10/def2-SVP 11.6 -> 4.6 s, vitamin C/def2-TZVPP
about 29 -> 20 s; DF-RKS/B3LYP: water5/def2-SVP 11.5 -> 5.5 s, benzene/def2-TZVPP 21 -> 13 s.
`threadpoolctl` reproduces the effect of `OPENBLAS_NUM_THREADS=1` inside the process, so the
SCF adapter applies it around `kernel()` and restores the pools afterwards. The 1000-function
limit is a guess (above it threaded diagonalisation should pay); it was not reached on this
machine (`research/RESEARCH_GAPS.md`). PySCF's DF-MP2 gains less from the same setting: 1 % to
22 % in the `mp2` suite (water10/cc-pVDZ 1.53 -> 1.19 s, naphthalene/cc-pVTZ 2.75 -> 2.41 s,
anthracene/cc-pVTZ 8.32 -> 7.55 s, benzene/cc-pVTZ unchanged), which is why the benchmark
reports carry that configuration as a separate PySCF engine ("tuned"). CCSD gains up to a
factor of 2.6 on small systems (D-079). An earlier version of this entry said that DF-MP2 and
CCSD are not affected; that was an assumption, and the measurements contradict it for both.

## Coupled cluster

### D-060 Only the particle-particle ladder of CCSD is replaced (adopted; more terms since D-080)
Profile of one PySCF iteration, naphthalene/cc-pVDZ (24 occupied, 146 virtual): the ladder
`sum_cd tau_ij^cd (ac|bd)` takes 5 s of 18 s with conventional integrals and 10-13 s of 20-23 s
with density fitting. It enters through one method of the integral object
(`eris._contract_vvvv_t2`), so it can be replaced for one object without touching PySCF. The
adapters subclass `ccsd.CCSD` and `dfccsd.RCCSD`; everything else, including DIIS, (T) and the
lambda equations, is PySCF's code.

### D-061 Work is divided by term: ladder on the GPU, other terms concurrently on the CPU (adopted; extended by D-080)
The ladder enters the amplitude update linearly, so `update_amps` starts it on the GPU, lets
PySCF compute the update without it, and adds `H / D` afterwards (exact; verified against
PySCF's `update_amps` to 1e-12). The float64 ladder takes about 1.2 s on the GPU and is hidden
behind roughly 10 s of CPU work per iteration. Splitting the *ladder itself* across both
devices was not done: the CPU is already fully occupied.

### D-062 Reduced precision for CCSD is an increment scheme, not "FP32 then one FP64 iteration" (adopted)
`balanced` keeps a float64 reference `H(tau_ref)` (initially the exact `H(0) = 0`) and evaluates
only `H32(tau - tau_ref)` in float32. After each call a fixed sample of 48 `(a, b)` index pairs
is recomputed in float64 on the host; when the float32 error exceeds 1e-3 of the change of `H`
since the previous call, the call is redone in float64 and becomes the new reference. Measured
on water dimer and water/cc-pVDZ: 1-2 float64 evaluations in 15 iterations, final energies
within 1e-12 Eh and amplitudes within 1e-11 of the float64 calculation. `experimental_fast`
never takes a reference; its error (about 1e-9 Eh on the same systems) is measured and
reported, not controlled.

### D-063 Small CCSD jobs stay on PySCF (adopted; thresholds measured in D-079)
Below a threshold of ideal CPU time per ladder evaluation, `device="auto"` uses PySCF: the
device path costs two PCIe copies per iteration, the one-time construction of the device
integrals and, once per process, the start-up of CUDA. The decision is taken from the
calibrated CPU rate before CUDA is initialised (true since D-074; before that, loading the
calibration itself initialised CUDA). The first threshold, 0.05 s of contraction time for
both kinds of integrals, was an estimate. D-079 replaced it by a measured one for
conventional integrals and a much lower one for density-fitted integrals, where the estimate
had left jobs on PySCF that the GPU ladder runs up to ten times faster.

### D-065 The ladder integrals are stored as W+ and W- on the device when they fit (adopted)
With `W+-[(c>=d),(a>=b)] = ((ac|bd) +- (ad|bc))/2` the ladder is two GEMMs on packed pair
indices at half the floating point operations of the plain contraction, with no per-iteration
unpacking. Measured for 146 virtuals, 300 occupied pairs: 1.15 s per float64 call against 4.8 s
for the block formulation that assembles `(ac|bd)` from the DF tensor in every call (and
0.25 s per float32 call for either). The symmetric plan needs `2 P^2` elements in steady state
and `3 P^2` while it is built (`P = nvir (nvir+1)/2`); the block plan is the fallback for larger
virtual spaces.

### D-066 CCSD is not delegated to GPU4PySCF (adopted)
GPU4PySCF 1.9.3 has an integral-direct float64 CCSD without density fitting, (T) or lambda
equations. On this card it is slower than PySCF on the CPU at every size measured. Final
round, whole CCSD step, warm, seconds (GPU4PySCF with cuTENSOR / as installed / best PySCF
configuration): water/cc-pVTZ 16.4 / 16.5 / 0.53, benzene/cc-pVDZ 51.5 / 52.6 / 18.5,
naphthalene/cc-pVDZ 292 / 299 / 226 (single runs). The first measurements behind this entry
were taken without cuTENSOR (D-077); loading it changes GPU4PySCF's CCSD by 0 to 3 %, so the
decision stands. Its naphthalene energy differs from PySCF's by 1.5e-4 Eh in both
configurations after the same 11 iterations, while the two smaller systems agree to 1e-12 Eh;
the cause was not investigated. GPU4PySCF's CCSD is kept as a benchmark reference only.

### D-067 Cached device memory is returned to the driver when an engine goes away (adopted)
Under WSL2 an over-committed card does not raise out-of-memory: it pages into shared system
memory and slows down by an order of magnitude (a float32 ladder call went from 0.25 s to 3 s
when 1.8 GB of freed-but-cached pool blocks from a previous engine were still held). The ladder
engine frees the pool after building its integrals and when it is closed.

### D-068 The engine is built lazily and released by reference counting (adopted)
`ao2mo()` is also called by (T) and the density-matrix code, which never evaluate a ladder, so
the device integrals are built on first use. The engine refers to its `eris` object only
weakly: when `eris` is dropped the VRAM is released at once, without waiting for the garbage
collector. Its finaliser never blocks; an earlier version waited for its worker thread there
and deadlocked when the collector had already retired the thread.

### D-069 cuTENSOR is initialised on first use, not with the GPU backend (adopted)
The first cuTENSOR call makes about 0.7 GB of host memory resident (measured: 0.50 -> 1.21 GB
for the process; CuPy, the CUDA context and cuBLAS together are about 0.4 GB). The backend used
to run a cuTENSOR self-test when it was created. PySCF sizes the work blocks of its CCSD from
`max_memory` minus the resident set, so the self-test took memory away from the terms that
PySCF evaluates on the CPU. Measured back to back on mains power for conventional CCSD on
naphthalene/cc-pVDZ (`max_memory` = 3000 MB, 11 iterations, identical energies):

| | integral transformation | iterations | total |
|---|---|---|---|
| HyperQC, self-test at start-up (old) | 38 s | 273 s | 311 s |
| HyperQC, cuTENSOR on first use (new) | 52 s | 133 s | 185 s |
| PySCF | 36 s | 227 s | 263 s |

With the self-test, an iteration took 13-18 s until the resident set reached about 2.9 GB in
the fourth iteration and 27-29 s from then on: PySCF had no memory left and fell back to its
minimum block size. Without it the resident set stays below 2.8 GB and every iteration takes
10-12 s. (The integral transformation is PySCF's code in all three rows; its 36-52 s spread is
disk noise.) The MP2 and CCSD kernels never call cuTENSOR; the tensor backend probes it on its
first GPU `einsum`. The remaining 0.4 GB of the CUDA runtime still narrows PySCF's blocks when
`max_memory` is tight; HyperQC does not raise `max_memory` on the user's behalf
(`docs/performance_tuning.md`).

An earlier version of this entry quoted 411 s against 218 s from the benchmark suite. Those
two numbers were not comparable: the 411 s run overlapped a standby period and a switch to
battery power (D-072).

### D-070 The float64 verification sample is read in one sequential pass (adopted)
The sample `(a_k c|b_k d)` of the increment scheme needs scattered rows of the packed
integrals. Read as scattered selections from PySCF's HDF5 file that took 25 s for 146 virtuals
(48 samples); one sequential pass over the dataset that picks the entries on the way takes
about a second.

### D-071 Benchmarks give every engine the same in-memory integral state (adopted)
The reference SCF of a case is cached so that every engine starts from the same orbitals. The
engine that happened to fill the cache then still held the AO integrals of that SCF in memory,
the others did not; PySCF's conventional CCSD takes a different integral-transformation path
and sizes its blocks differently in the two situations. The worker now drops the integrals
and rebuilds them exactly when PySCF itself would keep them after an SCF (`_is_mem_enough`),
for every CPU engine, outside the timed region. The conventional-CCSD cases were re-run under
this rule; the density-fitted cases were not affected (their SCF fitting tensor was always
released).

### D-072 Benchmarks record the machine state and are not taken on battery (adopted)
During the measurements the laptop spent eight minutes in standby inside one case and then
ran on battery for an hour and a half (found afterwards in the operating system's battery
report). On battery, sustained CCSD runs were 30-50 % slower and short DF-MP2 runs about 10 %,
which is larger than most of the effects being measured; every record from that window was
discarded and measured again. The worker now stores the power source at the start and end of
a case, the fraction of power samples on battery, the suspended time (wall clock against
monotonic clock) and an all-core speed probe before and after; the suite runner waits for
mains power, repeats a case that lost it or slept, and the report states how many cases ran in
a normal state. The probe (NumPy `sin` on all hardware threads) scatters by about 10 % between
fresh processes, so it only shows gross changes.

### D-075 The CPU terms of an offloaded CCSD iteration keep their BLAS threads (superseded by D-079)
On battery, limiting NumPy's and SciPy's BLAS pools to one thread while PySCF computes the
CPU terms next to the GPU ladder looked like a 15-20 % gain (benzene/cc-pVDZ, four iterations).
On mains power it is not there. Whole CCSD step, HyperQC `strict`, pools untouched / 1 thread /
4 threads: benzene/cc-pVDZ density-fitted, three runs each, medians 16.3 / 16.5 / 16.2 s (all
nine runs 15.8-19.9 s); conventional 17.5 / 16.5 / 16.9 s (16.3-18.4 s); naphthalene/cc-pVDZ,
one run each, iterations only: density-fitted 147 / 142 / 138 s, conventional 133 / 133 /
138 s. The differences are inside the run-to-run scatter. `tuning['ccsd_blas_threads']`
exists for other machines; the default leaves the pools alone. The battery result is a
reminder of D-072: a power-limited CPU rewards fewer threads, a mains-powered one does not.
This entry limited the pools only around `update_amps`. D-079 found the cost outside the
amplitude equations and limits the pools for the whole step, by default.

### D-076 Benchmarks record a GPU speed probe before every case (adopted)
The same HyperQC case (anthracene/cc-pVTZ DF-MP2, `auto`) took 3.87 s in one session and
4.40 s in another while the CPU probe of D-072 was normal in both; the second session ran
while the battery was charging from 16 %. Nothing in the records could confirm or exclude a
throttled GPU. The suite runner now times an SGEMM (4096 squared) and a DGEMM (2048 squared)
in a process of its own before each case and stores both rates with the record
(`--no-gpu-probe` skips it); the report gives median and range and names cases more than
15 % below the median.

### D-078 An accelerated CCSD warns when `max_memory` squeezes PySCF's blocks (adopted)
In the `cc` suite the second conventional CCSD of a process was slower than the first
(naphthalene/cc-pVDZ, `max_memory` = 3000 MB: 176 s, then 199 s). Two consecutive runs in one
process with the resident memory traced at every iteration (mains power, 229 s and 228 s in
total) show why. PySCF sizes the blocks of `update_amps` from `max_memory` minus the resident
set. In the second run, iterations took 10-11 s while that left blocks of 28 or more of the
146 virtual orbitals, 14.5 s at 13, and 20-23 s at 5-8; in the first run 11-14 s at 31 or
more and 14-16 s at 15-20. The resident set grows by about 1.1 GB during the iterations, and
after the first run the process holds about 0.77 GB more than before it (0.5 GB anonymous
memory, 0.1 GB of mapped libraries, 0.1 GB of driver mappings): the GPU runtime, which PySCF
alone does not have, plus whatever the allocator keeps. The second run is 130 to 180 MB above
the first at the same iteration, which is enough to cross the edge. Nothing grows without
bound: the resident size after the second run is 65 MB above that after the first.
HyperQC does not raise `max_memory` for the user (the limit is theirs). It repeats PySCF's
block-size formula at every iteration, records the smallest block and headroom in
`hyperqc_info["memory"]`, and emits one `HyperQCPerformanceWarning` per calculation when the
block falls below an eighth of the virtual space (18 here: iterations are then 1.2 to 2 times
slower than with large blocks). The benchmark suites keep 3000 MB for every
engine; the `cc-memory` suite measures the same case at 4000 MB for PySCF and HyperQC.

### D-079 A CCSD step routed by HyperQC runs with one BLAS thread; routing thresholds from measured savings (adopted)
In the final benchmark round the smallest CCSD case, which `auto` hands to PySCF, took 1.85 s
with HyperQC and 0.53 s with PySCF under `OPENBLAS_NUM_THREADS=1`. Three series of
measurements followed (mains power, one process per series, whole CCSD step with a fresh
object per run, configurations alternating, medians in seconds).

*PySCF alone, BLAS pools untouched / one thread* (three runs each):

| | occ / virt | conventional | density-fitted |
|---|---:|---:|---:|
| water/cc-pVDZ | 4 / 19 | 0.25 / 0.31 | 1.08 / 1.10 |
| water/cc-pVTZ | 4 / 53 | 1.73 / 0.68 | 4.51 / 3.23 |
| water dimer/cc-pVDZ | 8 / 38 | 1.86 / 0.77 | 3.98 / 2.71 |
| methane/cc-pVTZ | 4 / 81 | 3.47 / 2.12 | 7.46 / 6.02 |
| formaldehyde/cc-pVTZ | 6 / 80 | 5.43 / 3.98 | 12.2 / 10.4 |
| butadiene/cc-pVDZ | 11 / 71 | 6.47 / 5.12 | 41.3 / 41.6 |
| water/cc-pVQZ | 4 / 110 | 8.53 / 6.80 | 20.8 / 18.1 |

*PySCF with one thread / GPU ladder with the pools untouched / GPU ladder with one BLAS thread
for the whole step* (two runs each):

| | conventional | density-fitted |
|---|---:|---:|
| water/cc-pVTZ | 0.63 / 1.68 / 0.57 | 2.91 / 1.71 / 0.68 |
| water dimer/cc-pVDZ | 0.67 / 1.88 / 0.63 | 2.64 / 1.94 / 0.82 |
| methane/cc-pVTZ | 2.32 / 2.42 / 1.48 | 5.27 / 2.06 / 1.12 |
| formaldehyde/cc-pVTZ | 4.01 / 4.23 / 3.02 | 10.9 / 3.93 / 2.86 |
| butadiene/cc-pVDZ | 5.48 / 5.45 / 4.57 | 44.4 / 5.84 / 4.30 |
| water/cc-pVQZ | 7.85 / 5.34 / 4.48 | 20.3 / 3.81 / 2.77 |
| benzene/cc-pVDZ | 18.7 / 15.8 / 14.6 | 39.5 / 15.7 / 14.7 |

Limiting the pools only around `update_amps` (the option of D-075) changed nothing in a third
series (water/cc-pVTZ 1.59 / 1.60 s, butadiene 5.69 / 5.79 s): the oversubscription costs its
time in the integral transformation, DIIS and the driver, not in the amplitude equations. The
first GPU call of a process took 2.83 s against 0.57 s warm, so starting CUDA costs about
2.3 s once per process.

Three consequences, all in `adapters/cc.py` and `kernels/ccsd.py`:

1. **One BLAS thread for the whole step** (`ao2mo` and iterations) whenever HyperQC chooses
   the route: the ladder is on the GPU, or `auto` hands the problem to PySCF as small.
   `tuning['ccsd_blas_threads']` changes the number; 0 leaves the pools alone. With
   `device="cpu"`, without a CUDA device, and after a fallback PySCF keeps its own
   configuration: its density-fitted ladder is a NumPy product, and one thread made it slower
   at benzene size (32.5 s with the pools untouched in the `cc` suite; with one thread 37.1 s
   there and 39.5 s and 35.0 s in two of the series here). This supersedes D-075.
2. **The routing estimate counts what PySCF's ladder costs**, not only the contraction: per
   evaluation `(nocc (nocc + 1) + 140) nvir^4` flop equivalents, where 140 stands for the
   unpacking of the packed integrals, plus `nvir^4 naux / 2` for the assembly of `(ab|cd)`
   with density fitting. With the 140 the conventional savings of the second table (PySCF
   with one thread minus GPU ladder with one thread: 0.06, 0.04, 0.84, 0.99, 0.91, 3.37,
   4.12 s) are 11 to 13 times the estimate from methane upwards (estimates 0.077, 0.083,
   0.077, 0.26, 0.32 s). The old estimate ranked butadiene (no gain) above water/cc-pVQZ
   (3.4 s gained).
3. **Thresholds where the saving equals the start-up of CUDA.** Conventional: 0.17 s
   (`tuning['ccsd_upstream_below_s']`, twelve times which is 2 s). No system was measured
   between 0.083 s and 0.26 s, so the value rests on the fit. Density-fitted: PySCF's ladder
   takes 34 to 330 times its estimate over a calculation (savings 2.2, 1.8, 4.2, 8.1, 40, 17.6,
   24.8 s), which no operation count explains; the threshold is 0.01 s
   (`tuning['ccsd_df_upstream_below_s']`), between the water dimer (estimate 0.007 s, 1.8 s
   saved) and water/cc-pVTZ (0.020 s, 2.2 s saved). `ccsd_upstream_below_s <= 0` switches the
   rule off for both.

Measured with the new defaults (PySCF with one thread / HyperQC `auto`, two runs each):
conventional water/cc-pVTZ 0.79 / 0.78, water dimer 0.89 / 0.75, methane 2.75 / 2.62,
formaldehyde 3.94 / 4.22, butadiene 5.09 / 5.19 (all five on PySCF), water/cc-pVQZ 7.63 / 4.56,
benzene 19.9 / 15.3; density-fitted water/cc-pVTZ 3.67 / 0.62, water dimer 2.55 / 2.50 (on
PySCF), methane 5.83 / 1.20, formaldehyde 9.57 / 2.87, butadiene 44.3 / 4.50, water/cc-pVQZ
19.6 / 2.83, benzene 35.0 / 14.6. The first `auto` call of that process (density-fitted
water/cc-pVTZ, with the start-up of CUDA) took 2.98 s.

Not done: the rule does not ask whether CUDA is already running in the process, in which case
the GPU ladder would also pay for the smaller conventional jobs (0.04 to 1 s per calculation
in the second table). The constants are those of one machine.

*Squeezed blocks (added after the first re-measurement).* With the rule above the `cc` suite
measured conventional CCSD on naphthalene/cc-pVDZ at `max_memory` = 3000 MB at 286 s in the
second run of the process, against 188 s before. Two runs per process with the block size of
`update_amps` traced (D-078), one process with one BLAS thread and one with the pools
untouched: as long as PySCF's blocks hold 17 or more of the 146 virtual orbitals an iteration
takes 11 to 16 s either way; at blocks of 8 it takes 22 s with one thread and 18 to 20 s
without; at blocks of 5 or 6 it takes 33 to 34 s with one thread, where the pools untouched
gave 21.6 and 22.5 s (the trace behind D-078). Whole runs: 204 s and 280 s with one thread,
200 s and 233 s without. With blocks that small PySCF's terms need the BLAS threads, so the
limit is lifted for the rest of the calculation as soon as the warning of D-078 applies (blocks
below an eighth of the virtual orbitals), and `hyperqc_info["blas_threads"]` then reads `None`.

*Benchmark suites after both changes* (warm medians, best PySCF configuration / HyperQC
`auto`; `reports/benchmarks/cc.md`, `cc-small.md`, `cc-memory.md`). Conventional:
water/cc-pVTZ 0.53 / 0.60 s (on PySCF), water/cc-pVQZ 6.95 / 3.90, butane/cc-pVDZ 12.0 / 9.31,
benzene/cc-pVDZ 18.5 / 15.2, naphthalene/cc-pVDZ 226 / 204 at 3000 MB (cold run: blocks of 19,
limit kept; warm run: blocks of 14, limit lifted) and 240 / 174 at 4000 MB. Density-fitted:
2.98 / 0.77, 15.0 / 2.62, 63.7 / 9.07, 32.5 / 14.2, 232 / 133. Before the changes the same
suite had 0.53 / 1.85 and 2.98 / 4.10 for the two water/cc-pVTZ cases, 18.5 / 15.6 and
32.5 / 15.5 for benzene, 226 / 188 and 232 / 136 for naphthalene. For butane, which was not
in the series above, PySCF's density-fitted step is as slow next to its conventional one as
for butadiene there. The naphthalene case at 3000 MB did not get
faster (188 s before, 204 s now, single runs): there the outcome depends on when the blocks
shrink, and the rule only avoids making it worse. `balanced` in that case stays at PySCF's
minimum block of 4 and took 279 s (cold 232 s), slower than PySCF.

### D-080 CCSD: the `(ov|vv)` terms and one `(vo|ov)` chain on the GPU, the rest of the update in HyperQC's CPU share (adopted)
*Where the time was.* With the ladder on the GPU (the state of D-079), PySCF's debug timers
give, per iteration (mains power, `max_memory` = 3000 MB, two runs per process):

| | `update_amps` | `_add_ovvv_` | `(vo|ov)` loop | whole CCSD step |
|---|---:|---:|---:|---:|
| naphthalene/cc-pVDZ, DF (24 occ / 146 virt) | 10.5 to 11.1 s | 3.7 to 4.3 s | 6.0 s | 128.6 s |
| benzene/cc-pVDZ, DF (15 / 93) | 1.16 to 1.31 s | 0.54 to 0.60 s | 0.52 to 0.56 s | 13.1 s |
| benzene/cc-pVDZ, conventional | 1.13 to 1.20 s | 0.51 to 0.53 s | 0.50 to 0.54 s | 13.8 s |
| butane/cc-pVDZ, DF | 0.72 to 0.73 s | 0.32 s | 0.32 s | 8.4 s |

The GPU ladder of the naphthalene case takes 1.2 to 1.4 s of those 10.5 s: the device idled
for most of an iteration, and the two CPU parts were 35 to 46 % and 43 to 57 % of it.

*Step 1, measured and replaced: the `(ov|vv)` terms alone.* `_add_ovvv_` computes five things
from the packed integrals `(ic|ab)`: two intermediates (`wVOov`, `wVooV`), a part of `fvv`, a
part of the singles residual, and `-sum_k t1[k,a] sum_cd tau[i,j,c,d] (kc|db)`, the only
contraction of order `o^3 v^3`. A device prototype reproduced all five to 2.3e-17 or better
(benzene and naphthalene, three repetitions each) in 0.09 s for benzene (PySCF: 0.39 s) and 1.0
to 1.5 s for naphthalene (PySCF: 3.6 s). Batching the large GEMM over occupied indices instead
of one GEMM per index raised its rate from 87 to 128 GFLOP/s (0.98 s to 0.67 s for
naphthalene); float32 would take 0.15 s but is not used. `update_amps` calls the module-level
function `_add_ovvv_` by name, so a subclass cannot replace that step; the first
implementation ran PySCF's own code object with that one name bound to a stand-in in a private
copy of the module namespace (`types.FunctionType(update_amps.__code__, scope)`), which
modifies nothing in PySCF. Measured: benzene DF 13.1 s to 9.0 s, naphthalene DF 128.6 s to
110 to 113 s. The CPU then waited 1.6 s per iteration for the device at that call and spent
6.2 to 6.4 s in the `(vo|ov)` loop with the GPU idle again. No rebinding of names can take
half of a loop away, so this form was not kept.

*Step 2, adopted: the update is divided by term.* The `(vo|ov)` loop consists of two chains
of two `o^3 v^3` contractions each, one through `wVooV` and one through `wVOov`, which do not
depend on each other. The device (`kernels/ccsd_terms.py`, float64, on the ladder's worker
thread and stream) evaluates (a) everything `_add_ovvv_` computes, (b) what `fvv` and `wVOov`
from (a) contribute further down, and (c) the whole `wVooV` chain. All of it enters the new
amplitudes linearly, so the result is one array for the doubles residual and one for the
singles. The CPU evaluates the rest at the same time (`adapters/cc_cpu.py`): PySCF's
`update_amps` without the ladder, the `_add_ovvv_` call, its swap file and the `wVooV` chain.
One piece of (b) crosses over: `wVOov0 + wVooV0 / 2` from (a) must go through the last
contraction of the `wVOov` chain, which the CPU performs anyway. The device sends that array
to the host as soon as (a) is done and the CPU adds it to its own `wVOov` (by then it has
worked for seconds on other terms). That saved one `o^3 v^3` GEMM on the device: 3.1 to 3.2 s
per call became 2.5 to 2.6 s for naphthalene.

*Why upstream code was adapted after all.* The project rule is not to rewrite optimised
upstream components without evidence. The evidence is the table above and step 1. The CPU
share is 130 lines adapted from PySCF's `update_amps` (same licence, origin and changes
stated in the module docstring). It keeps PySCF's block structure, block-size rule and
formulation term by term, so `max_memory` governs it as before, and it is used only when the
PySCF class behind the object still takes its `update_amps` from `pyscf.cc.ccsd`
(`split_update_reason`); otherwise PySCF's function runs next to the GPU ladder, with a
warning. The tests compare one update on random amplitudes, where every term contributes,
with the installed PySCF: the CPU share plus the device terms written out with `einsum` plus
the ladder (no GPU needed), the device kernel against the same written-out terms, and the
adapter as a whole.

*Accuracy.* One update on random amplitudes (magnitude 0.05) against PySCF, largest deviation
of the new doubles amplitudes: 2e-15 for water/cc-pVDZ; for benzene/cc-pVDZ 5e-14 with density
fitting and 2.5e-12 with conventional integrals, where the GPU ladder alone (terms on PySCF)
gives 2.2e-12. The same with PySCF's blocks squeezed to four virtual orbitals. Correlation
energies agree with the previous implementation in all ten digits printed (benzene DF
-0.8232628291, naphthalene DF -1.3452387384, naphthalene conventional -1.3449847972) after the
same number of iterations. The amplitudes are no longer the result of PySCF's own summation
order in these terms, so bit-identical totals are not to be expected any more; the benchmark
reports state the deviation per case.

*Timing* (whole CCSD step in seconds, mains power, two runs in one process; before is the
state of D-079 measured the same way):

| | before | now, first / second run | update per iteration, before / now |
|---|---:|---:|---:|
| naphthalene/cc-pVDZ, DF | 128.6 | 62.6 / 63.7 | 10.5 to 11.1 / 4.7 to 4.8 |
| benzene/cc-pVDZ, DF | 13.1 | 7.7 / 5.7 | 1.16 to 1.31 / 0.47 to 0.52 |
| benzene/cc-pVDZ, conventional | 13.8 | 16.4 / 8.0 | 1.13 to 1.20 / 0.55 to 0.75 |
| water/cc-pVQZ, conventional | | 5.0 / 3.9 | / 0.10 to 0.12 |
| water/cc-pVQZ, DF | | 3.6 / 1.5 | / 0.12 to 0.16 |
| naphthalene/cc-pVDZ, conventional, `max_memory` 4000 MB | | 133 / 125 | / 5.5 |

(The first run of a process includes the start of CUDA; the first benzene run also the first
integral transformation of the process, 4.2 s against 1.8 s.) For the naphthalene cases the
two shares are close to balanced: the CPU share takes 4.3 to 4.4 s per iteration (two
`o^3 v^3` contractions at about 0.95 s each, the rest in some fifteen smaller terms), the device
2.5 to 2.6 s for its terms and 1.2 s for the ladder. For benzene the CPU share (0.5 s) is twice
the device's. In the conventional naphthalene case the integral transformation (53 to 57 s) is
now almost half of the step. PySCF's option to run the two contractions on a background thread
(`async_io`) makes no measurable difference next to the device jobs (four alternations for
naphthalene before the hand-over was added: all parts of an iteration done after 4.6 to 5.2 s
without it and 4.6 to 5.0 s with it) and is left as the user set it.

*Memory.* On the device: the packed `(ov|vv)` integrals, `(vo|ov)`, `(oo|vv)` and `(ov|oo)`
(490 MiB for naphthalene, next to 1.7 GiB of ladder integrals), work arrays of at most six
times the size of `t2`, and the unpacked `(ov|vv)` blocks of one batch of occupied orbitals
(`tuning['ccsd_terms_batch_bytes']`, 512 MiB). The plan is made after the ladder's and counts
the ladder's work arrays; when it does not fit, PySCF's `update_amps` runs beside the GPU
ladder and a `HyperQCFallbackWarning` says so. A device failure in the middle of a run
(simulated in the tests, before and after the hand-over) makes PySCF evaluate that iteration
again and all later ones. On the host two arrays of the size of `t2` arrive per iteration.
`tuning['ccsd_terms_gpu'] = False` restores the previous division.

*At a tight `max_memory`.* Conventional CCSD on naphthalene/cc-pVDZ at 3000 MB is the case of
D-078: the resident set leaves PySCF's blocks only a part of the virtual space. Two runs per
process, integral transformation included. With `ccsd_terms_gpu` off (the previous division):
221 s and 216 s, blocks of 16 and 13 virtual orbitals, set by the `(ov|vv)` loop. With the
split, five processes: 108 to 139 s for the first run and 113 to 183 s for the second, blocks
of 28 to 38 and of 14 to 28 (only the `(vo|ov)` rule applies now). A sixth process, with
PySCF's debug output on, took 209 s and 281 s with blocks of 22 and 4 and an integral
transformation of 80 s and 157 s instead of 42 to 74 s: at this limit the outcome still
depends on a few hundred megabytes. After a run with the split the process keeps 90 to 200 MB
more resident memory than without it. That is not live memory: the traced Python allocations
after a run are the same in both modes (223 MB for benzene), and glibc's `malloc_trim`
returns it (benzene: 695 to 725 MB afterwards in both modes, from 800 to 930 MB). Calling
`malloc_trim` before every amplitude update was tried for that reason and not adopted: two
processes with it took 124 / 128 s and 108 / 125 s, two without it 126 / 125 s and
113 / 113 s, with the same blocks (33 / 21 and 38 / 21 against 32 / 28 and 32 / 22).

*Also corrected.* `_hyperqc_note_memory` now repeats PySCF's two block-size rules exactly
(the `(vo|ov)` rule is shared with the CPU share, `voov_block_size`). The earlier version
approximated the rule of `_add_ovvv_` and could be off by about one block; the block numbers
quoted in D-078 and D-079 came from it. With the terms on the device only the `(vo|ov)` rule
applies, and `hyperqc_info["memory"]["min_block_term"]` says which loop the smallest block
belongs to.

*Not done.* The small terms of the CPU share (contractions of order `o^2 v^3` and `o^4 v^2`
whose time goes into transposes, about 1.8 s of the 4.3 s for naphthalene) could move to the
device where it has time left. Systems whose `(ov|vv)` integrals do not fit in VRAM next to
the ladder get the previous division; a blocked device plan would be needed for them.

*In the benchmark suites* (all 18 HyperQC CCSD cases repeated at `29649ad`; warm medians,
previous division in parentheses). Conventional: water/cc-pVQZ 3.07 s (3.90), butane 5.32
(9.31), benzene 7.23 (15.2), naphthalene at 3000 MB 159 (204) with a cold run of 108, at
4000 MB 119 (174). Density-fitted: water/cc-pVTZ 0.48 (0.77), water/cc-pVQZ 1.37 (2.62),
butane 4.26 (9.07), benzene 6.20 (14.2), naphthalene 61.7 (133). Against the best PySCF
configuration that is 1.73 times (0.83 to 2.56) for conventional and 7.26 times (3.76 to
14.94) for density-fitted integrals, from 1.23 and 3.62. The float64 total energies are
equal to PySCF's in all cases; the correlation energies agree to 3e-14 Eh. By the planner's
sizes naphthalene/cc-pVDZ is close to the largest system for which the terms fit on this
card: 26 occupied and 150 virtual orbitals fit, 28 and 155 do not. The same suites showed
`precision="balanced"` at twice the float64 time for naphthalene: D-081.

### D-081 CCSD: the device terms get the VRAM before the float32 copy of the ladder integrals (adopted)
*What the benchmark showed.* The suites measured at `29649ad`, the commit of D-080, have
naphthalene/cc-pVDZ in both precision modes (seconds, one warm run; cold run in parentheses):

| | float64 (`strict`) | float32 increments (`balanced`) |
|---|---:|---:|
| density-fitted | 61.7 (64.0) | 131 (135) |
| conventional, `max_memory` 3000 MB | 159 (108) | 310 (330) |
| conventional, `max_memory` 4000 MB | 119 (130) | 195 (202) |

The increment scheme keeps the ladder integrals on the device twice, 1757 MiB in float64 for
the references and 879 MiB in float32. That left 1536 MiB of the VRAM budget, of which a plan
may claim 92 %: less than the integrals of the device terms (490 MiB), their work arrays
(711 MiB with the smallest batch) and the work arrays of the ladder (343 MiB) need together.
So in `balanced` mode the terms of D-080 fell back to PySCF's `update_amps`, with the
warning, and the mode cost a factor of 1.6 to 2.1 where `strict` did not.

*What the two uses of that memory are worth.* The float32 increments save device time for
the ladder only: 6.0 s instead of 13.6 s for the eleven evaluations of the naphthalene run.
The device is not what an iteration waits for (D-080: the CPU share takes 4.3 to 4.4 s per
iteration, the device 3.7 s), and where both precisions and the terms fit, the mode changes
nothing (benzene: 7.28 s against 7.23 s conventional, 6.23 s against 6.20 s density-fitted).
The device terms are worth the difference in the table.

*Decision.* When the device terms do not fit next to both copies of the ladder integrals and
would fit without the float32 copy, the ladder engine frees the float32 integrals and goes on
in float64 on the device (`LadderEngine.release_reduced_precision`; the adapter asks
`ccsd_terms.batch_size` first, with and without those bytes). `hyperqc_info["ladder"]` then
has `scheme: "fp64"`, one plan and a note that says why, and the profiler records the
decision. There is no warning: nothing falls back to PySCF, and the result is the float64
one. When the terms would not fit either way, nothing is released: the increments stay and
PySCF's `update_amps` runs beside the ladder as in D-080. An engine that has only float32
integrals on the device (its float64 references run on the CPU) is not touched, and neither
is `experimental_fast`.

*Measured before the suites were repeated.* naphthalene/cc-pVDZ, density-fitted, `balanced`,
first run of a process on mains power: 66.6 s (135 s before), eleven float64 ladder
evaluations, terms on the device with the same batch as in `strict` (19 occupied orbitals),
correlation energy -1.345238738427, which is the `strict` value in all digits printed.
benzene/cc-pVDZ still runs the increment scheme (10 float32 increments, 1 reference). Tests:
the engine method on its own; a VRAM budget computed so that exactly one copy of the ladder
integrals fits beside the terms (conventional and density-fitted); and the case in which the
terms cannot fit, where the float32 integrals must stay.

*Consequence.* For CCSD `balanced` is now `strict` at the sizes where the memory is short,
and unchanged below them. It still brings no gain for CCSD on this machine (D-078).

*Not tried.* The opposite order: keep the float32 integrals and the terms, give up the
float64 integrals, and let the one or two float64 references of a run be PySCF's ladder on
the CPU. That holds 879 MiB less than this decision does. It can only pay once the ladder is
what an iteration waits for, which needs more of the CPU share on the device first (D-080,
"Not done").

*Suites repeated at `0696caa`* (the three naphthalene cases with `balanced`; warm run, cold run
in parentheses, before the change after the arrow): density-fitted 64.9 s (71.2) <- 131
(135); conventional at 3000 MB 134 (138) <- 310 (330); at 4000 MB 111
(128) <- 195 (202). The energies are those of `strict` in every digit stored.

### D-082 CCSD: the divided update runs only with a PySCF source it was compared with (adopted)
*The gap.* Since D-080 a part of every amplitude update is HyperQC's own code: the CPU share
adapted from `pyscf.cc.ccsd.update_amps`, and device terms that replace what `_add_ovvv_`
and one chain of that function compute. `split_update_reason` only asked whether the PySCF
class still takes its `update_amps` from `pyscf.cc.ccsd`. A later PySCF release that changes
a term inside the function would have gone unnoticed: HyperQC would have kept evaluating the
formula of 2.15.1, and its amplitudes would have differed from the installed PySCF's without
any sign. The test file that compares the two term by term only helps whoever runs it.

*Decision.* `adapters/cc.py` holds the SHA-256 of the source text of `update_amps` and
`_add_ovvv_` for every PySCF release the comparison was run with (`VERIFIED_UPDATE_AMPS`;
today one entry, 2.15.1). When the installed functions have another digest, or their source
cannot be read, the split update is not used: PySCF's `update_amps` runs beside the GPU
ladder, with the `HyperQCFallbackWarning` and the reason in `hyperqc_info["terms"]`.
`tuning['ccsd_terms_unverified_pyscf'] = True` overrides this for someone who has run the
tests. One test fails with the digest of the installed PySCF when that is not in the table,
so an upgrade of the development environment cannot pass silently either.

*Cost.* Reading and hashing 11 000 characters once per process: 5 ms, measured.

*What it does not cover.* A whitespace or comment change in PySCF switches the split update
off until the digest is added; that is the price of comparing text. The digest does not
cover functions the two call (`_add_vvvv`, the `eris` classes, `lib` helpers), which are
used as they are and not re-implemented, nor the GPU ladder, which has replaced
`_contract_vvvv_t2` since D-060 and is compared with PySCF by `hyperqc validate`. No other
PySCF release than 2.15.1 has been installed here, so which of them share the digest is
unknown; the package metadata still allows PySCF 2.8 or later.

### D-083 The CCSD suites are repeated in one pass: the machine drifted between baselines and HyperQC rows (measured)
*The observation.* After D-081 the `cc` suite had conventional CCSD of water/cc-pVTZ at
0.64 s with HyperQC and 0.53 s with tuned PySCF (0.83x), although HyperQC hands that problem
to PySCF and both run the same code with one BLAS thread.

*Two checks*, 2026-12-12 around 22:40, mains power, outside the suites:

- One process, eight alternations: PySCF's `kernel` under a one-thread BLAS limit took 0.86
  to 1.19 s (median 1.08), HyperQC's `kernel` 0.88 to 1.14 s (0.96), HyperQC including
  `accelerate()` 0.87 to 1.24 s (1.14). In a profile of one HyperQC run (0.800 s) all of the
  time is inside PySCF's `ccsd` and `ao2mo`.
- Fresh processes through the benchmark worker, alternating, four each, five warm runs: warm
  medians 0.64, 0.72, 0.72 and 0.74 s for tuned PySCF and 0.66, 0.70, 0.70 and 0.74 s for
  HyperQC; cold runs 0.79 to 0.86 s and 1.25 to 1.35 s.

So HyperQC adds nothing measurable to a warm calculation it hands to PySCF, and 0.4 to 0.5 s
to the first one of a process (D-074). The 0.83 is the machine: the baseline was measured at
09:57 and took 0.53 s, and the same configuration took 0.64 to 0.74 s at 22:40.

*Why that matters beyond this case.* All HyperQC CCSD rows were measured in the evening,
after the changes of D-080 and D-081, and all baselines in the morning or afternoon. For
this case the evening was 20 to 40 % slower. Whether the longer cases drifted as much is
not known; the CPU probes of the evening cases are lower than those of the morning (345 to
447 against 424 to 479 around the water cases).

*Decision.* The three CCSD suites are repeated in one pass at one commit, every engine, and
the documents then take all CCSD numbers from that pass. Re-measuring only the baselines
that look too fast would be selecting data.

*Addendum, 2026-12-13.* The repetition was not completed. The first run was disturbed by
other programs (D-084), and the gated run was stopped after its first case at the user's
request. The documents keep the CCSD numbers of the 2026-12-12 round and say that they mix
times of day. The records of both runs are in `reports/raw/_cc_D083_first_run/` and
`reports/raw/_cc_D083_gated_stopped/`.

### D-084 The suite runner waits for a quiet host and repeats a case measured on a busy one (adopted)
*The observation.* The first run of D-083 (2026-12-12 23:27 to 01:54, commit `7f034f5`, all
three CCSD suites) started when a monitor on the Windows side had seen less than 5 % CPU load
from other programs for five minutes, and then went on whatever happened. From 23:38 to 00:48
a browser took 15 to 21 % of the CPUs. 19 of the 51 records overlap a minute above 8 %, among
them all three PySCF baselines of DF-CCSD on naphthalene and both of conventional CCSD on
naphthalene, while the HyperQC rows of both systems ran in quiet minutes: the run would have
favoured HyperQC. A case inside WSL2 cannot see this. The host's programs take processor time
from the virtual machine without appearing in it, and the CPU probes before and after a case
only cover the moments they run.

That monitor also undercounted. It added up the CPU time of the processes whose times
Get-Process can read, and on this machine 43 processes are not among them: the virus scanner
(`MsMpEng`, 15 to 20 % of one CPU during the check), the desktop compositor, `svchost`, the
search indexer, a database server. Windows runs its scans and maintenance when the user is
idle, which is when that monitor reported a quiet machine.

*Decision.*
- `scripts/host_load.ps1` samples the "Process" performance counters on the host every 30 s.
  They cover every process, the protected ones included. It writes the share of all logical
  CPUs used by everything except the WSL2 virtual machine and the idle process, and the
  busiest processes. The virtual machine's CPU time is attributed to `vmmemWSL` there (360 % of
  one CPU for four busy guest threads in a check), which Get-Process cannot read either.
- `run_suite.py --host-load FILE` waits before every case until the samples of the last three
  minutes are below 8 %, the per-sample threshold of D-083's start gate, which was chosen
  before any timing was looked at. It records the samples that overlap the case in
  `machine.host_load` and measures a case again when one of them reached the limit
  (`--attempts`, default 3, after which the record is kept and marked). The discarded record
  stays next to the new one. The report lists a kept case above the limit as not comparable,
  as it does for battery and suspend.
- Everything outside the virtual machine counts, Windows' memory compression included (20 to
  60 % of one CPU in the checks, while the virtual machine started and the user was active).
  Some of it may be caused by the case itself. Counting it can only hold a case back or
  repeat it, never make a disturbed case look clean.

*Checks.* GPU work in WSL2 is serviced by the Windows kernel and the NVIDIA driver, but it
does not appear as host load: with the GPU at 99 % from WSL2, `System` used 9 to 11 % of one
CPU, against 13.7 % before. So the gate does not hold back the GPU engines more than the CPU
engines. `tests/test_benchmark_tools.py` covers the rules. End to end, on the smoke suite: at
a limit of 20 % with the host at 20 to 23 % (the user active), three of the four cases were
discarded once and kept and marked on their second attempt; at 90 % nothing was repeated.

*Consequences.* None of the 51 records of the first D-083 run is used: the 32 that overlap
no busy minute only show that the readable processes were quiet. They are kept in
`reports/raw/_cc_D083_first_run/` with that run's monitor log, and the three CCSD suites run
again with the gate. A suite can now wait a long time while someone uses the machine;
`--host-timeout` (12 h) stops it, and `--resume` continues. The MP2 and SCF suites were
measured without the gate.

### D-085 PySCF 2.10 or later; the divided CCSD update holds for PySCF 2.8.0 to 2.15.1 (measured)
*Why.* The package metadata allowed PySCF 2.8, and D-082 left open which releases share the
source that the divided CCSD update was compared with. Only 2.15.1 had been run.

*How.* Every release from 2.8.0 to 2.15.0 was unpacked from PyPI into a directory of its own
(`pip install --no-deps --target`; nothing in the virtual environment changed) and put in
front of the installed one with `PYTHONPATH`, and so were NumPy 2.2.6 with SciPy 1.15.3 and
NumPy 1.26.4 with SciPy 1.11.4. Then the whole test suite ran. The digest of `update_amps`
and `_add_ovvv_` was also computed from the `ccsd.py` of every release tag.

*Results.*
- The eleven releases from 2.8.0 to 2.15.1 have the same digest.
- Under NumPy 2.5.5 and SciPy 1.18.1, the environment here, 2.14.0, 2.15.0 and 2.15.1 pass
  every test. 2.10 to 2.13 fail inside PySCF: the `lib.einsum` of 2.10 and 2.11 cannot unpack
  what NumPy 2.5's `einsum_path` returns, and the DF-MP2 of 2.11 to 2.13 stops at an
  assertion on the memory layout of its metric (in the reference calculations of the tests).
  That is not HyperQC's to fix.
- Under NumPy 2.2.6 and SciPy 1.15.3, 2.10.0, 2.11.0, 2.12.1, 2.13.1, 2.14.0 and 2.15.1 pass
  every test once three tests that depended on what earlier tests left behind were corrected
  (commit `7f034f5`).
- 2.8.0 and 2.9.0 have no `pyscf.mp.dfmp2.DFRMP2`; their class was `DFMP2`, with other
  internals. HyperQC's DF-MP2 adapter subclasses `DFRMP2`, and its failed import broke
  `accelerate()` for every method, CCSD included: 63 failures and 41 errors.
- The CPU-only installation with the lowest declared NumPy and SciPy (1.26.4, 1.11.4) and
  PySCF 2.15.1: 126 tests pass, and the 156 GPU tests are skipped because CuPy 14 requires
  NumPy 2.0 or later.

*Decision.* `pyscf>=2.10`. With an older PySCF, `accelerate()` returns a DF-MP2 object
unchanged with a `HyperQCFallbackWarning` that gives the reason, and the other handlers are
not affected. On 2.8.0 and 2.9.0 every CCSD and SCF test then passes and only the DF-MP2
tests fail. `VERIFIED_UPDATE_AMPS` names 2.8.0 to 2.15.1 for its one digest. Python 3.10 and
3.11 remain untried.
