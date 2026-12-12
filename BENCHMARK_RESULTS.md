# Benchmark results

Everything on this page was measured on one laptop. The numbers are copied from the generated
reports in [`reports/benchmarks/`](reports/benchmarks/), which hold every case, the scatter of
the repetitions, memory use and the figures. Nothing here is estimated or extrapolated, and
nothing was measured on a second machine.

| | |
|---|---|
| CPU | AMD Ryzen 5 7235HS, 4 cores / 8 threads |
| GPU | NVIDIA GeForce RTX 3050 Laptop, 6 GB |
| Memory | 7.6 GiB visible to the Linux guest (WSL2 on Windows 11) |
| Software | Python 3.12.3, PySCF 2.15.1, GPU4PySCF 1.9.3, CuPy 14.2.0, cuTENSOR 2.9.0 |
| Calibrated GEMM rates | CPU float64 90 GFLOP/s; GPU float64 130 GFLOP/s; GPU float32 3750 GFLOP/s |

The last row explains most of what follows. In float64 this GPU is only 1.5 times as fast as
the four CPU cores, so float64 gains are bounded; in float32 it is 29 times faster than in
float64, so the large gains need reduced precision, which HyperQC only uses on request and
verifies against float64 in every calculation.

## The measurement round

Every number on this page comes from one round on 2026-12-12, on mains power: 174 cases in
six suites, none failed.

| Suite | Cases | HyperQC commit |
|---|---:|---|
| `mp2`: DF-MP2, 5 systems, 11 engines | 55 | `77c48e3` |
| `scf`: DF-RHF on 5 systems and DF-RKS/B3LYP on 4, 7 engines | 63 | `77c48e3` (39 cases), `85b345f` (24 cases) |
| `mp2-memory`: DF-MP2 under VRAM and RAM limits | 5 | `85b345f` |
| `cc`: CCSD and DF-CCSD, 3 systems | 35 | `85b345f` (21 cases), `f3bcb3d` (10 cases), `1bd908e` (4 cases) |
| `cc-small`: CCSD and DF-CCSD, 2 more small systems | 12 | `1bd908e` |
| `cc-memory`: CCSD at a larger `max_memory` | 4 | `85b345f` (1 case), `f3bcb3d` (3 cases) |

The only code change between `77c48e3` and `85b345f` is in the SCF adapter: a small job that
stays on PySCF no longer imports GPU4PySCF first. The three cases it affects (`hyperqc-auto`
on the two smallest systems) were measured again after the change.

The CCSD adapter changed twice during the round, because of what the round showed. In the
first pass of the `cc` suite (at `85b345f`) HyperQC took 1.85 s for the smallest case, where
tuned PySCF took 0.53 s, and 4.10 s against 2.98 s for the smallest density-fitted case.
NumPy's and SciPy's thread pools were competing with PySCF's threads during the step
(`DECISIONS.md`, D-079). `f3bcb3d` runs a CCSD step whose route HyperQC chose with one BLAS
thread and sets the routing thresholds from measured savings. `1bd908e` lifts that limit when
`max_memory` squeezes PySCF's blocks, after the first version had made that case slower
(286 s where the first pass had 188 s). What the tables show:

- **HyperQC rows** were all measured again after the change they depend on: ten cases of
  `cc` and two of `cc-memory` at `f3bcb3d`, the two naphthalene cases at 3000 MB at `1bd908e`.
  `1bd908e` only acts when the blocks are squeezed, and the records of the other twelve
  cases show that theirs were not.
- **PySCF and GPU4PySCF rows** run no HyperQC code and are from the first pass, except the
  three tuned-PySCF cases for naphthalene, which were added to the suites during the round.
- The superseded HyperQC records are kept in `reports/raw/_cc_before_D079/`, outside the
  reports.

## Summary

- **DF-MP2 in float64:** HyperQC is 1.42 to 2.80 times faster than GPU4PySCF in its faster
  configuration (geometric mean 1.90) and 1.20 to 2.17 times faster than the best PySCF
  configuration (1.80), with energies identical to PySCF's.
- **DF-MP2 in verified float32:** 1.43 to 2.48 times faster than GPU4PySCF's float32 mode
  (1.75) and 1.41 to 5.02 times faster than the best PySCF configuration (3.25), with
  deviations of at most 5e-8 Eh.
- **DF-CCSD in float64:** 1.75 to 7.0 times faster than the best PySCF configuration on five
  systems (geometric mean 3.6), with identical energies. GPU4PySCF has no DF-CCSD.
- **Conventional CCSD in float64:** 0.89 to 1.78 times the speed of the best PySCF
  configuration on five systems (geometric mean 1.23); the smallest system is the one below
  1. GPU4PySCF's CCSD is slower than PySCF on this machine in all three systems measured
  (0.03 to 0.77 times), so being 1.4 to 28 times faster than GPU4PySCF means little here.
- **Float32 increments bring no gain for CCSD**, and at a tight `max_memory` the mode is
  slower than PySCF (279 s against 226 s for naphthalene at 3000 MB).
- **DF-RHF and DF-RKS:** no gain over GPU4PySCF. HyperQC delegates SCF to GPU4PySCF above 200
  basis functions (60 for DFT) and is then as fast as GPU4PySCF (0.95 to 1.01 times for RHF,
  0.86 to 1.00 for RKS); below that it runs PySCF with one BLAS thread and is as fast as the
  best PySCF configuration. What it adds is the choice between the two.
- **The first call in a process costs about 2 s more than a warm call.** For the three smaller
  DF-MP2 systems a single calculation in a fresh process is slower with HyperQC than with
  tuned PySCF.
- **HyperQC without a GPU is not faster than tuned PySCF** (0.90 to 1.06 times for DF-MP2).

## How the measurements were made

- **One process per case**, cases strictly one after another. Each case does one cold run
  (library loading, CUDA start-up) and then warm runs with a fresh method object. Tables give
  the median of the warm runs; the reports also list the cold time, the fastest and the
  slowest run.
- **PySCF is measured in three CPU configurations**: as installed; with AVX2 BLAS kernels
  (`OPENBLAS_CORETYPE=Haswell`, because the OpenBLAS bundled with PySCF does not recognise this
  CPU and falls back to slow kernels); and "tuned", which adds `OPENBLAS_NUM_THREADS=1`.
  "Best PySCF" is the fastest of them for that case.
- **GPU4PySCF is measured in two configurations**: as installed, and with cuTENSOR loaded.
  With the pip wheels used here a plain process cannot import `cupyx.cutensor` (the loader
  does not find the cuTENSOR libraries), and GPU4PySCF then contracts with `cupy.einsum` after
  a one-line warning. HyperQC pre-loads those libraries in its own processes. Until
  2026-12-11 the benchmark worker did not, so GPU4PySCF ran without cuTENSOR while HyperQC's
  runs that delegate to GPU4PySCF had it; a first SCF comparison showed HyperQC "1.2 to 1.36
  times faster than GPU4PySCF" for that reason alone. Every GPU4PySCF number from before the
  fix was discarded. The worker now performs the same pre-load, each record states which
  backend GPU4PySCF used, and "best GPU4PySCF" is the faster of the two configurations.
  cuTENSOR made GPU4PySCF 1.02 to 1.29 times faster for DF-MP2, 1.07 to 1.38 times faster
  for DF-RHF and at most 1.03 times faster for CCSD; for DF-RKS the ratio was 0.91 to 1.15
  (one of the four systems was faster without it).
- **Identical inputs**: same geometry, basis, auxiliary basis, frozen core, convergence
  thresholds and `max_memory` (3000 MB, except in the `cc-memory` suite) for every engine; for MP2 the reference SCF is
  computed once with PySCF and reused, and GPU4PySCF is not charged for re-evaluating the
  Hartree-Fock energy inside its MP2 driver.
- **Energies are checked in every case** against PySCF's result for the same input.
- **Machine state is recorded with every case**: power source, suspends, a CPU speed probe
  before and after, and a GPU speed probe before. A case that ran on battery or across a
  suspend is discarded and repeated. The guard exists because of what happened during this
  work: the laptop ran on battery for 87 minutes during one pass (all its records were
  discarded), was unplugged for five and a half hours during the next (one case discarded,
  the runner waited), slept for six and a half hours during this round (one case discarded
  and repeated; the runner then waited for mains power before it went on), and ran on battery
  for 80 minutes during the CCSD re-measurement (one case discarded and repeated).
- The full protocol and the commands are in [`docs/benchmarking.md`](docs/benchmarking.md).

## DF-MP2

Frozen-core DF-MP2 correlation energy on a converged DF-RHF reference; three warm runs per
case. Times in seconds (warm median). Source:
[`reports/benchmarks/mp2.md`](reports/benchmarks/mp2.md).

| System | Basis functions | PySCF as installed | Best PySCF | GPU4PySCF as installed | GPU4PySCF with cuTENSOR | GPU4PySCF float32 | HyperQC float64 | HyperQC verified float32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| benzene / cc-pVTZ | 264 | 0.69 | 0.42 | 0.56 | 0.50 | 0.47 | 0.35 | 0.30 ¹ |
| water10 / cc-pVDZ | 240 | 2.01 | 1.05 | 1.65 | 1.61 | 0.88 | 0.58 | 0.36 |
| naphthalene / cc-pVTZ | 412 | 3.40 | 2.26 | 2.39 | 1.85 | 0.98 | 1.17 | 0.58 |
| coronene / cc-pVDZ | 396 | 12.1 | 7.04 | 7.46 | 6.76 | 2.44 | 3.25 | 1.40 |
| anthracene / cc-pVTZ | 560 | 13.9 | 7.55 | 8.11 | 6.79 | 2.41 | 3.60 | 1.68 |

¹ Stayed in float64: the predicted float64 time was too short for reduced precision to pay.
The difference to the float64 column is run-to-run scatter.

"HyperQC float64" is `device="auto"`, `precision="strict"`: CPU and GPU share the pair
contractions. "HyperQC verified float32" is `precision="balanced"`. "GPU4PySCF float32" ran
with cuTENSOR loaded.

| Ratio of warm medians: geometric mean over the five systems (range) | |
|---|---:|
| HyperQC float64 against best GPU4PySCF (float64) | 1.90x (1.42x to 2.80x) |
| HyperQC float64 against GPU4PySCF as installed | 2.17x (1.60x to 2.85x) |
| HyperQC float64 against best PySCF | 1.80x (1.20x to 2.17x) |
| HyperQC float64 against PySCF as installed | 3.10x (1.98x to 3.86x) |
| HyperQC verified float32 against GPU4PySCF float32 | 1.75x (1.43x to 2.48x) |
| HyperQC verified float32 against best PySCF | 3.25x (1.41x to 5.02x) |
| Best GPU4PySCF (float64) against best PySCF | 0.95x (0.65x to 1.22x) |

![DF-MP2 warm wall time per engine](reports/benchmarks/mp2_df-mp2_times.png)

What the measurements show:

- **Accuracy.** Every float64 HyperQC mode gives PySCF's total energy to the last digit (the
  correlation energies agree to 1e-14 Eh). The verified float32 mode deviates by 5e-9 to
  5e-8 Eh, inside the bound it reports with each result (2.4e-7 to 1.5e-6 Eh). GPU4PySCF's
  float32 mode deviates by up to 7e-8 Eh.
- **In float64, GPU4PySCF is about as fast as a well-configured PySCF on this card** (0.65 to
  1.22 times). HyperQC's float64 gain comes from using both devices at once: its GPU-only
  mode is 1.48 to 1.68 times faster than its CPU-only mode, the combined mode 1.59 to 2.30
  times.
- **HyperQC's CPU-only mode is not faster than tuned PySCF** (0.90 to 1.06 times). Without a
  GPU there is no reason to prefer it.
- **Memory.** HyperQC's float64 runs peaked at 1.4 to 1.9 GiB of VRAM (whole device) where
  GPU4PySCF peaked at 2.1 to 4.9 GiB with cuTENSOR and 2.5 to 5.6 GiB without.
- **First call of a process.** HyperQC's cold run takes 1.8 to 2.3 s longer than its warm run
  (CUDA start-up, kernel compilation, page-locked buffers). Cold run of HyperQC float64
  against cold run of tuned PySCF: benzene 2.2 s against 0.6 s, water10 2.6 against 1.2,
  naphthalene 3.0 against 2.7, coronene 5.5 against 7.7, anthracene 5.6 against 8.3. So one
  calculation in a fresh process is slower with HyperQC for the three smaller systems and
  faster for the two larger ones. GPU4PySCF's cold runs are not comparable with these: its
  CUDA start-up happens while the reference is moved to the GPU, outside the timed region.
- **Scatter.** The CPU speed probe was more than 15 % below its median around three cases
  (anthracene with HyperQC `balanced` and `hybrid`, coronene with tuned PySCF); the report
  marks them.

## Hartree-Fock and DFT (density-fitted, from scratch)

DF-RHF and DF-RKS/B3LYP with the def2-universal-JKFIT basis, converged to 1e-9 Eh, two warm
runs per case. Times in seconds (warm median). Source:
[`reports/benchmarks/scf.md`](reports/benchmarks/scf.md).

| System | Method | Basis functions | PySCF as installed | Best PySCF | GPU4PySCF as installed | GPU4PySCF with cuTENSOR | HyperQC auto | HyperQC ran on |
|---|---|---:|---:|---:|---:|---:|---:|---|
| water / def2-TZVPP | RHF | 59 | 0.18 | 0.08 | 0.59 | 0.49 | 0.14 | PySCF |
| water5 / def2-SVP | RHF | 120 | 4.51 | 0.49 | 0.73 | 0.69 | 0.50 | PySCF |
| benzene / def2-TZVPP | RHF | 270 | 5.72 | 1.58 | 1.66 | 1.40 | 1.47 | GPU4PySCF |
| vitamin C / def2-TZVPP | RHF | 484 | 26.2 | 18.4 | 15.6 | 11.4 | 11.2 | GPU4PySCF |
| water10 / def2-TZVPP | RHF | 590 | 32.7 | 22.7 | 18.1 | 13.4 | 13.6 | GPU4PySCF |
| water / def2-TZVPP | RKS/B3LYP | 59 | 1.41 | 0.68 | 0.75 | 0.69 | 0.66 | PySCF |
| water5 / def2-SVP | RKS/B3LYP | 120 | 12.7 | 5.39 | 2.05 | 2.25 | 2.38 | GPU4PySCF |
| benzene / def2-TZVPP | RKS/B3LYP | 270 | 18.9 | 10.0 | 4.27 | 3.97 | 4.00 | GPU4PySCF |
| vitamin C / def2-TZVPP | RKS/B3LYP | 484 | 102 | 71.0 | 32.6 | 28.3 | 28.3 | GPU4PySCF |

| Ratio of warm medians: geometric mean (range) | DF-RHF, 5 systems | DF-RKS, 4 systems |
|---|---:|---:|
| HyperQC auto against best GPU4PySCF | 1.36x (0.95x to 3.49x) | 0.97x (0.86x to 1.04x) |
| the same, only where HyperQC delegates to GPU4PySCF | 0.95x to 1.01x | 0.86x to 1.00x |
| HyperQC auto against best PySCF | 1.11x (0.58x to 1.67x) | 1.96x (1.03x to 2.51x) |
| HyperQC auto against PySCF as installed | 3.03x (1.28x to 9.10x) | 3.73x (2.13x to 5.34x) |
| HyperQC auto against GPU4PySCF as installed | 1.67x (1.13x to 4.21x) | 1.05x (0.86x to 1.15x) |

![DF-RKS warm wall time per engine](reports/benchmarks/scf_df-rks_times.png)

- **HyperQC has no SCF kernels of its own.** Above 200 basis functions for Hartree-Fock and
  60 for DFT it hands the calculation to GPU4PySCF and takes the same time: 0.95 to 1.01
  times GPU4PySCF's speed for RHF, 0.86 to 1.00 for RKS. The 0.86 is water5/def2-SVP, 2.38 s
  against 2.05 s for GPU4PySCF as installed; GPU4PySCF with cuTENSOR, which is what HyperQC
  runs, took 2.09 and 2.41 s in its two runs. Below those sizes HyperQC runs PySCF with one
  BLAS thread, which is what "best PySCF" is in these rows.
- **The gain over PySCF is GPU4PySCF's gain.** For DFT, GPU4PySCF is 2.5 times faster than
  the best PySCF configuration from 120 basis functions on, and HyperQC inherits that. For
  Hartree-Fock the factor is 1.6 to 1.7 on the two larger systems and about 1.1 at 270 basis
  functions.
- **The thread configuration matters more than the device for small systems.** PySCF as
  installed takes 4.5 s for the RHF of water5/def2-SVP and 0.49 s with
  `OPENBLAS_NUM_THREADS=1` (`DECISIONS.md`, D-064). HyperQC applies that setting inside the
  process.
- **The smallest case is slower with HyperQC than with tuned PySCF**: 0.14 s against 0.08 s
  for the RHF of water (HyperQC's CPU-only mode: 0.11 s). The CPU probe was more than 15 %
  below its median around this case, so part of the difference is the machine; the rest is
  HyperQC's bookkeeping, a few hundredths of a second per calculation.
- **First call of a process.** A small job that stays on PySCF takes 1.0 to 1.2 s in a fresh
  process (PySCF tuned: 0.3 to 0.8 s): HyperQC reads the hardware profile and its
  calibration before it decides. A delegated job starts like GPU4PySCF itself (vitamin C
  RKS: 34.1 s cold against 33.5 s).
- **Against an untouched installation** (PySCF as installed, or GPU4PySCF as installed) the
  HyperQC call is 1.3 to 9.1 times and 0.86 to 4.2 times faster. Both factors come from
  configuration (BLAS threads, cuTENSOR loading) and from choosing the device, not from new
  numerical kernels.
- All engines agree with PySCF to 2.1e-10 Eh or better, with identical iteration counts.
- **Scatter.** The CPU probe was more than 15 % low around nine of the 63 cases, six of them
  DF-RKS cases of benzene and vitamin C; the report names them.

## CCSD and DF-CCSD

Frozen-core closed-shell CCSD on a converged RHF reference, to PySCF's default convergence.
The whole coupled-cluster step is timed: integral transformation and iterations. Three warm
runs per case, one for naphthalene. Times in seconds (warm median). HyperQC evaluates the
particle-particle ladder on the GPU while PySCF evaluates the other terms of the same
iteration on the CPU. Sources: [`reports/benchmarks/cc.md`](reports/benchmarks/cc.md) and,
for water/cc-pVQZ and butane, [`reports/benchmarks/cc-small.md`](reports/benchmarks/cc-small.md).

| System | Occupied / virtual orbitals | PySCF as installed | PySCF, AVX2 kernels | PySCF tuned | GPU4PySCF (faster configuration) | HyperQC float64 | HyperQC float32 increments | HyperQC float64 against best PySCF |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **conventional integrals** | | | | | | | | |
| water / cc-pVTZ | 4 / 53 | 1.80 | 1.86 | 0.53 | 16.4 | 0.60 ¹ | 0.83 ¹ | 0.89x |
| water / cc-pVQZ | 4 / 110 | – | 9.00 | 6.95 | – | 3.90 | – | 1.78x |
| butane / cc-pVDZ | 13 / 89 | – | 12.9 | 12.0 | – | 9.31 | – | 1.29x |
| benzene / cc-pVDZ | 15 / 93 | 25.5 | 20.4 | 18.5 | 51.5 | 15.2 | 15.0 | 1.22x |
| naphthalene / cc-pVDZ | 24 / 146 | – | 226 | 253 | 292 | 204 ² | 279 ² | 1.11x |
| **density-fitted** | | | | | | | | |
| water / cc-pVTZ | 4 / 53 | 4.47 | 4.40 | 2.98 | – | 0.77 | 0.65 | 3.86x |
| water / cc-pVQZ | 4 / 110 | – | 16.0 | 15.0 | – | 2.62 | – | 5.74x |
| butane / cc-pVDZ | 13 / 89 | – | 65.1 | 63.7 | – | 9.07 | – | 7.02x |
| benzene / cc-pVDZ | 15 / 93 | 37.2 | 32.5 | 37.1 | – | 14.2 | 14.5 | 2.29x |
| naphthalene / cc-pVDZ | 24 / 146 | 313 | 232 | 267 | – | 133 | 130 | 1.75x |

– : not measured. GPU4PySCF has no density-fitted CCSD, and the `cc-small` suite ran PySCF in
two configurations and HyperQC in float64 only.

¹ Handed to PySCF as too small for the GPU: both columns ran the same PySCF code with one
BLAS thread, which is also what "PySCF tuned" is. The precision mode is not consulted for a
job that stays on PySCF, so the difference between the two columns is run-to-run scatter.

² `max_memory` squeezed PySCF's blocks in these two runs; see "Conventional CCSD and
`max_memory`" below.

| Ratio of warm medians: geometric mean (range) | Conventional | Density-fitted |
|---|---:|---:|
| HyperQC float64 against best PySCF, 5 systems | 1.23x (0.89x to 1.78x) | 3.62x (1.75x to 7.02x) |
| HyperQC float64 against PySCF as installed, 2 and 3 systems | 2.25x (1.68x to 3.02x) | 3.30x (2.36x to 5.78x) |
| HyperQC float32 increments against HyperQC float64, 3 systems | 0.81x (0.72x to 1.01x) | 1.06x (0.98x to 1.19x) |
| HyperQC float64 against best GPU4PySCF, 3 systems | 5.11x (1.43x to 27.6x) | no GPU4PySCF method |
| Best GPU4PySCF against best PySCF, 3 systems | 0.21x (0.03x to 0.77x) | |

![DF-CCSD warm wall time per engine](reports/benchmarks/cc_df-ccsd_times.png)

![CCSD warm wall time per engine](reports/benchmarks/cc_ccsd_times.png)

- **The gain is in density-fitted CCSD.** With HyperQC the density-fitted and the
  conventional step take about the same time (butane 9.1 and 9.3 s, benzene 14.2 and 15.2 s),
  because the same PySCF code evaluates everything but the ladder. PySCF's own density-fitted
  ladder is the expensive part: its whole step takes 64 s for butane against 12 s with
  conventional integrals, and 32.5 s against 18.5 s for benzene. Why PySCF's ladder costs so
  much more for butane than for benzene, a molecule of the same size, was not investigated.
- **Conventional CCSD gains little**: 1.1 to 1.8 times on four systems. PySCF's conventional
  ladder is already efficient, and the terms that stay on the CPU dominate: in the
  naphthalene run the GPU spent 17.9 s on the eleven ladder evaluations of a 204 s
  calculation.
- **The smallest case is not faster with HyperQC** (0.60 s against 0.53 s; the three runs
  span 0.56 to 0.85 s and 0.51 to 0.69 s). HyperQC hands it to PySCF and only sets the BLAS
  threads.
- **The thread configuration decides the small cases.** PySCF takes 1.8 s for the
  conventional CCSD of water/cc-pVTZ as installed and 0.53 s with `OPENBLAS_NUM_THREADS=1`.
  For the large cases the same setting is slower (naphthalene: 253 s against 226 s, and
  267 s against 232 s density-fitted). HyperQC uses one BLAS thread for a CCSD step whose
  route it chose and gives the threads back when PySCF's blocks become small (`DECISIONS.md`,
  D-079).
- **Float32 increments do not pay for CCSD on this machine.** The `balanced` mode is within
  scatter of float64 where memory is not tight (0.98 to 1.19 times for density-fitted CCSD,
  1.01 for conventional benzene). The ladder already runs beside CPU terms that take longer,
  so a faster ladder does not shorten the iteration.
- **GPU4PySCF's CCSD is slower than PySCF on this machine** in all three cases (16.4 s
  against 0.53 s, 51.5 against 18.5, 292 against 226): it runs every term in float64 on a GPU
  whose float64 rate is 1.5 times that of the CPU. HyperQC is 1.4 to 28 times faster than
  it, but the comparison that matters here is the one with PySCF.
- **Accuracy.** HyperQC's float64 total energies are identical to PySCF's in all ten cases.
  With float32 increments the deviation is at most 3.1e-10 Eh. GPU4PySCF agrees to 6e-13 Eh
  for water and benzene; for naphthalene its energy is 1.5e-4 Eh below PySCF's after the same
  eleven iterations, in both configurations. The cause was not investigated.
- **First call of a process.** The cold run of HyperQC is faster than the cold run of the
  best PySCF configuration in every density-fitted case (water/cc-pVTZ 2.73 s against
  2.84 s, butane 10.4 against 61.3, naphthalene 139 against 232). For conventional
  water/cc-pVTZ it is slower (1.27 s against 0.60 s).
- **Memory.** HyperQC's process holds 0.3 to 0.5 GiB more resident memory than PySCF's
  (benzene 1.45 against 1.06 GiB, naphthalene 3.51 against 3.09 GiB) and 1.4 to 3.5 GiB of
  VRAM (whole device).
- **Scatter.** The CPU probe was more than 15 % below its median around four of the 35 `cc`
  cases: benzene conventional with HyperQC float64, benzene density-fitted with tuned PySCF,
  naphthalene conventional with float32 increments, naphthalene density-fitted with PySCF as
  installed.
- **These systems are not an independent test of the routing rule.** The size below which a
  CCSD stays on PySCF and the BLAS-thread rule were set on a series of seven small molecules
  (D-079) that contains water/cc-pVTZ, water/cc-pVQZ and benzene/cc-pVDZ. Butane and
  naphthalene were not in it.

### Conventional CCSD and `max_memory`

PySCF sizes the blocks of its amplitude equations from `max_memory` minus the resident memory
of the process. The GPU runtime adds resident memory, so at a tight limit PySCF's blocks
become smaller with HyperQC than without, and its terms slower. naphthalene/cc-pVDZ is the
case where this happens with the 3000 MB of the suites; the `cc-memory` suite repeats it at
4000 MB. One warm run each, seconds. Source:
[`reports/benchmarks/cc-memory.md`](reports/benchmarks/cc-memory.md).

| `max_memory` | PySCF, AVX2 kernels | PySCF tuned | HyperQC float64 | HyperQC float32 increments |
|---|---:|---:|---:|---:|
| 3000 MB | 226 | 253 | 204 ¹ | 279 ² |
| 4000 MB | 246 | 240 | 174 | 181 |

¹ PySCF's blocks fell to 14 of the 146 virtual orbitals.

² Blocks at PySCF's minimum of 4 in both runs of the process. The cold run took 232 s, and
the CPU probe was more than 15 % below its median around this case.

- At 4000 MB the blocks keep their size and HyperQC is 1.38 times (float64) and 1.32 times
  (float32 increments) faster than the best PySCF configuration.
- At 3000 MB the gain is 1.11 times in float64, and the float32 mode, which holds more
  memory, is slower than PySCF.
- HyperQC does not raise `max_memory`. It emits a `HyperQCPerformanceWarning` when the blocks
  fall below an eighth of the virtual orbitals and records block size and headroom in
  `hyperqc_info["memory"]` (D-078).
- These are single runs. PySCF's own two configurations change by 9 % and 5 % between the
  two limits, in opposite directions, so differences of that size say nothing here.

## DF-MP2 under memory limits

anthracene/cc-pVTZ (560 basis functions, 1434 auxiliary functions) with HyperQC's own VRAM
and RAM budgets set far below what the machine has; two warm runs. Source:
[`reports/benchmarks/mp2-memory.md`](reports/benchmarks/mp2-memory.md).

| Budget | Warm median (s) | Slower than unlimited by | What ran |
|---|---:|---:|---|
| none | 3.81 | | CPU and GPU share the pairs; three-index integrals in VRAM |
| VRAM 0.5 GiB | 4.33 | 1.14x | integrals in RAM, streamed to the GPU in tiles |
| VRAM 0.25 GiB | 4.55 | 1.19x | the same, two tile evictions |
| VRAM 0.25 GiB and RAM 0.25 GiB | 4.79 | 1.26x | the same, two tile evictions |
| CPU only, RAM 0.25 GiB | 8.21 | | pairs on the CPU |

The energies are identical to the unlimited run to the last digit. The fitted three-index
tensor of this system is 0.18 GiB, so the RAM limit of 0.25 GiB did not force it to disk:
this suite measures the tiled VRAM path, not the out-of-core path, which is covered by tests
only.

## Against the targets of the project brief

| Target | Measured so far |
|---|---|
| At least 1.2 times faster than GPU4PySCF on selected workloads | Met for DF-MP2: 1.42 to 2.80 times in float64 and 1.43 to 2.48 times in float32 on five systems, against GPU4PySCF with cuTENSOR loaded. Met in the letter for conventional CCSD (1.43 to 27.6 times on three systems), where GPU4PySCF is itself slower than PySCF on this machine. Not met for Hartree-Fock and DFT, where HyperQC delegates to GPU4PySCF |
| Larger gains from hybrid execution and mixed precision | DF-MP2: hybrid float64 execution 1.59 to 2.30 times over HyperQC's own CPU-only mode; verified float32 3.25 times over best PySCF (geometric mean). CCSD: float32 increments give no gain. Tiling DF-MP2 into a quarter GiB of VRAM costs 1.19 times the unlimited time |
| Faster than multithreaded PySCF | Against the best of three PySCF configurations. DF-MP2: 1.20 to 2.17 times. DF-CCSD: 1.75 to 7.0 times. Conventional CCSD: 1.1 to 1.8 times on four systems, 0.89 on the smallest. DF-RKS: 2.3 to 2.5 times from 120 basis functions on, and DF-RHF 1.6 to 1.7 times on the two larger systems, both through GPU4PySCF |
| No silent loss of accuracy | Float64 is the default and reproduces PySCF; the float32 modes report a measured error with every result |

## Caveats

- **One machine**, a laptop running a desktop session under WSL2. A GPU with fast float64
  would change most of the ratios.
- **Small sets of small systems**: five for DF-MP2, five for DF-RHF, four for DF-RKS, five
  for CCSD; 58 to 590 basis functions, the largest CCSD has 180. The machine's memory limits
  the size.
- **Three or two warm repetitions, one for naphthalene CCSD.** The reports give minimum and
  maximum; differences of a few percent between engines are not significant, and for the
  single runs not even differences of 10 %.
- **The CCSD suites were not measured at one commit**, and HyperQC's CCSD rows were measured
  after two fixes that the first pass of the same suite prompted ("The measurement round"
  above). The constants of those fixes were set on molecules that are partly the same as
  the benchmark systems.
- **Warm medians.** They describe repeated calculations in one process. The first call costs
  about 2 s more, as shown above.
- **GPU4PySCF's float32 DF-MP2 and HyperQC's `balanced` mode are different things**: the
  first runs the whole correlation step in float32, the second verifies a sample of pairs in
  float64 and reports a bound.

## Reproducing

```bash
python benchmarks/run_suite.py --suite mp2 --resume --repeats 3
python benchmarks/run_suite.py --suite scf --resume --repeats 2
python benchmarks/run_suite.py --suite mp2-memory --resume --repeats 2
python benchmarks/run_suite.py --suite cc --resume --repeats 1
python benchmarks/run_suite.py --suite cc-memory --resume --repeats 1
python benchmarks/run_suite.py --suite cc-small --resume --repeats 3
for s in mp2 scf mp2-memory cc cc-memory cc-small; do
    python benchmarks/report.py reports/raw/$s --out reports/benchmarks --name $s
done
```

The suites wait for mains power and refuse to record a case that ran on battery or across a
suspend. `--resume` skips cases that already have a valid record. The raw records
(`reports/raw/`) are not in version control; the generated reports are.
