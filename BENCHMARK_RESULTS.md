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

## Status of this page

The final measurement round started on 2026-12-12 at 00:57 and was interrupted when the laptop
went to sleep. What it had finished by then is reported below:

| Suite | State | HyperQC commit |
|---|---|---|
| `mp2` (DF-MP2, 5 systems, 11 engines) | complete, 55 of 55 cases valid | `77c48e3` |
| `scf` (DF-RHF and DF-RKS) | DF-RHF complete (35 cases), DF-RKS 7 of 28 cases | `77c48e3` |
| `mp2-memory`, `cc`, `cc-memory` | **not measured in this round yet** | |

Coupled-cluster, DFT and memory-limit results are therefore missing here. Earlier rounds
measured them, but against a GPU4PySCF baseline that turned out to be handicapped (see "How
the measurements were made"), and before the start-up changes of `DECISIONS.md` D-073 and
D-074, so they are not quoted. `PROJECT_STATUS.md` says how to finish the round.

## Summary

- **DF-MP2 in float64:** HyperQC is 1.42 to 2.80 times faster than GPU4PySCF in its faster
  configuration (geometric mean 1.90) and 1.20 to 2.17 times faster than the best PySCF
  configuration (1.80), with energies identical to PySCF's.
- **DF-MP2 in verified float32:** 1.43 to 2.48 times faster than GPU4PySCF's float32 mode
  (1.75) and 1.41 to 5.02 times faster than the best PySCF configuration (3.25), with
  deviations of at most 5e-8 Eh.
- **DF-RHF:** no gain over GPU4PySCF. HyperQC delegates SCF to GPU4PySCF above 200 basis
  functions and is then as fast as GPU4PySCF (0.95 to 1.01 times); below that it runs PySCF
  with one BLAS thread and is as fast as the best PySCF configuration. What it adds is the
  choice between the two.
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
  cuTENSOR made GPU4PySCF 1.02 to 1.29 times faster for DF-MP2 and 1.07 to 1.38 times faster
  for DF-RHF.
- **Identical inputs**: same geometry, basis, auxiliary basis, frozen core, convergence
  thresholds and `max_memory` (3000 MB) for every engine; for MP2 the reference SCF is
  computed once with PySCF and reused, and GPU4PySCF is not charged for re-evaluating the
  Hartree-Fock energy inside its MP2 driver.
- **Energies are checked in every case** against PySCF's result for the same input.
- **Machine state is recorded with every case**: power source, suspends, a CPU speed probe
  before and after, and a GPU speed probe before. A case that ran on battery or across a
  suspend is discarded and repeated. The guard exists because of what happened during this
  work: the laptop ran on battery for 87 minutes during one pass (all its records were
  discarded), was unplugged for five and a half hours during the next (one case discarded,
  the runner waited), and slept for six and a half hours during the final round (one case
  discarded, the round interrupted).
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

## Hartree-Fock (density-fitted, from scratch)

DF-RHF with the def2-universal-JKFIT basis, converged to 1e-9 Eh, two warm runs per case.
Times in seconds (warm median). These 35 cases are the completed part of the `scf` suite.
Source: [`reports/benchmarks/scf.md`](reports/benchmarks/scf.md), which at present holds the
42 cases measured before the interruption.

| System | Basis functions | PySCF as installed | Best PySCF | GPU4PySCF as installed | GPU4PySCF with cuTENSOR | HyperQC auto | HyperQC ran on |
|---|---:|---:|---:|---:|---:|---:|---|
| water / def2-TZVPP | 59 | 0.18 | 0.08 | 0.59 | 0.49 | 0.09 | PySCF |
| water5 / def2-SVP | 120 | 4.51 | 0.49 | 0.73 | 0.69 | 0.50 | PySCF |
| benzene / def2-TZVPP | 270 | 5.72 | 1.58 | 1.66 | 1.40 | 1.47 | GPU4PySCF |
| vitamin C / def2-TZVPP | 484 | 26.2 | 18.4 | 15.6 | 11.4 | 11.2 | GPU4PySCF |
| water10 / def2-TZVPP | 590 | 32.7 | 22.7 | 18.1 | 13.4 | 13.6 | GPU4PySCF |

- **HyperQC has no SCF kernels of its own.** Above 200 basis functions it hands the
  calculation to GPU4PySCF and takes the same time (0.95 to 1.01 times GPU4PySCF with
  cuTENSOR). Below, it runs PySCF with one BLAS thread, which is what "best PySCF" is in
  these rows.
- **The thread configuration matters more than the device for small systems.** PySCF as
  installed takes 4.5 s for water5/def2-SVP and 0.49 s with `OPENBLAS_NUM_THREADS=1`
  (`DECISIONS.md`, D-064). HyperQC applies that setting inside the process.
- **Against an untouched installation** (PySCF as installed, or GPU4PySCF as installed) the
  HyperQC call is 2.1 to 9.0 times and 1.1 to 6.9 times faster. Both factors come from
  configuration (BLAS threads, cuTENSOR loading) and from choosing the device, not from new
  numerical kernels.
- All engines agree with PySCF to 1.1e-10 Eh or better, with identical iteration counts.

## Against the targets of the project brief

| Target | Measured so far |
|---|---|
| At least 1.2 times faster than GPU4PySCF on selected workloads | Met for DF-MP2: 1.42 to 2.80 times in float64 and 1.43 to 2.48 times in float32 on five systems, against GPU4PySCF with cuTENSOR loaded. Not met for SCF, where HyperQC delegates to GPU4PySCF. CCSD: not re-measured yet |
| Larger gains from hybrid execution and mixed precision | Hybrid float64 execution: 1.59 to 2.30 times over HyperQC's own CPU-only mode. Verified float32: 3.25 times over best PySCF (geometric mean) |
| Faster than multithreaded PySCF | DF-MP2: 1.20 to 2.17 times (float64) against the best of three PySCF configurations. DF-RHF: 1.6 to 1.7 times on the two larger systems (through GPU4PySCF), parity on the others |
| No silent loss of accuracy | Float64 is the default and reproduces PySCF; the float32 mode reports a verified bound with every result |

## Caveats

- **One machine**, a laptop running a desktop session under WSL2. A GPU with fast float64
  would change most of the ratios.
- **Five DF-MP2 systems and five DF-RHF systems**, 59 to 590 basis functions. The machine's
  memory limits the size.
- **Three or two warm repetitions.** The reports give minimum and maximum; differences of a
  few percent between engines are not significant.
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
for s in mp2 scf mp2-memory cc cc-memory; do
    python benchmarks/report.py reports/raw/$s --out reports/benchmarks --name $s
done
```

The suites wait for mains power and refuse to record a case that ran on battery or across a
suspend. `--resume` skips cases that already have a valid record. The raw records
(`reports/raw/`) are not in version control; the generated reports are.
