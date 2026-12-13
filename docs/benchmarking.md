# Benchmarking

The numbers in `BENCHMARK_RESULTS.md` come from the scripts in `benchmarks/`. They are meant to
be re-run: on the same machine to check a change, on another machine to see whether the
conclusions transfer.

## Protocol

- **One process per case.** Importing GPU4PySCF changes CuPy's allocator for the whole process,
  and BLAS kernels are chosen when the library loads; engines must not share a process.
- **Strictly sequential**, with a short pause between cases. Nothing else should run.
- **One cold run, then warm repetitions**, each with a fresh method object. The report gives the
  cold time, the warm median, minimum and maximum. Long CCSD cases are run fewer times and are
  marked when they were run only once.
- **Identical inputs for every engine**: same geometry, basis, auxiliary basis, frozen core,
  convergence thresholds and `max_memory`. For MP2 and CC the reference SCF is converged once
  with PySCF on the CPU, cached, and reused by every engine, so all engines start from
  bit-identical orbitals and only the correlation step is timed.
- **Identical in-memory state.** A cached reference and a freshly converged one leave
  different things in memory. For conventional CCSD every CPU engine starts with the AO
  integrals in memory exactly when PySCF would have kept them after the SCF (as in a script
  that runs SCF and CCSD in one process); the SCF's density-fitting tensor is always released
  before a correlated step is timed.
- **Correctness is recorded with every timing**: the energy difference to PySCF is in the
  per-case tables and summarised per engine.
- **The environment is recorded**: package versions, HyperQC's git commit, relevant environment
  variables, the load average when the case started, peak resident memory and peak VRAM.
- **The state of the machine is recorded and enforced.** Every record contains the power
  source at the start and end of the case, the fraction of the case spent on battery, the time
  the machine was suspended, a CPU speed probe before and after, and a GPU speed probe
  (float32 and float64 GEMM, in a process of its own) taken just before the case
  (`--no-gpu-probe` skips it). `run_suite.py` waits for mains power before a case and repeats
  a case that lost it or slept (the discarded record is kept next to the new one);
  `--allow-battery` switches this off and the report then marks such cases as not comparable.
  This exists because it happened: an unplugged charger made sustained CCSD runs 30-50 %
  slower for an hour and a half before anyone noticed.
- **Other programs are kept off the machine.** Under WSL2 the programs of the Windows host
  take processor time from the virtual machine without appearing in it, so a case cannot see
  them. `scripts/host_load.ps1` measures them on the host: every 30 s the share of all logical
  CPUs used by every Windows process except the virtual machine, read from the performance
  counters (which also cover the virus scanner and other protected processes), with the
  busiest processes. `run_suite.py --host-load FILE` waits before every case until three
  minutes have stayed below 8 %, records the samples that overlap the case in
  `machine.host_load`, and measures a case again when one of them reached 8 %; the report marks
  a case kept above the limit as not comparable (D-084). Without `--host-load` nothing is
  checked. This exists because it happened too: a browser took 15 to 21 % of the CPUs for an
  hour of a CCSD pass, and the PySCF baselines of two systems fell into that hour while their
  HyperQC rows did not. The gate cannot see load inside the virtual machine: run nothing else
  in WSL2 while a suite runs.
- **The contraction backend of GPU4PySCF is recorded.** Every record states whether
  GPU4PySCF, if it was imported, contracted with cuTENSOR or with `cupy.einsum`.

Three fairness corrections are built in and noted in the reports:

1. GPU4PySCF is not charged for re-evaluating the Hartree-Fock energy inside its MP2/CC
   `kernel()`.
2. PySCF is run in three CPU configurations so that HyperQC is compared with the best of them.
3. GPU4PySCF is run with cuTENSOR loaded. With the pip wheels used here (CuPy 14,
   `cutensor-cu12`) a plain process cannot import `cupyx.cutensor`, because the loader does
   not find the cuTENSOR libraries, and GPU4PySCF then contracts with `cupy.einsum` after a
   one-line warning. HyperQC pre-loads those libraries in its own processes, so its runs that
   delegate to GPU4PySCF had cuTENSOR while GPU4PySCF called directly did not: the first SCF
   measurements showed HyperQC "1.2 to 1.36 times faster than GPU4PySCF" for nothing but
   that reason. The benchmark worker now performs the same pre-load for the GPU4PySCF
   engines, the installation as it is remains available as `gpu4pyscf@stock`, and ratios
   against GPU4PySCF use the faster of the two.

## Engines

| Name | What it is |
|---|---|
| `pyscf@stock` | PySCF exactly as installed from PyPI |
| `pyscf` | PySCF with AVX2 BLAS kernels (`OPENBLAS_CORETYPE=Haswell`) |
| `pyscf@tuned` | as `pyscf`, with one BLAS thread (`OPENBLAS_NUM_THREADS=1`) |
| `gpu4pyscf@stock` | GPU4PySCF exactly as installed from PyPI (float64; no cuTENSOR here) |
| `gpu4pyscf`, `gpu4pyscf-fp32` | GPU4PySCF with cuTENSOR loaded, in float64 / its float32 DF-MP2 mode |
| `hyperqc-cpu`, `-cuda`, `-hybrid` | HyperQC with the device forced, float64 |
| `hyperqc-auto` | HyperQC choosing the device, float64 (`strict`) |
| `hyperqc-balanced` | HyperQC choosing the device, `balanced` precision |

## Running

```bash
python benchmarks/run_suite.py --list                 # suites and their cases
python benchmarks/run_suite.py --suite smoke          # two tiny cases, checks the tooling
python benchmarks/run_suite.py --suite mp2 --resume   # skips cases that already have a record
python benchmarks/run_suite.py --suite cc --only benzene
python benchmarks/report.py reports/raw/mp2 --out reports/benchmarks --name mp2
```

Suites: `smoke`, `mp2`, `mp2-more`, `mp2-large`, `mp2-memory` (small VRAM/RAM budgets), `scf`,
`cc`, `cc-small` (two small molecules around the CCSD routing thresholds), `cc-memory` (one
CCSD case at a larger `max_memory`). Records are written to `reports/raw/<suite>/` (not in
version control); reports to `reports/benchmarks/` as Markdown, CSV, JSON and PNG figures.

For numbers that go into a document, under WSL2, start the host-load monitor on the Windows
side first and leave it running (`-KeepAwake` also keeps the laptop from sleeping on idle
while it is on mains power; it changes no setting):

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\host_load.ps1 -Out reports\raw\host_load.txt -KeepAwake
```

```bash
python benchmarks/run_suite.py --suite cc --resume --host-load reports/raw/host_load.txt
```

`--host-load-limit`, `--host-quiet-min`, `--host-timeout` and `--attempts` change the limit
(8 %), the quiet period before a case (3 min), how long to wait for it (12 h) and how often a
disturbed case is measured before its record is kept and marked (3). The monitor stops when
`reports\raw\host_load.txt.stop` exists.

A single case:

```bash
python benchmarks/run_case.py --system benzene --basis cc-pvtz --method df-mp2 \
       --engine hyperqc-balanced --frozen-core --repeats 3
```

## Adding a system

Add an entry to `_REGISTRY` in `benchmarks/molecules.py` (generated geometry or an XYZ file
under `benchmarks/geometries/` with its source and licence), then reference it in a suite in
`benchmarks/run_suite.py`.

## Reading the results

- Compare against "best PySCF" and "best GPU4PySCF", not the "as installed" rows, unless you
  are describing what a user gains without touching their environment.
- Sub-second cases scatter by tens of percent on a laptop; look at min and max.
- A speed-up measured on a 6 GB laptop GPU with slow float64 says little about a workstation
  card, and vice versa.
