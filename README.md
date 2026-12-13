# HyperQC

Adaptive heterogeneous CPU+GPU acceleration for [PySCF](https://pyscf.org) on consumer
hardware: a multicore CPU, one NVIDIA GPU with a few GB of memory, ordinary RAM.

```python
import hyperqc
from pyscf import gto, scf, cc
from pyscf.mp import dfmp2

mol = gto.M(atom="O 0 0 0.117; H 0 0.757 -0.470; H 0 -0.757 -0.470", basis="cc-pvtz")
mf = hyperqc.accelerate(scf.RHF(mol).density_fit()).run()   # GPU4PySCF or PySCF, whichever is faster here
pt = hyperqc.accelerate(dfmp2.DFMP2(mf, frozen=1), precision="balanced")   # verified float32 where it pays
pt.kernel(with_t2=False)
mycc = hyperqc.accelerate(cc.CCSD(mf, frozen=1))            # each iteration divided between GPU and CPU
mycc.kernel()
print(hyperqc.performance_report())
```

`accelerate()` returns an object of the same PySCF class family. Where HyperQC has nothing
faster, the calculation runs on stock PySCF and says so. (For a molecule as small as the one
above the SCF and the MP2 step stay on PySCF in float64 and only the CCSD step uses the GPU;
the report at the end lists those decisions.)

**Status: pre-alpha research code.** Developed and measured on a single laptop
(Ryzen 5 7235HS, 4 cores; RTX 3050 Laptop, 6 GB; WSL2). Not published anywhere. Read
[`PROJECT_STATUS.md`](PROJECT_STATUS.md) and [`KNOWN_LIMITATIONS.md`](KNOWN_LIMITATIONS.md)
before relying on it.

## What it does today

| Method | What HyperQC does | Status |
|---|---|---|
| DF-MP2, closed shell | own kernels: three-index integrals streamed from the CPU to the GPU, pair energies on GPU, CPU or both; optional verified float32 | fully accelerated |
| CCSD and DF-CCSD, closed shell | in every iteration the particle-particle ladder, the `(ov|vv)` terms and one of the two `(vo|ov)` chains on the GPU while the CPU evaluates the rest; optional verified float32 for the ladder | partially accelerated |
| RHF, UHF, RKS (with or without DF) | delegated to GPU4PySCF above a measured size, otherwise PySCF with a corrected thread configuration | delegated |
| everything else | stock PySCF, with a warning | fallback |

The full table, per PySCF class, is [`COMPATIBILITY.md`](COMPATIBILITY.md)
(`hyperqc.compatibility_matrix()` returns it as data).

## Measured on the reference laptop

Warm medians, same machine, same inputs, energies checked against PySCF in every case. PySCF
was run in three CPU configurations and GPU4PySCF in two; HyperQC is compared with the
fastest of each. Tables, protocol and caveats: [`BENCHMARK_RESULTS.md`](BENCHMARK_RESULTS.md).

| Workload | HyperQC against | Speed-up (geometric mean, range) |
|---|---|---|
| DF-MP2, float64, 5 systems | GPU4PySCF | 1.90x (1.42x to 2.80x) |
| DF-MP2, float64 | best PySCF configuration | 1.80x (1.20x to 2.17x) |
| DF-MP2, verified float32 | GPU4PySCF float32 | 1.75x (1.43x to 2.48x) |
| DF-MP2, verified float32 | best PySCF configuration | 3.25x (1.41x to 5.02x) |
| DF-CCSD, float64, 5 systems | best PySCF configuration | 7.26x (3.76x to 14.94x) |
| CCSD with conventional integrals, float64, 5 systems | best PySCF configuration | 1.73x (0.83x to 2.56x) |
| DF-RHF, 5 systems, and DF-RKS, 4 systems | GPU4PySCF | none: HyperQC delegates to it |

Things the table does not say:

- The first accelerated call in a process costs about 2 s more than a warm one. For small
  systems a single calculation in a fresh process is faster with plain PySCF.
- Without a GPU, HyperQC is not faster than a well-configured PySCF.
- For CCSD the integral transformation, (T) and a part of every iteration stay on the CPU.
  The smallest system measured is left to PySCF and is slower than tuned PySCF (0.83x);
  float32 brings no gain for CCSD; conventional CCSD of the largest system needs more
  `max_memory` than PySCF alone to keep its speed (1.4x at 3000 MB, 2.0x at 4000 MB); and
  that system is close to the largest whose GPU terms fit on a 6 GB card.
- GPU4PySCF has no DF-CCSD, and its conventional CCSD is slower than PySCF on this machine.
- One machine. On this GPU float64 is only 1.5 times as fast as the CPU while float32 is 29
  times faster than float64; a card with fast float64 would give different ratios.

## How it gets its speed

- **It measures the machine.** A short calibration gives GEMM rates per device and precision,
  transfer bandwidth, and the gain of running both devices.
- **It does not assume the GPU wins.** Small problems stay on PySCF; float64 work is shared
  between CPU and GPU from one work queue; whole methods go to GPU4PySCF where that is faster.
- **It splits work by suitability.** In DF-MP2 the CPU generates integrals while the GPU
  transforms, fits and contracts them. In CCSD the GPU evaluates the ladder and the terms
  whose integrals fit on the card while the CPU does the rest of the same iteration.
- **Reduced precision is opt-in and verified.** `precision="balanced"` runs the bulk matrix
  products in float32 and checks them against float64 in every calculation
  ([`docs/precision.md`](docs/precision.md)). Float64 (`"strict"`) is the default.
- **Memory is budgeted.** Tensors are tiled to the VRAM, RAM and disk budgets; exceeding the
  card is a planned fallback, not a crash.
- **It tells you what happened.** `obj.hyperqc_info` and `hyperqc.performance_report()` list
  routes, devices, CPU/GPU overlap, transfers, precision checks and fallbacks.

## Installation

```bash
git clone <this repository> HyperQC && cd HyperQC
bash scripts/setup_env.sh              # isolated virtual environment; HYPERQC_CPU_ONLY=1 for no GPU
source ~/.venvs/hyperqc/bin/activate
pip install -e ".[dev]"
hyperqc doctor                         # environment check
hyperqc validate                       # HyperQC against PySCF on small molecules
```

Linux or WSL2, Python 3.10 to 3.12, PySCF 2.10 or later; for the GPU paths an NVIDIA driver and
CuPy for CUDA 12. The CPU-only installation works on its own. Nothing is installed
system-wide. Details: [`docs/installation.md`](docs/installation.md).

## Documentation

| | |
|---|---|
| [`docs/quickstart.md`](docs/quickstart.md) | the API by example |
| [`docs/api_reference.md`](docs/api_reference.md) | arguments, options, tuning keys, result fields |
| [`docs/precision.md`](docs/precision.md) | what the precision modes change and how errors are controlled |
| [`docs/performance_tuning.md`](docs/performance_tuning.md) | BLAS kernels, thread pools, memory budgets |
| [`docs/architecture.md`](docs/architecture.md) | layers and data flow |
| [`docs/benchmarking.md`](docs/benchmarking.md) | protocol, engines, how to re-run |
| [`docs/developer_guide.md`](docs/developer_guide.md) | rules, adding a method |
| [`examples/`](examples/) | five runnable scripts |
| [`BENCHMARK_RESULTS.md`](BENCHMARK_RESULTS.md) | measured results and caveats |
| [`DECISIONS.md`](DECISIONS.md) | design decisions with their evidence |
| [`research/`](research/INDEX.md) | literature review, existing implementations, open questions |

## Command line

```
hyperqc doctor          environment check (exit status 1 on a problem)
hyperqc hardware        hardware profile
hyperqc calibrate       measure device rates
hyperqc validate        compare with PySCF on small molecules
hyperqc benchmark       quick DF-MP2 comparison
hyperqc report DIR      build reports from benchmark records (source checkout only)
hyperqc compatibility   method status table
```

## Repository layout

```
src/hyperqc/    the package: adapters, kernels, core (scheduler, cost model), memory, hardware
tests/          pytest suite; every kernel is compared with PySCF
benchmarks/     one-process-per-case worker, suites, report generator
examples/       runnable scripts
docs/           guides
research/       literature review, source analysis, catalogue of verified sources
reports/        hardware profile, calibration, benchmark reports
```

## Licence and credit

Apache License 2.0 ([`LICENSE`](LICENSE)). HyperQC builds on PySCF, libcint, CuPy and, when it
delegates, GPU4PySCF; please cite them ([`CITATION.cff`](CITATION.cff),
[`research/INDEX.md`](research/INDEX.md)).
