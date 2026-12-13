# Project status

Last updated 2026-12-13. Version 0.1.0, pre-alpha. Nothing has been published; all
commits are local.

## In one paragraph

HyperQC accelerates three things on the reference laptop (4-core Ryzen 5 7235HS, RTX 3050
Laptop 6 GB, WSL2): closed-shell DF-MP2 with its own CPU+GPU kernels, closed-shell CCSD and
DF-CCSD by dividing every amplitude update between GPU and CPU (the particle-particle
ladder, the `(ov|vv)` terms and one of the two `(vo|ov)` chains on the GPU), and SCF by
choosing between PySCF (with a corrected thread configuration) and GPU4PySCF from measured
crossovers. Every other method runs on stock PySCF with an explicit warning. 283 tests pass;
every kernel is tested against PySCF. The final measurement round is complete: 174 benchmark
cases in six suites, none failed; the HyperQC CCSD cases were measured again after each of
the two CCSD changes that followed it.

## Measured results

Warm medians from the final round, against the fastest of three PySCF configurations and the
faster of two GPU4PySCF configurations. Geometric mean with the range in parentheses;
`BENCHMARK_RESULTS.md` has the tables and the caveats.

| Workload | Result |
|---|---|
| DF-MP2, float64, against GPU4PySCF | 1.90 times faster (1.42 to 2.80, five systems) |
| DF-MP2, float64, against PySCF | 1.80 times faster (1.20 to 2.17) |
| DF-MP2, verified float32, against GPU4PySCF float32 | 1.75 times faster (1.43 to 2.48) |
| DF-MP2, verified float32, against PySCF | 3.25 times faster (1.41 to 5.02) |
| DF-CCSD, float64, against PySCF | 7.26 times faster (3.76 to 14.94, five systems). GPU4PySCF has no DF-CCSD |
| Conventional CCSD, float64, against PySCF | 1.73 times (0.83 to 2.56, five systems): 2.3 to 2.6 on the three mid-size systems, 1.4 on the largest at a tight `max_memory`, 0.83 on the smallest, which is left to PySCF and runs as fast as PySCF when the two are measured side by side (D-083) |
| Conventional CCSD, float64, against GPU4PySCF | 6.95 times faster (1.83 to 25.7, three systems); GPU4PySCF's CCSD is slower than PySCF on this machine |
| CCSD with float32 increments | no gain over float64; at the largest size the mode runs the ladder in float64 |
| DF-RHF and DF-RKS against GPU4PySCF | no gain: HyperQC delegates to it (0.95 to 1.01 and 0.86 to 1.00 times) |
| DF-RHF and DF-RKS against PySCF | through GPU4PySCF: 1.6 to 1.7 times faster for RHF above 480 basis functions, 2.3 to 2.5 times for RKS from 120; parity below |
| HyperQC CPU-only mode against tuned PySCF, DF-MP2 | not faster (0.90 to 1.06 times) |
| DF-MP2 tiled into 0.25 GiB of VRAM | 1.19 times the time of the unlimited run |
| First call of a process | about 2 s more than a warm call |

## Against the targets of the brief

| Target | Outcome |
|---|---|
| At least 1.2x over GPU4PySCF on selected workloads | Met for DF-MP2 (1.42x to 2.80x in float64, 1.43x to 2.48x in float32). Met in the letter for conventional CCSD (1.83x to 25.7x), where GPU4PySCF is itself slower than PySCF here. Not met for SCF, which is delegated to GPU4PySCF |
| Higher speed-ups from hybrid execution, mixed precision, memory tiling | Hybrid float64 DF-MP2: 1.59x to 2.30x over HyperQC's CPU-only mode. Verified float32 DF-MP2: 3.25x over the best PySCF configuration. CCSD: the gain comes from dividing each iteration between the devices by term; float32 adds none. Memory tiling works and costs 1.14x to 1.26x under the VRAM limits measured |
| Outperform multithreaded PySCF | DF-MP2: 1.20x to 2.17x. DF-CCSD: 3.8x to 14.9x. Conventional CCSD: 1.4x to 2.6x on four systems, 0.83x on the smallest (equal when measured side by side, D-083). SCF: only through GPU4PySCF, on the larger systems |
| No silent loss of accuracy | Met: float64 by default; every reduced-precision result carries a measured error and `balanced` reverts to float64 when its tolerance is exceeded |
| Universal acceleration of PySCF | **Not met.** Three method families are accelerated; the rest falls back with a warning (`COMPATIBILITY.md`) |

## Milestones

| | Milestone | State |
|---|---|---|
| M1 | Research and environment | Done |
| M2 | Baselines (PySCF in three CPU configurations, GPU4PySCF in two) | Done |
| M3 | Mathematical backend | Partial: contractions and dense linear algebra; no FFT, sparse or iterative solvers |
| M4 | Memory system | Done for the kernels that exist |
| M5 | Heterogeneous execution | Partial: shared work queue, asynchronous pipeline, term-level split; no general task graph |
| M6 | HF / DFT / MP2 | Closed-shell DF-MP2 done; SCF delegated; UMP2 and gradients on PySCF |
| M7 | CCSD / (T) | Partial: ladder, `(ov|vv)` terms and one `(vo|ov)` chain on the GPU, the rest of an iteration on the CPU; integral transformation and (T) on PySCF |
| M8 | Extended methods | Not started (fallback with warning) |
| M9 | Advanced optimisation | Partial: verified mixed precision, streamed fit, online CPU-kernel choice |
| M10 | Production readiness | Partial: CLI, tests, documentation, examples, a wheel that builds and imports locally; no CI run, no release, one machine |

Details per milestone and the ordered list of next steps: `ROADMAP.md`. Small open items:
`TODO.md`.

## What works

- `hyperqc.accelerate()` for `mp.dfmp2.DFMP2`, `cc.CCSD` on RHF (conventional and
  density-fitted) and SCF objects; `device` = auto / cpu / cuda / hybrid; `precision` =
  strict / balanced / experimental_fast (DF-MP2 and CCSD).
- Hardware discovery, calibration, budgets; thread-pool control.
- Tensor backend: `einsum`, `matmul`, `tensordot`, `eigh`, `cholesky`, `solve`, `svd` with
  CPU, GPU and split placement, VRAM tiling and CPU fallback.
- Memory manager: budgets for VRAM, RAM, pinned memory and disk; tiled tensors; out-of-core
  DF-MP2 under small budgets.
- Profiling: regions, CPU/GPU overlap, transfers, decisions, fallbacks, peak memory.
- Command line: `doctor`, `hardware`, `calibrate`, `validate`, `benchmark`, `report`,
  `compatibility`.
- Benchmark tooling: one process per case, cached reference SCF, three PySCF CPU
  configurations, GPU4PySCF with and without cuTENSOR and in float32, machine-state guard
  (mains power, suspends, CPU and GPU speed probes), reports in Markdown, CSV, JSON and PNG.

## What does not

See `KNOWN_LIMITATIONS.md`. The most important points:

- PySCF 2.10 to 2.15.1 have been tested (D-085). The divided CCSD update switches itself
  off, with a warning, for any other source of PySCF's `update_amps` until it has been
  verified there.
- One test machine. Constants that should come from calibration (SCF delegation sizes, the
  CCSD routing thresholds, the BLAS-thread rules) are measured values for this laptop, and
  the CCSD ones were set on molecules that are partly the same as the benchmark systems.
- No gain without a GPU, and none for SCF beyond what GPU4PySCF and a correct thread
  configuration give.
- CCSD: the CPU part of an iteration and the integral transformation now limit it. The
  division needs 1.2 GiB of VRAM next to the ladder for the largest system measured and does
  not fit for much larger ones on a 6 GB card (those keep only the ladder on the GPU).
  Float32 brings nothing for CCSD, and at a tight `max_memory` the GPU runtime's resident
  memory slows the CPU part down (HyperQC warns).
- The first accelerated call in a process costs about 2 s more than a warm one.
- Open-shell methods, (T), gradients, excited states, multireference and periodic
  calculations are PySCF fallbacks.
- The out-of-core DF-MP2 path is covered by tests but by no benchmark: the RAM limit of the
  `mp2-memory` suite was not small enough to force it.
- No CI has run; no wheel has been installed on a second machine; native Windows is untested.

## Reproducing

```bash
bash scripts/setup_env.sh && source ~/.venvs/hyperqc/bin/activate && pip install -e ".[dev]"
python -m pytest tests -q -p no:cacheprovider     # 283 passed on the reference machine
hyperqc validate
python benchmarks/run_suite.py --suite mp2 --repeats 3      # the other suites: BENCHMARK_RESULTS.md
python benchmarks/report.py reports/raw/mp2 --out reports/benchmarks --name mp2
```

The whole round takes roughly four hours on mains power. The runner waits for mains power,
discards a case that ran on battery or across a suspend, and skips valid records with
`--resume`.

Environment of the measurements: `reports/environment_freeze_linux.txt`,
`reports/hardware_profile_wsl.md`, `reports/calibration_wsl.json`.

## History

| Commit | Content |
|---|---|
| `c23ae51` | Repository skeleton, hardware discovery, calibration, core runtime |
| `9ca476c` | DF-RMP2 on the heterogeneous runtime, benchmark worker, literature review |
| `ac57f5a` | Streamed metric fit, small-problem routing, benchmark suite runner |
| `466b450` | SCF adapter: thread budget and measured GPU4PySCF crossovers; compatibility matrix |
| `2849e12` | Command line interface |
| `944339b` | Closed-shell CCSD: ladder on the GPU, concurrent with the CPU terms |
| `fda3852` | CCSD: lazy cuTENSOR start-up, one-pass sample read; benchmark protocol fix |
| `09813af` | Benchmarks record the machine state and wait for mains power |
| `80f52f4` to `9808304` | Start-up cost (stream blocks, CUDA-free calibration key), optional BLAS-thread limit for CCSD, GPU speed probe |
| `7465308` | GPU4PySCF baseline with cuTENSOR loaded |
| `2f70297` | CCSD warns when `max_memory` squeezes PySCF's blocks; `cc-memory` suite |
| `f6ed31b` | SCF adapter decides small jobs by size before looking for GPU4PySCF |
| `c43863b` | CCSD: one BLAS thread for a step whose route HyperQC chose; routing thresholds from measured savings |
| `9a52042` | CCSD: the BLAS limit is lifted when `max_memory` squeezes PySCF's blocks; `cc-small` suite |
| `785153f` | Final measurement round: reports and result documents |
| `29649ad` | CCSD: the amplitude update divided by term between GPU and CPU (D-080) |
| `0696caa` | CCSD: the GPU terms get the VRAM before the float32 copy of the ladder integrals (D-081) |
| `db0112d` | CCSD: the divided update only with a PySCF source it was compared with (D-082) |
