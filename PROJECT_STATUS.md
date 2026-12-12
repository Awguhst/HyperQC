# Project status

Last updated 2026-12-12. Version 0.1.0.dev0, pre-alpha. Nothing has been published; all
commits are local.

## In one paragraph

HyperQC accelerates three things on the reference laptop (4-core Ryzen 5 7235HS, RTX 3050
Laptop 6 GB, WSL2): closed-shell DF-MP2 with its own CPU+GPU kernels, closed-shell CCSD and
DF-CCSD by moving the particle-particle ladder to the GPU, and SCF by choosing between PySCF
(with a corrected thread configuration) and GPU4PySCF from measured crossovers. Every other
method runs on stock PySCF with an explicit warning. 246 tests pass; every kernel is tested
against PySCF.

## Unfinished: the final measurement round

The last benchmark round (started 2026-12-12 00:57) was interrupted when the laptop went to
sleep. It measures every suite again on the merged code, against GPU4PySCF with cuTENSOR
loaded (the earlier baseline ran without it; `BENCHMARK_RESULTS.md` explains).

| Suite | State |
|---|---|
| `mp2` | complete (55 cases) |
| `scf` | DF-RHF complete; DF-RKS 7 of 28 cases |
| `mp2-memory`, `cc`, `cc-memory` | not measured in this round |

To finish it, on mains power (the runner waits for it and skips what is already valid):

```bash
for s in scf mp2-memory cc cc-memory; do
    r=1; [ $s = scf ] && r=2; [ $s = mp2-memory ] && r=2
    python benchmarks/run_suite.py --suite $s --resume --repeats $r --timeout 3000
    python benchmarks/report.py reports/raw/$s --out reports/benchmarks --name $s
done
```

About two and a half hours. Then `BENCHMARK_RESULTS.md`, this file and `README.md` need the
CCSD, DFT and memory-limit numbers; three `scf` cases (`hyperqc-auto` on water and water5)
should be measured again because commit `8d13a1d` changed their cold run. Keep the laptop from
sleeping while it runs.

## Measured results so far

From the final round, warm medians (`BENCHMARK_RESULTS.md` has the tables and caveats):

| Workload | Result |
|---|---|
| DF-MP2, float64, against GPU4PySCF (faster configuration) | 1.90 times faster (1.42 to 2.80, five systems) |
| DF-MP2, float64, against the best PySCF configuration | 1.80 times faster (1.20 to 2.17) |
| DF-MP2, verified float32, against GPU4PySCF float32 | 1.75 times faster (1.43 to 2.48) |
| DF-MP2, verified float32, against the best PySCF configuration | 3.25 times faster (1.41 to 5.02) |
| DF-RHF against GPU4PySCF | no gain: HyperQC delegates to it (0.95 to 1.01) |
| DF-RHF against the best PySCF configuration | 1.6 to 1.7 times faster above 480 basis functions, parity below |
| HyperQC CPU-only mode against tuned PySCF, DF-MP2 | not faster (0.90 to 1.06) |
| First call of a process | about 2 s more than a warm call |
| CCSD, DF-RKS, memory limits | not re-measured yet |

## Against the targets of the brief

| Target | Outcome |
|---|---|
| At least 1.2x over GPU4PySCF on selected workloads | Met for DF-MP2 (1.42x to 2.80x in float64, 1.43x to 2.48x in float32). Not met for SCF, which is delegated to GPU4PySCF. CCSD pending |
| Higher speed-ups from hybrid execution, mixed precision, memory tiling | Hybrid float64 DF-MP2: 1.59x to 2.30x over HyperQC's CPU-only mode. Verified float32 DF-MP2: 3.25x over the best PySCF configuration. Memory tiling: works (tests); its cost is being re-measured |
| Outperform multithreaded PySCF | DF-MP2: yes, 1.20x to 2.17x against the best of three PySCF configurations. SCF: only through GPU4PySCF, on the larger systems. CCSD pending |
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
| M7 | CCSD / (T) | Partial: ladder on the GPU; other terms and (T) on PySCF |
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

- One test machine. Constants that should come from calibration (SCF delegation sizes, the
  CCSD routing threshold, the BLAS-thread rule) are measured values for this laptop.
- No gain without a GPU, and none for SCF beyond what GPU4PySCF and a correct thread
  configuration give.
- CCSD remains CPU-bound: the terms left on PySCF are about 80 % of an iteration, and at a
  tight `max_memory` the GPU runtime's resident memory slows those terms down (HyperQC warns).
- The first accelerated call in a process costs about 2 s more than a warm one.
- Open-shell methods, (T), gradients, excited states, multireference and periodic
  calculations are PySCF fallbacks.
- No CI has run; no wheel has been installed on a second machine; native Windows is untested.

## Reproducing

```bash
bash scripts/setup_env.sh && source ~/.venvs/hyperqc/bin/activate && pip install -e ".[dev]"
python -m pytest tests -q -p no:cacheprovider     # 246 passed on the reference machine
hyperqc validate
python benchmarks/run_suite.py --suite mp2 --repeats 3      # and the other suites, see above
python benchmarks/report.py reports/raw/mp2 --out reports/benchmarks --name mp2
```

Environment of the measurements: `reports/environment_freeze_linux.txt`,
`reports/hardware_profile_wsl.md`, `reports/calibration_wsl.json`.

## History

| Commit | Content |
|---|---|
| `bcec5d5` | Repository skeleton, hardware discovery, calibration, core runtime |
| `98d340b` | DF-RMP2 on the heterogeneous runtime, benchmark worker, literature review |
| `4355674` | Streamed metric fit, small-problem routing, benchmark suite runner |
| `03fe0a3` | SCF adapter: thread budget and measured GPU4PySCF crossovers; compatibility matrix |
| `b7cae9b` | Command line interface |
| `f43b872` | Closed-shell CCSD: ladder on the GPU, concurrent with the CPU terms |
| `cf87e69` | CCSD: lazy cuTENSOR start-up, one-pass sample read; benchmark protocol fix |
| `3891414` | Benchmarks record the machine state and wait for mains power |
| `a2f24f4` to `325cace` | Start-up cost (stream blocks, CUDA-free calibration key), optional BLAS-thread limit for CCSD, GPU speed probe |
| `a5fd7fa` | GPU4PySCF baseline with cuTENSOR loaded |
| `77c48e3` | CCSD warns when `max_memory` squeezes PySCF's blocks; `cc-memory` suite |
| `8d13a1d` | SCF adapter decides small jobs by size before looking for GPU4PySCF |
