# HyperQC: notes for an AI assistant (or a new developer) working in this repository

HyperQC is a Python library that accelerates PySCF calculations on one consumer machine
(multicore CPU + one NVIDIA GPU). Read `PROJECT_STATUS.md` first for what works, then
`docs/developer_guide.md` for the rules.

## Environment

- Development and all measurements happen under **WSL2 Ubuntu 24.04** in the virtual
  environment `~/.venvs/hyperqc` (created by `scripts/setup_env.sh`). GPU4PySCF has no
  Windows wheel.
- From Windows Git Bash, run anything inside that environment with
  `MSYS_NO_PATHCONV=1 wsl -d Ubuntu-24.04 -- bash scripts/wsl_run.sh <command>`.
- Do not install anything system-wide, change drivers, or touch global Python packages.
- Nothing is published anywhere. Commits are local.

## Commands

```bash
python -m pytest tests -q -p no:cacheprovider     # ~70 s with a GPU; must stay green
hyperqc validate                                   # energies against PySCF, small molecules
hyperqc compatibility --write                      # regenerate compatibility.json / COMPATIBILITY.md
python benchmarks/run_suite.py --suite smoke       # benchmark tooling check
python benchmarks/run_suite.py --suite cc --resume # a real suite (one process per case)
python benchmarks/report.py reports/raw/cc --out reports/benchmarks --name cc
```

## Where things are

| Path | Contents |
|---|---|
| `src/hyperqc/api.py` | `accelerate()` and the handler registry |
| `src/hyperqc/adapters/` | PySCF subclasses: `mp.py` (DF-MP2), `cc.py` (CCSD), `scf.py` (delegation); `cc_cpu.py` (the CPU share of a CCSD update, adapted from PySCF) |
| `src/hyperqc/kernels/` | numerical kernels on plain arrays: `mp2.py`, `ccsd.py` (ladder), `ccsd_terms.py` (other CCSD terms on the GPU), `integrals.py`, `contractions.py` |
| `src/hyperqc/core/` | cost model, scheduler (CPU+GPU work sharing), dispatcher (tensor backend), profiler |
| `src/hyperqc/memory/` | budgets, tiled tensors, pinned transfers, device cache |
| `src/hyperqc/hardware/` | discovery, calibration, capabilities, thread control |
| `src/hyperqc/precision/` | precision policies and error estimators |
| `src/hyperqc/compatibility.py` | the method status matrix (source of the JSON and Markdown files) |
| `benchmarks/` | `run_case.py` (one case, one process), `run_suite.py`, `report.py`, `molecules.py` |
| `research/` | literature review, analysis of existing codes, verified source list |

## Rules that are easy to break

1. Never claim a speed-up or a working path that has not been measured or tested here.
   Benchmark numbers in documents come from `reports/benchmarks/`; do not edit them by hand.
2. Every fallback is visible: `HyperQCFallbackWarning`, `obj.hyperqc_info`, the profiler.
3. Float64 is the default; reduced precision is opt-in and always reports a measured error.
4. No monkey-patching of PySCF/NumPy and no global state changes that outlive a call.
5. Device memory is reserved through the memory manager and released by reference counting;
   finalisers never block. Return CuPy pool blocks to the driver after large objects go away
   (WSL2 pages over-committed VRAM instead of failing, which is about ten times slower).
6. The GPU on the development machine is slow in float64 (about 1.5 times the CPU's GEMM
   rate) and fast in float32 (about 29 times its own float64 rate). Design decisions here
   depend on that ratio; check `DECISIONS.md` before generalising.
7. PySCF sizes its blocks from `max_memory` minus the resident set size. Anything that adds
   resident memory changes PySCF's speed.
8. Record design decisions with their evidence in `DECISIONS.md`; update `TODO.md`,
   `KNOWN_LIMITATIONS.md`, `PROJECT_STATUS.md` and `BENCHMARK_RESULTS.md` with the code.
9. Large downloads (`vendor/`), raw benchmark records (`reports/raw/`) and scratch files stay
   out of version control.

## Gotchas

- Benchmarks are only valid on mains power. `run_suite.py` waits for it and records the power
  state, suspends and a speed probe with every case; do not pass `--allow-battery` for
  numbers that go into a document.
- Other Windows programs slow a case in WSL2 without appearing in it. For numbers that go into
  a document, run `scripts/host_load.ps1 -Out reports\raw\host_load.txt -KeepAwake` on the
  Windows side and pass `--host-load reports/raw/host_load.txt` to `run_suite.py` (D-084).
  Run nothing else in WSL2 meanwhile: the gate cannot see load inside the virtual machine.
  Get-Process misses protected processes (the virus scanner among them); the script reads
  the performance counters.
- `hyperqc.configure(tuning={...})` replaces the whole tuning dictionary.
- Importing GPU4PySCF changes CuPy's default allocator for the process: benchmark engines
  never share a process.
- `gpu4pyscf-libxc-cuda12x` 0.9.0 crashes on hybrid functionals on this machine; the
  environment pins 0.8.1.
- In a plain process `import cupyx.cutensor` fails with the pip wheels, and GPU4PySCF then
  contracts with `cupy.einsum` (one-line warning). HyperQC's processes pre-load the libraries
  (`_cuda_env.py`). A GPU4PySCF baseline must be run through `benchmarks/run_case.py`, which
  does the same pre-load and records the backend; `gpu4pyscf@stock` is the installation as it
  is. Compare against the faster of the two (D-077).
- PySCF's bundled OpenBLAS is single-threaded; NumPy's and SciPy's are not. See D-064.
- Editing repository files with Windows Python: open them with `encoding="utf-8", newline=""`.
  Text mode turns LF into CRLF, and the default code page cannot encode some characters the
  reports contain.
- For CCSD, `precision="balanced"` gives no speed-up on this machine and holds more VRAM;
  where the other GPU terms need that VRAM it runs the ladder in float64 (D-081). The gain of
  an accelerated CCSD depends on `max_memory` (D-078, D-079).
- naphthalene/cc-pVDZ (24 occupied, 146 virtual orbitals) is close to the largest system
  whose CCSD terms fit on the 6 GB card next to the ladder (D-080). Larger systems get the
  ladder-only division; do not extrapolate the CCSD benchmark ratios to them.
- `adapters/cc_cpu.py` is adapted from `pyscf.cc.ccsd.update_amps` and is only used while the
  PySCF class still takes its `update_amps` from there and the source of that function and of
  `_add_ovvv_` has a digest listed in `adapters/cc.py` (`VERIFIED_UPDATE_AMPS`; PySCF 2.8.0 to
  2.15.1, D-085).
  After a PySCF upgrade run `tests/test_ccsd_terms.py`: it compares the split update term by
  term with the installed PySCF on random amplitudes, and one test fails with the new digest
  until it is added to that table (D-080, D-082).
