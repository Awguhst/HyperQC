# Contributing

Thank you for looking at HyperQC. The project is pre-alpha; the most useful contributions right
now are measurements on other hardware and tests on other platforms.

## Before you start

Read `docs/developer_guide.md` (rules and layout) and `KNOWN_LIMITATIONS.md` (what is known
not to work). `ROADMAP.md` and `TODO.md` list what is wanted.

## What a change needs

- **Tests** that compare with PySCF. GPU tests carry the `gpu` marker.
- **A measurement** when the change is about performance: which case, which engines, cold and
  warm times, the energy difference to PySCF. Use `benchmarks/run_case.py` so that the record
  contains versions and environment.
- **An entry in `DECISIONS.md`** when a design choice was made, with the evidence.
- **An updated compatibility matrix** when the status of a method changes
  (`hyperqc compatibility --write`).
- No new mandatory dependency without discussion; the CPU-only installation must keep working.

## Reporting results from your machine

Attach the output of `hyperqc doctor`, `hyperqc hardware --json` (it contains no host name,
user name or serial numbers; check it before posting) and the benchmark report.

## Licence

Contributions are accepted under the Apache License 2.0 (`LICENSE`). Do not copy code from
GPL-licensed projects (for example mpi4pyscf) into this repository.
