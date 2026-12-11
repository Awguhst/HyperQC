# Developer guide

## Layout

```
src/hyperqc/        the package (see docs/architecture.md)
tests/              pytest suite; every kernel is compared with PySCF
benchmarks/         worker (run_case.py), suites (run_suite.py), reports (report.py), molecules
scripts/            environment setup, vendor fetching, licence collection
research/           literature review, source analysis, catalogue of sources
reports/            hardware profile, calibration, benchmark reports
docs/               user and developer documentation
```

## Working on the code

```bash
bash scripts/setup_env.sh && source ~/.venvs/hyperqc/bin/activate && pip install -e ".[dev]"
python -m pytest tests -q                     # about a minute with a GPU
HYPERQC_TEST_SLOW=1 python -m pytest tests -q # includes the slow cases
hyperqc validate
```

Tests marked `gpu` or `gpu4pyscf` are skipped when the hardware or package is missing; they
never pass silently. `HYPERQC_DISABLE_CUDA=1` makes HyperQC behave as on a CPU-only machine.

## Rules this code base follows

1. **A kernel is finished when it is tested against PySCF and benchmarked**, not when it runs.
   Record what was measured in `DECISIONS.md`.
2. **No fake paths.** If something falls back, it says so (`HyperQCFallbackWarning`,
   `hyperqc_info`, the profiler's fallback list). A test that needs a GPU is skipped without one.
3. **Float64 unless the user asked otherwise**, and reduced precision always carries a
   measured error.
4. **Nothing global.** No monkey-patching of PySCF or NumPy; thread-pool limits are context
   managers that restore the previous state; configuration changes go through
   `hyperqc.configure` / `config_context`.
5. **Every device tensor has an owner and a budget.** Reserve through the memory manager,
   release deterministically (reference counting, not the garbage collector), never block in
   a finaliser.
6. **Prefer the upstream implementation** unless a measurement shows a gain; say which
   measurement.
7. **The compatibility matrix must not promise more than `accelerate()` delivers**
   (`tests/test_hardware.py` checks this). Regenerate the files after editing
   `compatibility.py`: `hyperqc compatibility --write`.

## Adding an accelerated method

1. Profile PySCF's implementation and find the narrowest override point that contains the
   cost (a method of the class or of its integral object).
2. Write the kernel in `kernels/` against plain arrays: no PySCF objects inside.
   Use `core.scheduler.run_partitioned` for work both devices can share,
   `memory.allocator` for budgets, `precision.policies` for the numerical policy.
3. Write the adapter in `adapters/` as a subclass of the PySCF class. Keep PySCF's attribute
   names and return values. Decide the route (HyperQC kernel, PySCF, delegation) in one place
   and record it with `profiler.record_decision` and in `hyperqc_info`.
4. Register a handler in `api.py` and update `compatibility.py`.
5. Tests: kernel against a PySCF reference for every device, plan and precision mode;
   adapter energies and derived quantities against stock PySCF; every fallback; resource
   release.
6. Add cases to a benchmark suite, run them against PySCF and GPU4PySCF, and write down what
   you find, including when the answer is "not faster".

## Things that cost time once already

- CuPy's memory pool keeps freed blocks. Under WSL2 that can push the card into shared-memory
  paging. Return blocks to the driver when a large object goes away.
- A `ThreadPoolExecutor` worker can be gone before the finaliser of the object that owns it
  runs. Never wait for it there.
- `cudaStreamSynchronize` spins a CPU core. Use `hardware.calibration.gpu_wait`.
- A thread that calls into libcint or OpenMP code from a new Python thread pays 10-20 ms for a
  new OpenMP team each time.
- PySCF chooses block sizes from `max_memory - current RSS`; anything that raises the RSS
  (CUDA, large host buffers) changes PySCF's performance. A cuTENSOR self-test at start-up
  (0.7 GB resident) once made a CCSD that never used cuTENSOR 70 % slower.
- h5py reads a scattered row selection one row at a time. Read sequentially and pick.
- A cached reference SCF and a freshly converged one leave different things in memory
  (`mf._eri`). Benchmarks must make that state explicit.
- A laptop on battery is a different machine. Sustained runs were 30-50 % slower with the
  charger unplugged, short ones about 10 %; one case also contained eight minutes of standby.
  The benchmark worker records the power state and the suite runner refuses to measure on
  battery (`benchmarks/machine_state.py`).
- Probes that catch every exception hide bugs: the hardware probe once swallowed a `NameError`
  and reported "no GPU". There is a test for probe errors now.
