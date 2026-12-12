# Architecture

HyperQC is a runtime that sits between PySCF's method classes and the hardware. It does not
contain a quantum-chemistry code of its own: an adapter replaces the expensive step of a PySCF
method with a kernel that is scheduled across CPU and GPU, and leaves the rest to PySCF.

```
 user code        hyperqc.accelerate(obj)            hyperqc.get_backend().einsum(...)
                         |                                        |
 adapters/        mp.DFRMP2   cc.CCSD / DFCCSD   scf (wrapper)    |
                         |          |               |             |
 kernels/         integrals, mp2   ccsd        (GPU4PySCF)   contractions
                         |          |                             |
 core/            scheduler (work queue) . cost_model . dispatcher . profiler
                         |
 memory/          allocator (budgets) . tensor (tiles) . transfers (pinned) . cache . out_of_core
 precision/       policies (strict / balanced / experimental_fast)
 backends/        cpu (NumPy/SciPy/BLAS)          cuda (CuPy/cuBLAS/cuTENSOR)
 hardware/        discovery . calibration . capabilities . topology (thread pools)
```

## Layers

**`hardware/`** finds out what the machine is (`discovery`), measures what it can do
(`calibration`: GEMM rates per device, precision and shape, transfer bandwidth, the gain of
running both devices), and turns configuration plus measurements into budgets
(`capabilities`). `topology` controls the thread pools: BLAS pools are limited to physical
cores while HyperQC's linear algebra runs, and restored afterwards.

**`backends/`** are thin: NumPy/SciPy on the host, CuPy on the device, with one shared
interface (`einsum`, `contract_pair`, `eigh`, `cholesky`, `solve`, ...) and an out-of-memory
guard on the device side.

**`memory/`** owns placement. `allocator.MemoryManager` keeps a budget and reservations per
tier (VRAM, RAM, pinned, disk). `tensor.TiledTensor` is a tensor addressed in tiles whose home
is whichever tier it fits in; `cache.DeviceCache` is an LRU view of host or disk tiles on the
GPU; `transfers` does accounted copies through pinned staging buffers; `out_of_core` provides
memory-mapped scratch tensors.

**`precision/`** defines the three policies and their tolerances (`docs/precision.md`).

**`core/`** decides and records. `cost_model` predicts the time of a GEMM-like operation on
each device from the calibration and corrects itself from observed timings within bounds.
`scheduler.run_partitioned` executes a list of jobs on CPU and GPU concurrently from a
double-ended queue: the GPU takes jobs from the front, the CPU from the back, so the split
follows actual progress rather than a prediction. `dispatcher` is the universal tensor
backend: per call it chooses CPU, GPU or a split, tiles to the VRAM budget, and falls back to
the CPU when the GPU cannot hold even a tile. `profiler` records regions, device busy
intervals (for the CPU/GPU overlap statistics), transfers, decisions and fallbacks.

**`kernels/`** are the method-specific hot loops:

- `integrals.py`: three-centre integrals from libcint on the CPU, transformed and fitted on
  the GPU while the next block is being generated; the metric fit is folded into the same loop
  by a windowed GEMM into a device-resident tensor when it fits in VRAM.
- `mp2.py`: DF-MP2 pair energies in pair blocks (one GEMM and one fused CUDA reduction per
  block), on the GPU, the CPU or both; float32 mode with sampled float64 verification.
- `ccsd.py`: the particle-particle ladder of closed-shell CCSD as two packed GEMMs on
  device-resident integrals, with a block plan for larger virtual spaces and the float32
  increment scheme.
- `ccsd_terms.py`: the `(ov|vv)` terms of a CCSD iteration and one of the two chains of its
  `(vo|ov)` loop on device-resident integrals, in float64, on the ladder's worker thread.
- `contractions.py`: index analysis and slicing for the dispatcher.

**`adapters/`** are subclasses of PySCF classes. `mp.DFRMP2` replaces `ao2mo` and
`init_amps`; `cc.CCSD`/`cc.DFCCSD` divide an amplitude update by term: the ladder, the
`(ov|vv)` terms and one `(vo|ov)` chain on the GPU, the other chain and the small terms on
the CPU at the same time (`cc_cpu.py`, adapted from PySCF's `update_amps`), added at the end
because every part is linear in the new amplitudes; `scf` wraps any SCF object, delegating
`kernel()` to GPU4PySCF above a measured size and otherwise running PySCF under a corrected
thread configuration.

**`api.py`** is `accelerate()`: a list of handlers, first match wins, fallback warning
otherwise. **`compatibility.py`** is the single source of the method status table.

## Two ways of using both devices

1. *Shared kernel.* The same job list is consumed from both ends (DF-MP2 pair blocks in
   float64, sliced contractions in the dispatcher). Worth at most the ratio of the summed rates
   to the faster device: 1.28x for float64 on the reference machine.
2. *Split by suitability.* Each device does what it is good at, concurrently: CPU integrals
   and float64 verification against GPU float32 GEMMs (DF-MP2 `balanced`); in CCSD the
   terms whose integrals fit on the device against the CPU's share of the same iteration,
   sized so that both finish at about the same time on the reference machine.

## Fallbacks

Every accelerated path has a CPU path, and every failure mode has a defined outcome:

| Situation | Outcome |
|---|---|
| No GPU / CuPy | CPU kernels (DF-MP2) or PySCF (CCSD, SCF); GPU tests are skipped, not passed |
| Tensor does not fit in VRAM | tiled execution from RAM or disk, or a smaller plan |
| Not even a tile fits / device OOM mid-run | the job is requeued to the CPU; for CCSD, PySCF's routine (ladder) or PySCF's whole `update_amps` (other terms), from that iteration on |
| Measured float32 error above tolerance | automatic float64 recomputation (`balanced`) |
| Method without a HyperQC kernel | unchanged PySCF object and `HyperQCFallbackWarning` |
| Problem too small to pay for the device path | PySCF's own loop, recorded as a decision, no warning |
