# API reference

The public interface is small. Everything listed here is importable from `hyperqc`; the
objects returned by `accelerate()` are subclasses of the PySCF classes they replace.

## `hyperqc.accelerate(obj, device=None, precision=None)`

Returns a PySCF-compatible object for the same calculation.

| Argument | Values | Meaning |
|---|---|---|
| `obj` | a PySCF method object | `mp.dfmp2.DFMP2`, `cc.CCSD` on RHF (conventional or density-fitted), `scf.RHF/UHF/RKS/...` |
| `device` | `"auto"`, `"cpu"`, `"cuda"`, `"hybrid"`, `None` | placement policy; `None` uses the configured default (`"auto"`) |
| `precision` | `"strict"`, `"balanced"`, `"experimental_fast"`, `None` | numerical policy; `None` uses the configured default (`"strict"`) |

- A method without an accelerated path is returned **unchanged**, with a
  `HyperQCFallbackWarning` that names the compatibility status.
- `device="cuda"` raises when no usable GPU exists; `"auto"` never raises for that reason.
- The call is idempotent: accelerating an accelerated object returns an equivalent object.
- An invalid `device` or `precision` raises `ValueError`.

Attributes added to the returned object:

| Attribute | Content |
|---|---|
| `hyperqc_device`, `hyperqc_precision` | the policies in effect |
| `hyperqc_info` | what was done, filled in by `kernel()` (see below) |
| `to_pyscf()` | the equivalent stock PySCF object (DF-MP2 and CCSD adapters) |

`hyperqc_info` after `kernel()`:

- **DF-MP2:** `route` (`"hyperqc"` or `"pyscf"` with a `reason`), `integrals` (how the
  three-index tensor was built, where it lives, timings), `pairs` (`device`, `partition`,
  `gpu_gemm_dtype`, `cpu_kernel`, block shape, `verification` with the float32 error bound,
  `reverted`, `notes`).
- **CCSD:** `route`, `reason` when PySCF ran, `device`, `overlap`, `blas_threads`, and
  - `ladder`: `source` (`"vvvv"` or `"vvL"`), `scheme` (`"fp64"`, `"delta"`, `"fp32"`), `plans`
    (per precision: plan type and device bytes), call counts (`calls`, `fp64_device`,
    `fp64_cpu`, `fp32`, `references`), times (`setup_seconds`, `seconds`, `seconds_fp64`,
    `seconds_fp32`, `seconds_verify`), measured errors (`max_error`, `max_error_over_change`,
    `last_error`, `last_error_over_change`), `notes`. In `balanced` mode `scheme` is
    `"fp64"` with a note when the float32 integrals were freed for the other GPU terms;
  - `terms`: the rest of the amplitude update. `device` is `"cuda"` when the `(ov|vv)` terms
    and one chain of the `(vo|ov)` loop ran on the GPU next to HyperQC's CPU share
    (`device_bytes`, `k_batch`, `setup_seconds`, `calls`, `seconds`, and `seconds_first`,
    the part of `seconds` until the intermediate for the CPU was handed over), or `"cpu"`
    with the `reason` why PySCF's `update_amps` ran instead;
  - `memory`: `max_memory_mb`, `min_headroom_mb`, `resident_peak_mb`, the smallest block
    of the CPU terms `min_block` of `nvir` with the loop it belongs to (`min_block_term`),
    and `limited` when the performance warning was given.
- **SCF:** `engine` (`"gpu4pyscf"` or `"pyscf"`), `reason`, `seconds`, `blas_threads` when
  PySCF ran.

## `hyperqc.configure(**options)`, `hyperqc.get_config()`, `hyperqc.config_context(**options)`

`configure` updates the global configuration and returns it; unknown keys raise `TypeError`.
`config_context` applies options inside a `with` block and restores the previous
configuration afterwards.

| Option | Default | Meaning |
|---|---|---|
| `cpu_threads` | `"auto"` | total CPU threads HyperQC may use |
| `gpu_devices` | `"auto"` | CUDA device ordinals, or `[]` for none |
| `ram_limit_gb`, `vram_limit_gb`, `pinned_limit_gb`, `disk_limit_gb` | `"auto"` | budgets for HyperQC-managed tensors per tier |
| `device` | `"auto"` | default placement policy |
| `precision` | `"strict"` | default numerical policy |
| `mixed_precision` | `False` | `True` upgrades `"strict"` to `"balanced"` |
| `adaptive_scheduling` | `True` | let the scheduler split work between CPU and GPU |
| `async_transfers` | `True` | pinned staging buffers and non-default streams for copies |
| `out_of_core` | `True` | allow large tensors to live in memory-mapped files |
| `scratch_dir` | `None` | directory for those files (`$HYPERQC_SCRATCH`, else the system temp directory) |
| `profiling` | `True` | collect timings, transfers and decisions |
| `allow_gpu4pyscf` | `True` | allow delegating SCF to GPU4PySCF |
| `warn_on_fallback` | `True` | warn when a method runs on stock PySCF |
| `verbose` | `0` | 1: decisions, 2: per-task detail |
| `tuning` | `{}` | expert overrides (below); the dictionary is replaced as a whole |

Tuning keys (all optional):

| Key | Default | Effect |
|---|---|---|
| `mp2_upstream_below_s` | 0.02 | DF-MP2: predicted pair time below which `auto` uses PySCF |
| `mp2_fp32_min_seconds` | 0.25 | DF-MP2: predicted float64 time below which `balanced` stays float64 |
| `mp2_gpu_block_bytes`, `mp2_cpu_block_bytes` | 768 MiB, 512 MiB | pair-block sizes |
| `mp2_cpu_kernel` | chosen by measurement | force the CPU pair kernel |
| `mp2_verify_pairs`, `mp2_verify_rows` | by size, 32 | size of the float64 verification sample |
| `energy_tol` | 1e-6 (`balanced`) | tolerated float32 error bound relative to `max(1, abs(E_corr))` |
| `ovl_tile_bytes` | 48 MiB | tile size of the three-index tensor |
| `ovl_streamed_fit` | `True` | fold the metric fit into the integral loop |
| `ovl_stream_block_bytes` | 64 MiB | largest block of the CPU-to-GPU integral stream (bounds the page-locked staging memory; 0: no cap) |
| `ccsd_upstream_below_s` | 0.17 | CCSD, conventional integrals: estimated CPU seconds per ladder evaluation below which `auto` uses PySCF (0: never, for both kinds of integrals) |
| `ccsd_df_upstream_below_s` | 0.01 | the same for DF-CCSD |
| `ccsd_overlap` | `True` | run the GPU parts concurrently with the CPU terms |
| `ccsd_terms_gpu` | `True` | evaluate the `(ov|vv)` terms and one chain of the `(vo|ov)` loop on the GPU (off: PySCF's `update_amps` next to the GPU ladder) |
| `ccsd_terms_batch_bytes` | 512 MiB | device memory for the unpacked `(ov|vv)` blocks of one batch of occupied orbitals |
| `ccsd_terms_unverified_pyscf` | `False` | use the divided amplitude update with a PySCF release whose `update_amps` it has not been compared with (run `tests/test_ccsd_terms.py` first) |
| `ccsd_blas_threads` | 1 | NumPy/SciPy BLAS threads during a CCSD step whose route HyperQC chose (0: pools untouched) |
| `ccsd_plan` | `"auto"` | `"symmetric"` or `"blocks"` to force the device plan |
| `ccsd_vram_fraction` | 0.92 | share of the free VRAM budget a plan may claim |
| `ccsd_block_bytes` | 1536 MiB | block size of the block plan |
| `ccsd_ladder_theta` | 1e-3 | error-to-change ratio that triggers a float64 reference |
| `ccsd_verify_pairs` | 48 | size of the float64 verification sample |
| `scf_delegate_min_nao` | 200 (HF), 60 (DFT) | basis functions above which SCF goes to GPU4PySCF |
| `scf_blas_threads` | 1 below 1000 basis functions | BLAS threads for PySCF's SCF |

Environment variables: `HYPERQC_DISABLE_CUDA=1` (behave as on a CPU-only machine),
`HYPERQC_SCRATCH` (scratch directory), `HYPERQC_CACHE_DIR` (where the calibration is cached),
`HYPERQC_TEST_SLOW=1` (run the slow tests).

## `hyperqc.performance_report(fmt="text")`, `hyperqc.reset_profile()`

What the runtime did since the last reset: timed regions, CPU/GPU busy time and their overlap,
transfers with measured bandwidth, placement decisions, fallbacks and peak memory per tier.
`fmt` is `"text"`, `"markdown"`, `"json"` (a string) or `"dict"`.

## `hyperqc.hardware_profile(refresh=False, full=False)`, `hyperqc.calibrate(quick=True, save=True)`

`hardware_profile` returns the detected `HardwareProfile` (CPU, memory, GPUs, storage,
software); `full=True` adds slow, report-only probes. `calibrate` measures GEMM rates per
device and precision, transfer bandwidth and the gain of running both devices, and caches the
result per hardware configuration; the scheduler's cost model starts from it.

## `hyperqc.get_backend(device="auto")`

`"cpu"` and `"cuda"` return the single-device backends; `"auto"` and `"hybrid"` return the
scheduling dispatcher:

```python
be.einsum(subscripts, *operands, device=None, partition="auto", memory="auto",
          precision=None, out="auto")
be.matmul(a, b, ...)      be.tensordot(a, b, axes=2, ...)
be.eigh(a, b=None)        be.cholesky(a)        be.solve(a, b, assume_a="gen")
be.solve_triangular(l, b, lower=True, trans=0)  be.svd(a, full_matrices=False)
be.asarray(a, device="host", dtype=None)        be.to_numpy(a)        be.synchronize()
```

- `device`: `"auto"`, `"cpu"`, `"cuda"`, `"hybrid"`.
- `partition`: `"auto"` (split across CPU and GPU when predicted to help), `"none"`,
  `"force"` (always split; for testing).
- `memory`: `"auto"` (tile GPU work to the VRAM budget, fall back to the CPU when a tile does
  not fit), `"incore"` (no pre-checks).
- `precision`: `"float64"`, `"float32"` or `None` (keep the operands' type). Nothing is
  down-cast unless asked.
- `out`: `"auto"` (NumPy in, NumPy out; CuPy in, CuPy out), `"host"`, `"device"`.
- After a call, `be.last_partition` describes the split of that call, or is `None`.

## `hyperqc.compatibility_matrix()`

The method status table as data: `{"hyperqc_version", "statuses", "methods", "components"}`.
Each method entry has `id`, `family`, `method`, `status`, `devices`, `precision`,
`out_of_core`, `classes` (the PySCF classes it applies to) and `notes`.

## Warnings and errors

| Name | When |
|---|---|
| `hyperqc.HyperQCFallbackWarning` | a method, or a step of it, runs on stock PySCF instead of the requested path |
| `hyperqc.HyperQCPrecisionWarning` | a reduced-precision result exceeded its tolerance (and was recomputed in float64 under `balanced`) |
| `hyperqc.errors.HyperQCMemoryError` | a kernel cannot fit its data in the device budget and has no smaller plan (adapters catch it and fall back) |

## Command line

`hyperqc doctor | hardware | calibrate | validate | benchmark | report | compatibility`; each
has `--help`. `doctor` and `validate` return a non-zero exit status when they find a problem.
