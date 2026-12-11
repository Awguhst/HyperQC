# Performance tuning

Measured on the reference machine (4 cores / 8 threads, RTX 3050 Laptop 6 GB, WSL2); the
effects are general, the numbers are not.

## 1. Check the BLAS kernels PySCF is using

PySCF's manylinux wheels bundle OpenBLAS 0.3.3. It does not recognise CPUs released after it
and then selects very old kernels. On the reference CPU (Zen 3+) the DF-MP2 step of
anthracene/cc-pVTZ takes 12.9 s with the kernels chosen by default and 8.3 s with AVX2
kernels (coronene/cc-pVDZ: 12.3 s and 7.6 s); small systems gain little
(`reports/benchmarks/mp2.md`).

```bash
hyperqc doctor                       # reports the problem if present
export OPENBLAS_CORETYPE=Haswell     # AVX2 CPUs; must be set before Python starts
```

`scripts/wsl_run.sh` sets it for development. The benchmark reports list PySCF both ways
("as installed" and "AVX2 BLAS kernels") so that HyperQC is compared with the stronger one.

## 2. Thread pools

A PySCF process has several thread pools: PySCF's OpenMP pool, and the pthread OpenBLAS pools
that NumPy and SciPy bring. By default all of them use every hardware thread.

- **SCF.** The pools collide. One BLAS thread next to PySCF's OpenMP pool made DF-RHF up to
  nearly ten times faster for a 120-function system and about 1.5 times faster at 480
  functions. HyperQC's SCF wrapper applies this automatically
  (`tuning["scf_blas_threads"]` overrides). Outside HyperQC: `OPENBLAS_NUM_THREADS=1`.
- **DF-MP2.** A smaller effect in the same direction: with one BLAS thread PySCF's DF-MP2 step
  ran 1 % to 22 % faster (water10/cc-pVDZ 1.53 s to 1.19 s, anthracene/cc-pVTZ 8.32 s to
  7.55 s; the "tuned" rows of `reports/benchmarks/mp2.md`).
- **CCSD.** Not measured with this setting.
- **HyperQC's own linear algebra** limits BLAS pools to physical cores: with all 8 hardware
  threads a Cholesky factorisation took 0.14-0.87 s erratically, with 4 threads 0.03-0.05 s.
- `hyperqc.configure(cpu_threads=N)` caps everything HyperQC starts.

## 3. Memory budgets

```python
hyperqc.configure(vram_limit_gb=4.0, ram_limit_gb=6.0)
```

By default HyperQC plans against the free VRAM and RAM it finds, with a safety margin. Lower
the VRAM budget when other programs use the GPU. Under WSL2 and Windows an over-committed card
does not fail: it pages into shared system memory and becomes roughly ten times slower, which
looks like a mysteriously slow calculation rather than an error.

PySCF sizes its own work blocks from `max_memory` minus the resident memory of the process,
and the GPU runtime is resident memory: about 0.4 GB for CuPy, the CUDA context and cuBLAS,
0.1 GB more once cuSOLVER is used, and a further 0.7 GB the first time cuTENSOR is called
(only the tensor backend's `einsum` on the GPU does that; DF-MP2 and CCSD do not). A
`max_memory` that was just sufficient on the CPU can therefore leave PySCF's part of an
accelerated CCSD with very small blocks: before the cuTENSOR start-up was made lazy, a
conventional CCSD on naphthalene/cc-pVDZ at `max_memory` = 3000 MB took 311 s instead of
185 s (`DECISIONS.md`, D-069). HyperQC does not raise the limit for you. If memory allows, give an
accelerated CCSD about 0.5 GB more `max_memory` than you would give PySCF alone. When the
resident memory reaches `max_memory` during an accelerated CCSD, HyperQC emits a
`HyperQCPerformanceWarning` once per calculation, and `mycc.hyperqc_info["memory"]` records the
smallest headroom seen (`min_headroom_mb`).

## 4. Device and precision

- `device="auto"` is the right default: small problems stay on PySCF, float64 work is shared
  between CPU and GPU when that is predicted to help.
- On a GPU whose float64 rate is close to the CPU's (every consumer card), the large gains come
  from `precision="balanced"`. It is verified against float64 in every calculation; read
  `docs/precision.md` before relying on it.
- `device="cuda"` forces the GPU kernels and skips the small-problem routing; useful for
  testing, rarely faster.

## 5. Tuning keys

`hyperqc.configure(tuning={...})` replaces the whole dictionary; pass every key you need.

| Key | Default | Meaning |
|---|---|---|
| `mp2_upstream_below_s` | 0.02 | DF-MP2: ideal CPU seconds of pair GEMMs below which `auto` uses PySCF |
| `mp2_fp32_min_seconds` | 0.25 | DF-MP2: predicted float64 time below which reduced precision is skipped |
| `mp2_verify_pairs`, `mp2_verify_rows` | adaptive, 32 | size of the float64 verification sample |
| `energy_tol` | 1e-6 | tolerance of the reduced-precision policies (Eh) |
| `ovl_streamed_fit` | True | fold the metric fit into the integral loop when the tensor fits in VRAM |
| `ovl_stream_block_bytes` | 64 MiB | largest block of the integral stream; smaller blocks shorten the first call of a process (less page-locked memory), 0 removes the cap |
| `scf_delegate_min_nao` | 200 (HF), 60 (DFT) | basis functions from which SCF is delegated to GPU4PySCF |
| `scf_blas_threads` | 1 below 1000 functions | BLAS threads while PySCF's SCF runs |
| `ccsd_upstream_below_s` | 0.05 | CCSD: ideal CPU seconds per ladder below which `auto` uses PySCF |
| `ccsd_overlap` | True | evaluate the GPU ladder concurrently with the CPU terms |
| `ccsd_blas_threads` | unset | BLAS threads for the CPU terms of an offloaded CCSD iteration; no effect measured on the reference machine on mains power (`DECISIONS.md`, D-075) |
| `ccsd_plan` | "auto" | force the "symmetric" or "blocks" ladder plan |
| `ccsd_ladder_theta` | 1e-3 | `balanced`: float32 error allowed relative to the change per iteration |
| `ccsd_verify_pairs` | 48 | `balanced`: `(a, b)` index pairs verified in float64 per call |

## 6. Reading the performance report

```python
print(hyperqc.performance_report())            # also fmt="markdown" | "json" | "dict"
```

It lists time per region and device, how much of the GPU's busy time overlapped with CPU work,
transfer volumes and rates, every scheduling decision with the numbers it was based on, and
every fallback with its reason.
