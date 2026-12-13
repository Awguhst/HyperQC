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
- **CCSD.** The pools collide here too, in the integral transformation and the driver more
  than in the amplitude equations. With one BLAS thread PySCF's conventional CCSD ran 1.26
  to 2.56 times faster on six small molecules (water/cc-pVTZ 1.73 s to 0.68 s), its DF-CCSD
  up to 1.47 times faster on small molecules but slower at benzene size, where its ladder
  needs the threads. HyperQC limits the pools to one thread whenever it chooses the route of
  a CCSD step, that is with the ladder on the GPU or for a problem it hands to PySCF as
  small (`tuning["ccsd_blas_threads"]` overrides; `DECISIONS.md`, D-079). It gives the
  threads back for the rest of the calculation when `max_memory` squeezes PySCF's blocks
  (section 3). With `device="cpu"` PySCF keeps its own configuration.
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
(only the tensor backend's `einsum` on the GPU does that; DF-MP2 and CCSD do not). A process
that had completed one accelerated CCSD held 0.77 GB more than before it. A `max_memory` that
was just sufficient on the CPU can therefore leave PySCF's part of an accelerated CCSD with
very small blocks. Measured for conventional CCSD on naphthalene/cc-pVDZ (146 virtual
orbitals), single runs: at `max_memory` = 3000 MB the blocks of the CPU part fell to 9
virtual orbitals in the second calculation of a process (159 s; the first had blocks of 27
and took 108 s), where PySCF alone took 226 s; at 4000 MB they stayed above 130 and the
calculation took 111 and 119 s, against 240 s for PySCF (`BENCHMARK_RESULTS.md`;
`DECISIONS.md`, D-078 and D-080). With the `(ov|vv)` terms on the GPU only one loop of the
CPU part is sized from `max_memory`; when those terms do not fit on the card, PySCF's
`(ov|vv)` loop needs its share as well.

HyperQC does not raise the limit for you. If the machine has the memory, give an accelerated
CCSD more `max_memory` than you would give PySCF alone; 1000 MB more was enough in the case
above, and smaller increments were not measured. HyperQC repeats PySCF's block-size formula at
every iteration. When the block falls below an eighth of the virtual orbitals it emits a
`HyperQCPerformanceWarning`, once per calculation, and `mycc.hyperqc_info["memory"]` records
the smallest block and headroom seen (`min_block`, `min_headroom_mb`) and whether the warning
applied (`limited`).

## 4. Device and precision

- `device="auto"` is the right default: small problems stay on PySCF, float64 work is shared
  between CPU and GPU when that is predicted to help.
- On a GPU whose float64 rate is close to the CPU's (every consumer card), the large gains for
  DF-MP2 come from `precision="balanced"`. It is verified against float64 in every
  calculation; read `docs/precision.md` before relying on it. For CCSD it brought no gain in
  the benchmarks and holds more VRAM where both precisions fit: leave CCSD at `"strict"`.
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
| `ccsd_upstream_below_s` | 0.17 | CCSD with conventional integrals: estimated CPU seconds per ladder evaluation below which `auto` uses PySCF; chosen so that the GPU ladder saves at least the 2 s that starting CUDA costs (`DECISIONS.md`, D-079). 0 switches the rule off for both kinds of integrals |
| `ccsd_df_upstream_below_s` | 0.01 | the same for DF-CCSD, where PySCF's ladder is much slower than its operation count suggests |
| `ccsd_overlap` | True | evaluate the GPU parts of an iteration concurrently with the CPU terms |
| `ccsd_terms_gpu` | True | put the `(ov|vv)` terms and one of the two chains of the `(vo|ov)` loop on the GPU (`DECISIONS.md`, D-080); off: PySCF's `update_amps` runs next to the GPU ladder |
| `ccsd_terms_batch_bytes` | 512 MiB | device memory for the unpacked `(ov|vv)` blocks of one batch of occupied orbitals; smaller values save VRAM and cost a little speed |
| `ccsd_terms_unverified_pyscf` | False | allow the divided amplitude update with a PySCF release whose `update_amps` differs from the verified one (PySCF 2.8.0 to 2.15.1); only after `tests/test_ccsd_terms.py` passed with that release (`DECISIONS.md`, D-082) |
| `ccsd_blas_threads` | 1 | NumPy/SciPy BLAS threads during a CCSD step whose route HyperQC chose (ladder on the GPU, or handed to PySCF as small); measured 1.07 to 3 times faster than with the pools untouched (`DECISIONS.md`, D-079). 0 leaves the pools alone |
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
