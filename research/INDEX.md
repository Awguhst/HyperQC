# Research index

Everything HyperQC's design rests on, and where to find it. Collected 2026-12-11.

| File | Contents |
|---|---|
| [LITERATURE_REVIEW.md](LITERATURE_REVIEW.md) | What the published work says about GPU quantum chemistry, reduced precision, hybrid CPU+GPU execution and out-of-core tensors, and which design hypotheses follow |
| [EXISTING_IMPLEMENTATIONS.md](EXISTING_IMPLEMENTATIONS.md) | What PySCF, GPU4PySCF and CuPy already do well, and where they leave performance unused on a small GPU |
| [RESEARCH_GAPS.md](RESEARCH_GAPS.md) | Open questions, with the ones HyperQC has since answered by measurement |
| [ARCHITECTURE_DECISIONS.md](ARCHITECTURE_DECISIONS.md) | The design decisions that follow from the two documents above |
| [SOURCES.json](SOURCES.json) | Machine-readable catalogue: 36 papers, 13 documentation pages, 10 repositories, each with URL, identifier, licence and download date |
| [source_analysis/pyscf.md](source_analysis/pyscf.md) | PySCF internals: class layout, hooks, hot loops, thread pools |
| [source_analysis/gpu4pyscf.md](source_analysis/gpu4pyscf.md) | GPU4PySCF internals: memory policy, DF, MP2, CC, conversion |
| [source_analysis/cupy_and_tensor_libs.md](source_analysis/cupy_and_tensor_libs.md) | CuPy memory pools, streams, cuTENSOR; TBLIS and opt_einsum |
| [references/README.md](references/README.md) | How the papers were found and verified, and which could not be downloaded |
| `licenses/` | Licence texts of the ten studied repositories (`<repository>--<file>`) |
| `papers/`, `documentation/` | Downloaded PDFs and HTML snapshots. Not in version control; `SOURCES.json` lists the URL and SHA-256 of each |

## Repositories studied

Cloned by `scripts/fetch_vendor.py` into `vendor/repositories/` (not in version control).
`scripts/collect_licenses.py` records the commits below in `SOURCES.json` and copies the licence files.

| Repository | Commit | Licence | Why |
|---|---|---|---|
| [pyscf/pyscf](https://github.com/pyscf/pyscf) | `fa7a19080e` | Apache-2.0 | Reference CPU implementation; the API the adapters preserve |
| [pyscf/gpu4pyscf](https://github.com/pyscf/gpu4pyscf) | `d8f6701925` | Apache-2.0 | Reference GPU implementation; delegation target and benchmark baseline |
| [pyscf/pyscf-forge](https://github.com/pyscf/pyscf-forge) | `808ec98dd5` | Apache-2.0 | Checked for existing accelerations of newer methods |
| [pyscf/mpi4pyscf](https://github.com/pyscf/mpi4pyscf) | `1dc52aac00` | GPL-3.0 | Task decomposition patterns. Read only: no code may be copied into an Apache-2.0 project |
| [sunqm/libcint](https://github.com/sunqm/libcint) | `ab88a545c5` | Apache-2.0 | Integral engine; input to the integral cost estimates |
| [cupy/cupy](https://github.com/cupy/cupy) | `92807125cf` | MIT | Memory pools, pinned memory, streams, cuBLAS and cuTENSOR bindings |
| [NVIDIA/cuda-samples](https://github.com/NVIDIA/cuda-samples) | `0ec046d5e9` | BSD-3-Clause | Reference use of streams, events and pinned memory |
| [NVIDIA/cutlass](https://github.com/NVIDIA/cutlass) | `53cf432ba9` | BSD-3-Clause; the DSL part is under an NVIDIA licence agreement | Tensor-Core GEMM templates, read for the mixed-precision design |
| [devinamatthews/tblis](https://github.com/devinamatthews/tblis) | `eb719e7189` | BSD-3-Clause | Tensor contraction without transposition on the CPU |
| [dgasmith/opt_einsum](https://github.com/dgasmith/opt_einsum) | `7d5959b27d` | MIT | Contraction-path optimisation |

The installed packages that the benchmarks actually run are the released wheels (PySCF 2.15.1,
GPU4PySCF 1.9.3, CuPy 14.2.0); the clones are newer development snapshots used for reading.

Not cloned: dlib (general-purpose machine-learning library, no component relevant to tensor
contraction or quantum chemistry) and separate quantum-chemistry benchmark repositories
(GPU4PySCF ships its benchmark geometries; the ones used are in `benchmarks/geometries/`
with their notice file).

## How the sources were checked

Every paper in `SOURCES.json` was resolved through the arXiv API, Crossref or the publisher's
landing page before it was cited (`verified_via`); 25 open-access PDFs were downloaded and
hashed. Six papers are cited from their bibliographic record and abstract only, and three
open-access papers could not be fetched by script; `references/README.md` names them. Nothing
behind a paywall was downloaded.
