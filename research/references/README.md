# Reading guide

What to read first for each topic, and why. Ids refer to `research/SOURCES.json`
(`doc:` = an entry in its `documentation` list). PDFs live in `research/papers/` and are
git-ignored; entries whose `pdf` is `null` carry a `note` saying where the open or
paywalled copy is. The synthesis is in `research/LITERATURE_REVIEW.md`.

Topic strings below are the ones used in the `topics` field of the catalogue.

## GPU-accelerated quantum chemistry
1. `wu2024_gpu4pyscf` - the GPU4PySCF v1.0 paper; read the benchmark sections for the
   hardware behind every headline speedup (A100-80G) and the outlook for what is missing.
2. `li2024_gpu4pyscf-intro` - the ERI and J/K kernels, with a Roofline analysis.
3. `doc:gpu4pyscf_readme` - current features and stated limitations.

## PySCF and libcint
1. `sun2020_pyscf-recent` - architecture and extension points.
2. `sun2014_libcint` - the CPU integral engine every hybrid scheme schedules against.
3. `pu2025_pyscf-modern-hardware` - the developers' own advice on algorithm choice.

## HF/DFT on GPUs
1. `li2024_gpu4pyscf-intro` - direct J/K on GPU in the code we build on.
2. `palethorpe2024_fock-gpu-clusters` - the current performance ceiling and why.
3. `qi2023_hybrid-cpu-gpu-hf` (paywalled) and `asadchev2012_hybrid-cpu-gpu-hf` - the two
   hybrid CPU+GPU Fock-build designs.

## Density fitting / Cholesky
1. `doc:pyscf_user-guide-df` - what PySCF actually builds and stores.
2. `huang2026_df-adaptive-precision-int8` - DF-K on consumer GPUs with adaptive precision;
   the single most transferable paper in the catalogue.
3. `folkestad2018_cholesky-eri` - memory-bounded Cholesky when no auxiliary basis fits.

## GPU MP2 / RI-MP2
1. `eriksen2016_mixed-precision-openacc` - hybrid CPU+GPU RI-MP2 in mixed precision with
   host RAM as the size limit; closest to our constraints.
2. `stocks2024_mp2-aimd-exascale` - what RI-MP2 looks like when FP64 GEMM is fast.
3. `olivaresamaya2010_mixed-precision-rimp2` (paywalled) - the original mixed-precision
   GEMM idea; not yet read.

## GPU coupled cluster
1. `deprince2011_ccd-gpu` - CC on 2.6-4 GB cards, the memory wall in numbers, and the
   converge-in-FP32-then-one-FP64-iteration recipe.
2. `kriebel2023_pythonic-cc-gpu` - CuPy-based CC with batching; our software stack.
3. `kaliman2017_libxm-tensor-contractions` and `deprince2014_df-ccsd-gpu` (both
   paywalled, not yet read) - read before designing out-of-core CC and DF-CCSD offload.

## Mixed/single-precision quantum chemistry
1. `huang2026_df-adaptive-precision-int8` - precision tied to SCF convergence.
2. `pokhilko2018_single-precision-cc` (preprint is CC BY; fetch manually) - the case for
   FP32 correlated methods with FP64 clean-up.
3. `laqua2021_mixed-precision-snk` (CC BY; read in the publisher's HTML version) -
   FP32-dominant SCF on a gaming GPU.

## Mixed-precision linear algebra
1. `higham2022_mixed-precision-nla` - the survey; use it as the reference for error bounds.
2. `doc:nvidia_cublas` section 1.5 - FP64 emulation that ships in cuBLAS.
3. `kawai2026_openmx-gemmul8` and `ootomo2023_dgemm-int8` - measured emulated-DGEMM
   behaviour on consumer versus data-centre GPUs.

## Heterogeneous CPU-GPU runtimes
1. `anastasiadis2023_paralia` - model-based device selection and splitting for BLAS-3.
2. `augonnet2011_starpu` (HAL copy; fetch manually) - the reference task-runtime design.
3. `wang2015_blasx` - tiles, tile cache, overlapped transfers.

## Out-of-core and GPU memory management
1. `doc:nvidia_cuda-wsl-user-guide` section 4.1 - what does not work on WSL2 (unified
   memory, concurrent access, limited pinned memory). Read this before anything else.
2. `doc:nvidia_cuda-best-practices-guide` section 10.1 and `doc:cupy_memory-management` -
   pinned memory, overlapped transfers, CuPy's pools.
3. `chien2019_cuda-unified-memory` - why oversubscription is not predictable even where
   it is supported.

## Tensor contraction engines
1. `smith2018_opt-einsum` - contraction-order planning; short.
2. `doc:nvidia_cutensor` - the GPU contraction backend CuPy and GPU4PySCF use.
3. `matthews2016_tblis` - transpose-free contraction on the CPU side.

## Tensor decomposition / compression
1. `lee2019_thc-isdf` - systematically improvable THC for exchange and MP2/MP3.
2. `folkestad2018_cholesky-eri` - Cholesky as the simplest controllable compression.

## Integral screening and sparsity
1. `sun2023_integral-screening` - bounds and thresholds tied to a target accuracy, in
   PySCF's own terms.
2. `palethorpe2024_fock-gpu-clusters` - screening and sparsity in a modern GPU Fock build.

## Performance modelling and autotuning
1. `williams2009_roofline` - the model.
2. `li2024_gpu4pyscf-intro` - the model applied to GPU integral kernels.
3. `anastasiadis2023_paralia` and `doc:cupy_performance` - calibrating by micro-benchmark,
   and timing GPU code correctly.

## Numerical stability
1. `higham2022_mixed-precision-nla` - when low precision plus correction is provably safe.
2. `fasi2021_tensor-core-numerics` (CC BY; read in the PubMed Central HTML version) -
   what Tensor Cores actually compute.
3. `knizia2011_numerical-stability` (paywalled, not yet read) - a stability-testing method
   for quantum-chemistry codes.

## CUDA mechanics (docs)
1. `doc:nvidia_cuda-programming-guide` - asynchronous execution, unified and system
   memory, CUDA Graphs, stream-ordered allocation.
2. `doc:cupy_cuda-api-reference` and `doc:cupy_environment-variables` - the same
   mechanisms from Python, plus `CUPY_TF32`, `CUPY_ACCELERATORS`, `CUPY_GPU_MEMORY_LIMIT`.
3. `doc:pyscf_user-guide-gpu` - `to_gpu()` / `to_cpu()` and where GPU4PySCF hands back to
   the CPU.
