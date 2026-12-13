# HyperQC literature review

Generated 2026-12-11. Catalogue: `research/SOURCES.json` (36 papers, 13 documentation pages).
Citations use catalogue ids, e.g. `[wu2024_gpu4pyscf]`; documentation ids are prefixed `doc:`.

## How to read this document

Every source was verified during this session against the arXiv API, Crossref, or the
publisher/official page. The depth of reading differs, and the claims below are only as
strong as that depth:

| Depth | Sources |
|---|---|
| Full text, targeted sections | `wu2024_gpu4pyscf`, `li2024_gpu4pyscf-intro`, `huang2026_df-adaptive-precision-int8`, `eriksen2016_mixed-precision-openacc`, `kawai2026_openmx-gemmul8`, `deprince2011_ccd-gpu`; in their HTML versions (2026-12-13) `laqua2021_mixed-precision-snk`, `fasi2021_tensor-core-numerics` |
| Abstract only | all other papers with an abstract (including `pokhilko2018_single-precision-cc`, `augonnet2011_starpu`, whose open copies refuse scripted requests, and `qi2023_hybrid-cpu-gpu-hf`, which has none) |
| Title and bibliographic record only | `deprince2014_df-ccsd-gpu`, `kaliman2017_libxm-tensor-contractions`, `knizia2011_numerical-stability`, `vysotskiy2011_single-precision-correlation`, `olivaresamaya2010_mixed-precision-rimp2`, `luehr2011_dynamic-precision-eri` |
| Official documentation, relevant sections | all `doc:` entries |

Statements marked **Inference** are mine, not the sources'. "Dev-machine calibration"
refers to the GEMM rates measured by the project lead on the target laptop (RTX 3050
6 GB, 4-core Ryzen 5 7235HS): GPU FP64 105-127 GFLOP/s, CPU FP64 85-124 GFLOP/s, GPU
FP32 2,700-4,400 GFLOP/s, TF32 about 7,900 GFLOP/s with 2.9e-4 relative error. Those
numbers are not from the literature.

## 1. GPU quantum chemistry and the PySCF baseline

PySCF is a Python platform whose heavy lifting is done by compiled kernels, chiefly the
libcint integral library [sun2020_pyscf-recent], [sun2014_libcint]. libcint is a CPU
library; its paper reports 7.9 GB/s of integral output on a 20-core node (abstract).
GPU4PySCF adds GPU kernels behind the same object model. Two papers define it:

- [li2024_gpu4pyscf-intro] implements Rys-quadrature ERIs up to g functions and
  integral-direct J/K builds. It reports a speedup of "two orders of magnitude" over
  PySCF's multithreaded CPU Hartree-Fock (abstract), measured on a single A100 with
  40 GB against 32 threads of an EPYC 7763 (benchmark section).
- [wu2024_gpu4pyscf] adds density-fitted DFT, gradients, Hessians and solvent models on
  CuPy. It reports a 30x speedup over a 32-core CPU node (abstract) and, on A100-80G
  cards, on average 20x for SCF and 50x for Hessians against Q-Chem 6.1 on 32 cores
  (Sec. 2.2).

Three details in [wu2024_gpu4pyscf] matter more for HyperQC than the headline numbers.
First, the introduction names limited GPU memory and restricted CPU-GPU bandwidth among
the main obstacles. Second, the benchmark text before Sec. 2.2 says that for large molecules
"the bottleneck ... is the CPU memory storage", and that intermediates are then kept in
host memory and transferred to the GPU asynchronously; the README repeats this as a hard
limit: density fitting "up to ~168 atoms with def2-tzvpd basis, bounded by CPU memory"
[doc:gpu4pyscf_readme]. Third, mixed precision appears only in the outlook, as future
work. The baseline is therefore an FP64 code whose published performance assumes a
data-centre GPU and a large-memory host.

The state of the art for integral-direct Fock builds is faster still:
[palethorpe2024_fock-gpu-clusters] reports average speedups of 1.5x, 5.2x and 8.5x over
TeraChem, GPU4PySCF and QUICK for double-zeta bases on A100 GPUs (abstract).
[pu2025_pyscf-modern-hardware] is the developers' own guide to when GPU modules, SOSCF,
multigrid and density fitting pay off.

**Inference.** None of these speedups transfers to the dev machine in FP64.
[li2024_gpu4pyscf-intro] quotes the A100's peak FP64 rate as 9.7 TFLOP/s (Roofline
section); the calibrated FP64 GEMM rate of the RTX 3050 is roughly 80 times lower and
about equal to the laptop's own CPU. I found no published GPU4PySCF benchmark on a
consumer or laptop GPU.

## 2. Density fitting, Cholesky and tensor compression

Density fitting replaces four-index ERIs by two- and three-index tensors; PySCF uses a
pre-optimised auxiliary basis when one exists and an even-tempered one otherwise
[doc:pyscf_user-guide-df]. Its role in GPU codes is structural: [stocks2024_mp2-aimd-exascale]
uses RI for both HF and MP2 specifically to eliminate four-centre integrals and reach
"near-peak performance" on GPUs (abstract), i.e. to turn the problem into dense linear
algebra. Cholesky decomposition is the basis-set-independent alternative;
[folkestad2018_cholesky-eri] determines the Cholesky basis first and builds the vectors
afterwards, which improves screening and reduces memory (abstract, systems up to 80,000
AOs). Tensor hypercontraction goes further: [lee2019_thc-isdf] obtains cubic-scaling
exact exchange and quartic MP2/MP3 with a single parameter controlling accuracy, and
states that stable THC of wavefunction amplitudes remains an open problem (abstract).

**Inference.** On 6 GB of VRAM and 16 GB of RAM the three-index tensor is the object that
has to be tiled; DF is not optional for any correlated method here.

## 3. MP2 and coupled cluster on GPUs

RI-MP2 reduces to matrix multiplications and was an early GPU target
([olivaresamaya2010_mixed-precision-rimp2], bibliographic record only). [eriksen2016_mixed-precision-openacc]
is the most instructive paper for our purposes. It offloads RI-MP2 and the (T) correction
with OpenACC to up to six K40 GPUs (12 GB each) attached to a 20-core, 128 GB host
(Sec. 4). The implementations "scale to as large systems as allowed for by the capacity
of the host CPU main memory" (abstract), tasks are shared between CPU cores and GPUs
through a dynamic schedule, and "the hybrid schemes are always faster than non-hybrid
analogues" although the host's share of the work is below 10% once three or more GPUs
are attached (Sec. 5, discussion of Fig. 5).

For coupled cluster, [deprince2011_ccd-gpu] reports a 4-5x speedup of GPU CCD over a
multithreaded CPU code on same-generation hardware (abstract), using cards smaller than
ours: a C1060 with 4 GB and a C2050 with 2.6 GB, on a 36 GB host (Sec. III). It also gives
the memory wall explicitly: in single precision the 4 GB card holds the four-virtual
integral block "for no more than 181 virtual orbitals", beyond which the multiplication
must be blocked and integrals copied to the device as needed (Secs. II-III).
[kriebel2023_pythonic-cc-gpu] is the closest match to our software stack: Cholesky-based
CC contractions in Python offloaded with CuPy, on a V100S with 32 GB. Even there "due to
the limitations of VRAM, the GPU calculations must be performed batch-wise"; the gain is
about 10x against 36 CPUs and up to 16x on the bottleneck contractions (abstract).
[deprince2014_df-ccsd-gpu] (DF-CCSD on GPUs) and [kaliman2017_libxm-tensor-contractions]
(CCSD/EOM-CCSD beyond 1000 basis functions on one node) are catalogued from their
bibliographic records only; I make no claims about their contents.

**Inference.** By the same arithmetic as [deprince2011_ccd-gpu] (v^4 words), 6 GB holds
the four-virtual block for about 200 virtual orbitals in FP32 and about 170 in FP64, with
nothing else on the card. Beyond that, the published codes relied on blocking from a host
with 36-128 GB of RAM, and the one Python/CuPy implementation needed batching even at
32 GB of VRAM. With 16 GB of host RAM, canonical CCSD here is an out-of-core problem from
small sizes onwards, and DF/CD forms are the only realistic route.

## 4. Reduced and mixed precision in quantum chemistry

This is the topic where the literature and the dev-machine calibration interact most
strongly, so the numbers are given with their locations.

- CCD in single precision on a GPU: errors "typically on the order of 1e-6 Hartrees"
  (abstract) and "at worst on the order of 1e-5 Eh" (discussion of Table VI). Converging
  in FP32 and then doing one FP64 iteration reduced the largest error from -15.03 to
  -1.30 micro-Eh (same place). On the C2050, DGEMM ran at about half the SGEMM rate
  (Sec. C) [deprince2011_ccd-gpu].
- RI-MP2 with everything except the final energy summation in single precision, and (T)
  with single-precision triples construction: errors "on the order of 1e-6 a.u."
  (Sec. 4, discussion of Table 1). Single precision also reduces CPU and GPU memory
  requirements and so raises the reachable problem size (Sec. 5)
  [eriksen2016_mixed-precision-openacc].
- CCSD and EOM-CCSD in single precision, canonical and CD/RI: "the loss of accuracy is
  insignificant", and clean-up iterations in double precision recover the FP64 result
  (preprint abstract; full text not obtained) [pokhilko2018_single-precision-cc].
- Seminumerical exchange with pure-FP32 builds during the SCF and one mixed-precision
  build: "significantly smaller errors (1.8 µEh at most)" than pure FP32 and "up to 7×
  speedups" within the SCF on a GTX 1080 Ti (Sec. IV.B; Table IV: 1.82 µEh and 7.42x for
  (DNA)4/TZVP); up to 7x for the whole SCF (Sec. VI; the abstract says 4-7x)
  [laqua2021_mixed-precision-snk].
- Adaptive precision for DF exchange in GPU4PySCF: J in FP64; K with INT8-emulated FP64
  GEMM whose accuracy level follows the relative SCF energy change; native FP64 once
  nearly converged (algorithm summary). Up to 204% faster on an RTX 4090 and 364% on an
  RTX 6000 Ada (abstract); converged energies within 1e-7 of the FP64 reference with the
  same iteration count or one more (discussion of Table 4); a fixed low-accuracy level
  stalls at about 1e-5 Ha (discussion of Fig. 2). The paper attributes the gain to these
  GPUs having "weak FP64 vector performance and no FP64 support on their Tensor Cores"
  [huang2026_df-adaptive-precision-int8].

Older dynamic-precision ERI work [luehr2011_dynamic-precision-eri] is known to me here
only through the summaries in [wu2024_gpu4pyscf] and [huang2026_df-adaptive-precision-int8];
[vysotskiy2011_single-precision-correlation] only by title.

**Inference.** The published single-precision work was done where FP32 was worth 2x.
On the dev GPU the calibrated FP32:FP64 GEMM ratio is 20-40x, so the same error budgets
(1e-6 to 1e-5 Eh raw, about 1e-6 Eh or better after an FP64 clean-up) buy an order of
magnitude more. Precision is the first-order lever on this hardware.

## 5. Mixed-precision linear algebra and emulated FP64

[higham2022_mixed-precision-nla] surveys the field: iterative refinement, adapting
precision to the data, and mixed-precision matrix multiplication are the recurring ideas,
with stability results for each (abstract). [haidar2020_tensor-core-iterative-refinement]
solves dense linear systems with FP16/FP32 Tensor Core LU plus GMRES-based refinement
4-5x faster than the FP64 solver on a Quadro GV100 "while maintaining an FP64 level of
numerical stability" (abstract).

A second line emulates FP64 matrix multiplication on integer Tensor Cores using the Ozaki
scheme. [ootomo2023_dgemm-int8] reports DGEMM faster than cuBLAS on NVIDIA consumer GPUs
(abstract). [kawai2026_openmx-gemmul8] measures it inside a DFT code: on an RTX 5080,
whose theoretical peaks are 0.88 TFLOPS FP64, 56.3 TFLOPS FP32 and 450 TOPS INT8
(introduction), emulated DGEMM is 6.62-18.57x faster than cuBLAS in a square size sweep,
whereas on an H100 the ratio is 0.21-1.09; the normalised difference from cuBLAS is at
most 1.4e-14 (stand-alone GEMM section). End to end, a 384-atom calculation gains 1.8x
in total run time, and in a separate 216-atom accuracy test total energies agree to
2e-12 Ha (abstract). The emulation needs GPU workspace, and
the integration falls back to cuBLAS when a request exceeds a set fraction of VRAM
(implementation section).

This is no longer research code. The cuBLAS documentation describes fixed-point FP64
emulation "based on the Ozaki-I and Ozaki-II schemes" for compute capability 8.x and
later from CUDA 13.0u2, enabled without code changes by `CUBLAS_EMULATE_DOUBLE_PRECISION`,
with automatic mantissa selection and dispatch to native FP64 when needed; the workspace
"never exceeds 8 GB", and if it cannot be allocated the call falls back to the
non-emulated routine [doc:nvidia_cublas, Sec. 1.5].

**Inference.** The RTX 3050 (compute capability 8.6) is covered by that feature, but no
source reports its speed on an Ampere laptop GPU, and a workspace bound of 8 GB is larger
than the whole card. Whether emulated DGEMM beats 105-127 GFLOP/s here is an open,
cheap-to-answer measurement.

## 6. Heterogeneous CPU-GPU execution

Runtimes. [augonnet2011_starpu] gives a unified task model over CPU cores and
accelerators with run-time-selectable scheduling policies and reports superlinear
parallelism from combining multicore and a GPU (abstract). [wang2015_blasx] applies
tiles, a tile cache and overlapped transfers to level-3 BLAS (abstract).
[anastasiadis2023_paralia] argues that scheduler-only approaches omit the key decision,
"which devices should be used for a certain routine invocation", and answers it with
run-time performance models; it reports a 1.7x average GEMM improvement on 8 V100s
(abstract).

Quantum chemistry. [asadchev2012_hybrid-cpu-gpu-hf] combines CPU threads and a GPU in
one Hartree-Fock code (GPU code 17.5x the CPU code, abstract). [qi2023_hybrid-cpu-gpu-hf]
orders ERI classes in a queue, lets GPUs take low angular momentum from the front and
CPUs high angular momentum from the back, and finds the hybrid "more efficient than
GPU-only when using a single GPU", with the advantage diminishing or disappearing as
GPUs are added (abstract). [eriksen2016_mixed-precision-openacc] finds the same pattern
for RI-MP2 and (T) (Section 3 above).

**Inference.** The published gain from adding CPUs is real but shrinks as the GPU gets
stronger relative to the host. The dev machine sits at an unusual point: in FP64 the two
devices are about equal, so co-execution could approach 2x; in FP32 the GPU runs at 20-50
times the CPU's FP64 rate (the CPU's FP32 rate was not part of the calibration I was
given; even at twice its FP64 rate the GPU would be ten times faster), so sharing the
same kernel would gain little. The successful published
design ([qi2023_hybrid-cpu-gpu-hf]) splits work by suitability, not evenly.

## 7. GPU memory, tiling and unified memory

[chien2019_cuda-unified-memory] evaluates unified memory with advises and prefetch on two
platforms. With GPU memory oversubscribed by about 50%, advises gave up to 25% on a PCIe
system but caused "considerable performance loss" on an NVLink system; prefetch gave up
to 50% on PCIe and little on NVLink (abstract). Behaviour is platform-specific.

For our platform the question is settled by documentation rather than benchmarks:
the CUDA on WSL guide lists as known limitations that full Unified Memory support "is
not available on native Windows and therefore WSL will not support it for the
foreseeable future", that concurrent CPU/GPU access is not supported, and that pinned
system memory availability is limited [doc:nvidia_cuda-wsl-user-guide, Sec. 4.1]. Explicit
transfers are the alternative: pinned memory reaches roughly 12 GB/s on PCIe x16 Gen3,
and pinned memory "should not be overused" [doc:nvidia_cuda-best-practices-guide,
Sec. 10.1.1]. CuPy allocates through a caching device pool and a pinned pool, and can cap
device memory with `CUPY_GPU_MEMORY_LIMIT` [doc:cupy_memory-management],
[doc:cupy_environment-variables].

**Inference.** For a square GEMM of dimension n with all three operands crossing the bus,
transfer time equals compute time at n = 6R/B (R in FLOP/s for FP32, B in bytes/s). With
the calibrated FP32 rate and 12 GB/s this is n of about 1,350-2,200: smaller FP32 tiles
are transfer-bound. Native FP64 GEMM on this GPU is so slow that it is never
transfer-bound.

## 8. Tensor contraction engines

[matthews2016_tblis] contracts tensors without the explicit transposition of the
transpose-transpose-GEMM-transpose approach, avoiding its workspace (abstract).
[smith2018_opt-einsum] factorises an einsum into an optimal sequence of pairwise
contractions (its example reduces N^8 to N^5). cuTENSOR offers transpose-free GPU
contractions, mixed-precision support and a plan cache [doc:nvidia_cutensor]; GPU4PySCF
"highly recommends" it and pins CuPy/cuTENSOR version pairs [doc:gpu4pyscf_readme].
[kriebel2023_pythonic-cc-gpu] compares einsum, opt_einsum and tensordot paths in exactly
this setting.

## 9. Screening and sparsity

[sun2023_integral-screening] derives integral upper bounds and the cut-offs needed to
reach a requested accuracy "while computational efforts are not wasted on unintended
accuracy" (abstract). [palethorpe2024_fock-gpu-clusters] attributes part of its lead to
improved screening and exploitation of sparsity and symmetry (abstract). Only these two
sources were reviewed for this topic; the classical Schwarz and incremental-Fock papers
were verified bibliographically but not catalogued (see the final report).

## 10. Performance modelling and algorithm selection

The Roofline model bounds performance by peak arithmetic rate and by memory bandwidth
times arithmetic intensity [williams2009_roofline]. [li2024_gpu4pyscf-intro] applies it to
GPU J/K kernels: with an A100 machine balance of 6.1 FLOP/byte, most low-angular-momentum
classes are compute-bound at 2-5 TFLOP/s, while (dp|pp) is memory-bound because of its
intermediates (Roofline section, Fig. 1). [anastasiadis2023_paralia] shows that a model
calibrated by micro-benchmarks can pick devices and splits per call. CuPy's guide warns
that naive timing is wrong because GPU execution is asynchronous [doc:cupy_performance].

## 11. Numerical stability

Reduced precision is safe only with a correction path. The evidence above agrees on the
pattern: low precision for the bulk, higher precision for accumulation or a final pass
([deprince2011_ccd-gpu], [eriksen2016_mixed-precision-openacc],
[pokhilko2018_single-precision-cc], [huang2026_df-adaptive-precision-int8],
[haidar2020_tensor-core-iterative-refinement], [higham2022_mixed-precision-nla]).
Tensor Core arithmetic is a separate concern: its intermediate precision, rounding and
accumulation order "are not documented by NVIDIA" and had to be determined by experiment
[fasi2021_tensor-core-numerics]. NVIDIA's documentation, as quoted there, calls "the
accumulation order, rounding and handling of subnormal inputs" unspecified; on the V100 the
additions round towards zero, the partial products are accumulated starting from the
largest in magnitude, and only the final result of a dot product is normalized (Results). cuBLAS documents only that TF32 input
conversions round to nearest even [doc:nvidia_cublas], and CuPy leaves TF32 off by
default [doc:cupy_environment-variables]. [knizia2011_numerical-stability] is catalogued
as the methodological reference but was not read.

## Implications for HyperQC

### Design hypotheses the literature supports (each is falsifiable on the dev machine)

1. **FP64 is device-neutral here.** For FP64 GEMM-bound kernels, GPU-only execution gives
   at most about 1.5x over the 4-core CPU, and CPU+GPU co-execution at most about 2x.
   Falsified if a forced-FP64 DF-K or RI-MP2 run exceeds 3x.
2. **FP32 correlation with FP64 clean-up.** RI-MP2 energies with FP32 contractions and
   FP64 accumulation, and CC iterations converged in FP32 followed by one FP64 iteration,
   reproduce FP64 correlation energies to within 1e-5 Eh (RI-MP2) and 2e-6 Eh (CC after
   the FP64 iteration)
   ([eriksen2016_mixed-precision-openacc], [deprince2011_ccd-gpu]), at ten or more times
   the FP64 GPU throughput. Falsified by larger errors, or by errors that grow with system
   size inside the reachable range.
3. **Adaptive-precision SCF.** Tying K-build precision to the SCF energy change reaches
   the FP64 energy within 1e-7 Eh in the same number of iterations plus at most one
   ([huang2026_df-adaptive-precision-int8]). Falsified by extra iterations or an error
   floor.
4. **Emulated FP64 may beat native FP64.** cuBLAS fixed-point emulation is at least 3x
   faster than native DGEMM on the RTX 3050 for n of 2,000 or more when its workspace
   fits. Published support exists only for RTX 4090/5080-class cards, so this may fail.
5. **TF32 is a preconditioner precision.** With a measured relative error of 2.9e-4, TF32
   K-builds stall SCF convergence above 1e-5 Eh (by analogy with the low-level plateau in
   [huang2026_df-adaptive-precision-int8]) but can be used in early iterations without
   increasing the iteration count. Falsified either way by one SCF experiment.
6. **Explicit tiling, not UVM.** Managed-memory oversubscription is unavailable on
   WSL2, so out-of-core GEMM must use explicit tiles with pinned staging buffers; FP32
   tiles below roughly n = 1,350-2,200 are transfer-bound. Falsified if measured
   host-to-device bandwidth or the crossover differs by more than 2x.
7. **Split by suitability.** Assigning the CPU integral generation, packing and the FP64
   correction stage while the GPU runs FP32 GEMM beats sharing the same FP32 kernel
   across devices, where by the calibration ratio the CPU would contribute on the order
   of 10% or less.
8. **Per-call selection wins.** A calibrated cost model choosing device, precision and
   tile size per call beats the best static policy by more than 5% over a real
   contraction trace ([anastasiadis2023_paralia]); otherwise the planner is not worth its
   complexity.

### Claims that the literature suggests are unrealistic on a 6 GB consumer GPU

I did not have the project brief's text (the repository README is four lines), so these
are the claims a brief of this kind typically makes; check them against the actual brief.

- **GPU4PySCF-class speedups (20-30x over a multicore CPU) in FP64.** Those were measured
  on A100-80G cards against 32 cores. Here the GPU's FP64 rate equals the CPU's.
- **Transparent oversubscription through unified memory.** Not supported on Windows/WSL,
  and platform-dependent where it is supported.
- **Large multiplicative gains from CPU+GPU heterogeneity as such.** Published hybrid
  gains are modest and shrink as the GPU dominates.
- **Canonical CCSD(T) at published GPU-paper sizes.** In-VRAM canonical CC stops near
  170-200 virtual orbitals on 6 GB; published runs beyond that were sized by host memory
  of 36-128 GB and still needed blocking or batching.
- **TF32 as a free doubling of FP32.** The arithmetic is undocumented, the measured error
  is three to four orders of magnitude above FP32 rounding, and it is opt-in in CuPy.
- **Emulated FP64 as a drop-in.** The documented workspace bound exceeds the card's VRAM,
  and the one study in GPU4PySCF concludes an adaptive scheme is necessary.

### Gaps in this review

No published benchmark of GPU4PySCF, or of any Gaussian-basis hybrid CPU+GPU method, on a
laptop-class GPU was found. No quantum-chemistry paper using TF32 was found. Six
catalogued papers were not read beyond their bibliographic records, and three key
open-access papers could not be downloaded by script; the catalogue notes say which.
