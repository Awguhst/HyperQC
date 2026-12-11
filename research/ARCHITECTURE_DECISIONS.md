# Architecture decisions: from the literature to the design

This document gives the research-level reasoning behind HyperQC's architecture: which findings
of `LITERATURE_REVIEW.md` and `EXISTING_IMPLEMENTATIONS.md` each structural choice rests on.
The engineering log with measurements is `DECISIONS.md` (referenced as D-xxx); open questions
are in `RESEARCH_GAPS.md`.

## The hardware premise

The reference GPU (RTX 3050 Laptop, 6 GB) runs FP32 GEMM about 29 times faster than FP64
(3752 against 130 GFLOP/s, sustained), and its FP64 rate is only 1.45 times that of the four
CPU cores (90 GFLOP/s). Published GPU quantum-chemistry speed-ups were obtained on cards whose
FP64 rate is an order of magnitude above their host CPUs. Three consequences shape everything
else:

1. In FP64 the GPU is one more worker, not an accelerator. A float64 kernel gains at most
   about 1.3x from adding the second device (hypothesis 1 of the review, confirmed).
2. Large gains must come from *precision* (FP32 where the numerics allow it) or from *doing
   less work* (better algorithms, less data movement), not from the device.
3. 6 GB of VRAM is the binding constraint long before compute is. Every device tensor needs
   an owner, a budget and a fallback.

## A1. HyperQC is a runtime under PySCF objects, not a new quantum-chemistry code

PySCF's and GPU4PySCF's kernels are mature (review §1; EXISTING_IMPLEMENTATIONS §1 "Do not
reinvent"). HyperQC subclasses PySCF's method classes and replaces only the steps where a
measured gain exists (D-001); everything it does not replace is PySCF's code on PySCF's data,
which is what makes validation against PySCF meaningful. Objects without an accelerated
implementation are returned unchanged with a warning (D-002). No global monkey-patching.

## A2. Measure, then decide

The review found no published benchmark on laptop-class hardware (§"Gaps"), and the
crossovers on such a machine are not where data-centre results suggest. HyperQC therefore
calibrates GEMM rates per device, precision and shape, transfer bandwidth and the gain of
running both devices (D-010), learns from its own timings within bounds (D-011), and takes
every placement decision from those numbers: small problems go to PySCF (D-004, D-063), SCF is
delegated only above a measured size (D-003), reduced precision is skipped when float64 is
already fast (D-031). A decision that is still a constant rather than a model output is
labelled as such in `DECISIONS.md`.

## A3. Two kinds of heterogeneity

*Sharing one kernel* between CPU and GPU (a double-ended work queue, D-012) helps when both
devices run the same precision at similar rates, i.e. float64 on this hardware; the gain is
bounded by 1.28x. *Splitting by suitability* (hypothesis 7) assigns each device what only it
does well: in DF-MP2 `balanced` the CPU generates integrals and verifies in float64 while the
GPU runs float32 GEMMs; in CCSD the GPU evaluates the ladder while the CPU evaluates every
other term of the same iteration (D-061). The second kind produced the larger gains and is the
direction the roadmap follows.

## A4. Precision is a policy with a measured error, never a silent substitution

The literature supports float32 for correlation contractions with float64 accumulation
([eriksen2016_mixed-precision-openacc], [deprince2011_ccd-gpu]; review §4), but reports errors
empirically, per system. HyperQC makes the check part of the calculation: `strict` (default)
is float64 end to end; `balanced` uses float32 only for bulk GEMMs, recomputes a sample in
float64, attaches the resulting bound to the result and reverts automatically when it exceeds
the tolerance (D-030). For iterative methods the linearity of the dominant term gives
something better than "converge in FP32, polish in FP64": float32 is applied to the
*increment* from a float64 reference, so the error shrinks with the step and the converged
result is the float64 one (D-062). TF32 is rejected on its measured error (D-032).

## A5. Memory: budgets, tiles and plans

Unified memory is not available on the platform and behaves badly where it is (review §7), so
tensors are addressed in explicit tiles that can live in VRAM, RAM or on disk, with a budget
per tier (D-020). Kernels choose between *plans* by what fits: the DF-MP2 fit is streamed into
a device-resident tensor when it fits and tiled otherwise (D-042); the CCSD ladder keeps
symmetric packed integrals on the device when they fit and assembles blocks on the fly
otherwise (D-065); if nothing fits, PySCF runs and the user is told. Under WSL2 an
over-committed card degrades silently instead of failing, so freed pool memory is returned to
the driver deliberately (D-067).

## A6. Asynchrony where it is measured to overlap

The integral pipeline computes on the CPU while the GPU transforms and fits the previous
block, and the CCSD ladder runs behind the CPU terms. The profiler records busy intervals per
device and reports the achieved overlap rather than assuming it (brief §10). The GPU driver
thread waits by polling: a spinning wait cost the concurrent CPU GEMM 40 % of its throughput
(D-013).

## A7. What was deliberately not built

- **New SCF integral kernels.** GPU4PySCF's are good; the remaining idea (adaptive precision,
  hypothesis 3) needs CUDA integral code.
- **A general task-graph executor.** Two concrete scheduling patterns (shared queue, term
  split) cover the kernels that exist; a graph executor without kernels to schedule would be
  an empty abstraction. Listed as not implemented in the compatibility matrix.
- **A GPU reimplementation of all CCSD terms.** Measured as the next step
  (`RESEARCH_GAPS.md`, open question 1), not started.
