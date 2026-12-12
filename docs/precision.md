# Precision modes

Float64 is the default and nothing leaves it unless you ask. Reduced precision is restricted
to bulk tensor arithmetic (large GEMMs) on the GPU; integrals, metric decompositions, orbital
energies, denominators and every accumulation into an energy stay float64 in all modes.

| Mode | What changes | Error control |
|---|---|---|
| `strict` (default) | nothing: float64 end to end | - |
| `balanced` | GPU GEMMs of DF-MP2 pair blocks and of the CCSD ladder run in float32 | measured against float64 on a sample in every calculation; float64 is used automatically when the measured error is too large |
| `experimental_fast` | as `balanced` | the error is measured and reported, never corrected |

Why it matters on consumer GPUs: the reference card runs float32 GEMM about 29 times faster
than float64 (3752 against 130 GFLOP/s), and its float64 rate is close to that of the CPU.

## DF-MP2

The pair GEMMs `(ia|jb) = B_i B_j^T` run in float32; the division by the denominators and the
summation into pair energies are float64. Afterwards a sample of occupied pairs is recomputed
in float64. The worst relative deviation is converted
into a deliberately pessimistic bound on the total energy error, stored in
`pt.hyperqc_info["pairs"]["verification"]`. If the bound exceeds the tolerance (1e-6 Eh
relative to `max(1, |E_corr|)`; `tuning["energy_tol"]`), `balanced` warns
(`HyperQCPrecisionWarning`) and recomputes everything in float64.

Reduced precision is skipped when the float64 calculation is predicted to take less than
0.25 s: the verification would cost more than it saves. Requesting amplitudes (`with_t2=True`)
forces float64.

## CCSD

The ladder `H(tau) = sum_cd tau_cd (ac|bd)` is linear in `tau`. `balanced` keeps a float64
reference point and evaluates only the increment in float32:

    H(tau) = H(tau_ref) + H32(tau - tau_ref),        initially tau_ref = 0, H(tau_ref) = 0

The float32 rounding error is then proportional to the distance from the reference, not to
`tau`. After every call the float32 increment is compared with float64 on 48 fixed `(a, b)`
index pairs (computed on the host from float64 integrals; a few thousand numbers). When the
measured error exceeds `theta = 1e-3` times the change of `H` since the previous iteration,
that call is recomputed in float64 and becomes the new reference. As the iteration converges
the increments shrink, and so does their error: the converged amplitudes are those of the
float64 calculation to well below the convergence threshold.

Typical: one or two float64 evaluations, the rest float32. In the benchmark cases that ran
the scheme (10 iterations, water/cc-pVTZ and benzene/cc-pVDZ) the energies were within
3.1e-10 Eh of `strict`; naphthalene/cc-pVDZ, which ran it before D-081, was within 1.6e-10 Eh.
`mycc.hyperqc_info["ladder"]` reports the counts, the largest measured error and the last
error-to-change ratio.

The scheme keeps the ladder integrals on the device in both precisions. When the other GPU
terms of the iteration (`hyperqc_info["terms"]`) do not fit next to both copies and would fit
next to one, the float32 copy is freed and the ladder runs in float64: those terms are worth
more than the increments (`DECISIONS.md`, D-081). `hyperqc_info["ladder"]` then reports
`scheme: "fp64"` and a note; the result is the `strict` one.

On the reference machine this mode did not make CCSD faster: the ladder runs beside CPU terms
that take longer, so it does not limit the iteration. It also holds more memory. `strict` is
the better choice for CCSD there (`BENCHMARK_RESULTS.md`).

`experimental_fast` never takes a reference: every call is plain float32 from zero. The
deviation from float64 on the test molecules is about 1e-9 Eh, but nothing enforces that.

When the float64 integrals do not fit on the device next to the float32 ones, the references
are evaluated by PySCF on the CPU; the result is the same and the report says so.

## SCF

The precision argument has no effect on SCF: PySCF and GPU4PySCF run in float64.

## What is not used

- **TF32.** Its measured relative error (about 3e-4) is three to four orders of magnitude
  above float32 rounding.
- **Emulated float64 GEMM.** Untested here; its workspace does not fit the card for the
  relevant sizes.
