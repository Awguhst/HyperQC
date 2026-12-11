"""Tensor contraction planning and execution (array-module agnostic).

Design
------
* A multi-operand einsum is reduced to a sequence of *pairwise* contractions
  by :func:`plan_path` (exhaustive search for up to 5 operands, greedy beyond),
  minimising estimated FLOPs with intermediate size as tie-breaker.
* Each pairwise contraction is executed as TTGT (transpose-transpose-GEMM-
  transpose): both operands are permuted so that the summed indices are
  adjacent, reshaped to matrices and multiplied with one GEMM -- the operation
  for which every platform has its fastest kernel.  On CUDA, cuTENSOR's native
  contraction is used instead when it is available.
* :class:`PairSpec` exposes the matrix view of a pairwise contraction
  (rows = free indices of A, cols = free indices of B) together with a
  *sliceable* output index.  Hybrid CPU+GPU execution and out-of-core tiling
  both work by slicing that index into independent GEMM jobs.

Pairs that are not plain tensor products/contractions (repeated index inside
one operand, an index shared by both inputs *and* the output, i.e. batch /
Hadamard indices) are delegated to the array module's own ``einsum``.
"""
from __future__ import annotations

import itertools
import math
import string
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np

__all__ = [
    "parse_subscripts", "plan_path", "PairSpec", "pair_spec", "contract_pair",
    "contract", "ContractionPlan", "flop_count",
]

_SYMBOLS = string.ascii_letters


# --------------------------------------------------------------------------
# parsing
# --------------------------------------------------------------------------
def parse_subscripts(subscripts: str, shapes: Sequence[Sequence[int]]) -> tuple[
        list[str], str, dict[str, int]]:
    """Parse an einsum expression (explicit or implicit output, with ``...``
    expanded) and return ``(input_index_strings, output_string, size_dict)``."""
    subscripts = subscripts.replace(" ", "")
    if "->" in subscripts:
        lhs, out = subscripts.split("->")
        explicit = True
    else:
        lhs, out, explicit = subscripts, "", False
    inputs = lhs.split(",")
    if len(inputs) != len(shapes):
        raise ValueError(f"einsum '{subscripts}': {len(inputs)} index groups for "
                         f"{len(shapes)} operands")
    if "..." in subscripts:
        used = set(subscripts) - set(".,->")
        free_syms = [s for s in _SYMBOLS if s not in used]
        max_ell = 0
        for term, shape in zip(inputs, shapes):
            if "..." in term:
                max_ell = max(max_ell, len(shape) - (len(term) - 3))
        ell = "".join(free_syms[:max_ell])
        new_inputs = []
        for term, shape in zip(inputs, shapes):
            if "..." in term:
                n = len(shape) - (len(term) - 3)
                term = term.replace("...", ell[max_ell - n:] if n else "")
            new_inputs.append(term)
        inputs = new_inputs
        if explicit:
            out = out.replace("...", ell)
        else:
            out = ell
    if not explicit:
        counts: dict[str, int] = {}
        for term in inputs:
            for ch in term:
                counts[ch] = counts.get(ch, 0) + 1
        out = out + "".join(sorted(ch for ch, c in counts.items()
                                   if c == 1 and ch not in out))
    sizes: dict[str, int] = {}
    for term, shape in zip(inputs, shapes):
        if len(term) != len(shape):
            raise ValueError(f"einsum '{subscripts}': term '{term}' does not match an "
                             f"operand of rank {len(shape)}")
        for ch, n in zip(term, shape):
            n = int(n)
            if sizes.setdefault(ch, n) != n:
                if sizes[ch] == 1:
                    sizes[ch] = n
                elif n != 1:
                    raise ValueError(f"einsum '{subscripts}': inconsistent size for index "
                                     f"'{ch}' ({sizes[ch]} vs {n})")
    for ch in out:
        if ch not in sizes:
            raise ValueError(f"einsum '{subscripts}': output index '{ch}' not in inputs")
    if len(set(out)) != len(out):
        raise ValueError(f"einsum '{subscripts}': repeated output index")
    return inputs, out, sizes


def _prod(indices: Any, sizes: dict[str, int]) -> int:
    p = 1
    for ch in indices:
        p *= sizes[ch]
    return p


def flop_count(a_idx: str, b_idx: str, sizes: dict[str, int]) -> float:
    """FLOPs of one pairwise contraction (multiply + add per scalar product)."""
    return 2.0 * _prod(set(a_idx) | set(b_idx), sizes)


# --------------------------------------------------------------------------
# path planning
# --------------------------------------------------------------------------
@dataclass
class ContractionPlan:
    """Sequence of pairwise steps: ``(i, j, idx_i, idx_j, idx_result)`` where
    ``i < j`` index the *current* operand list (results are appended)."""
    steps: list[tuple[int, int, str, str, str]] = field(default_factory=list)
    flops: float = 0.0
    largest_intermediate: int = 0
    output: str = ""

    def describe(self) -> str:
        return " ; ".join(f"{a},{b}->{r}" for _, _, a, b, r in self.steps) + \
            f"  [{self.flops:.3g} flops, peak intermediate {self.largest_intermediate:.3g} elements]"


def _pair_result(a: str, b: str, others: Sequence[str], out: str) -> str:
    """Indices that must survive contracting ``a`` with ``b``."""
    keep = set(out)
    for t in others:
        keep |= set(t)
    seen: list[str] = []
    for ch in a + b:
        if ch in keep and ch not in seen:
            seen.append(ch)
    return "".join(seen)


def plan_path(inputs: Sequence[str], out: str, sizes: dict[str, int],
              max_exhaustive: int = 5, memory_weight: float = 0.0) -> ContractionPlan:
    """Choose a pairwise contraction order.

    ``memory_weight`` (FLOP-equivalents per intermediate element) lets callers
    with tight memory budgets trade arithmetic for smaller intermediates.
    """
    n = len(inputs)
    if n == 1:
        return ContractionPlan(steps=[], flops=float(_prod(set(inputs[0]), sizes)), output=out)

    def cost_of(a: str, b: str, r: str) -> tuple[float, int]:
        return flop_count(a, b, sizes), _prod(r, sizes)

    best: dict[str, Any] = {"score": math.inf, "steps": None, "peak": 0, "flops": 0.0}

    def recurse(terms: list[str], steps: list[tuple[int, int, str, str, str]],
                flops: float, peak: int) -> None:
        if flops + memory_weight * peak >= best["score"]:
            return  # branch and bound
        if len(terms) == 1:
            best.update(score=flops + memory_weight * peak, steps=list(steps),
                        peak=peak, flops=flops)
            return
        pairs = list(itertools.combinations(range(len(terms)), 2))
        any_connected = any(set(terms[p]) & set(terms[q]) for p, q in pairs)
        for i, j in pairs:
            a, b = terms[i], terms[j]
            # skip outer products while a connected pair exists
            if any_connected and not (set(a) & set(b)):
                continue
            others = [t for k, t in enumerate(terms) if k not in (i, j)]
            r = _pair_result(a, b, others, out)
            f, size = cost_of(a, b, r)
            steps.append((i, j, a, b, r))
            # the final result is not an *intermediate*
            recurse(others + [r], steps, flops + f, max(peak, size if others else 0))
            steps.pop()

    if n <= max_exhaustive:
        recurse(list(inputs), [], 0.0, 0)
        return ContractionPlan(steps=best["steps"], flops=best["flops"],
                               largest_intermediate=best["peak"], output=out)

    # greedy: repeatedly contract the cheapest connected pair
    terms = list(inputs)
    steps = []
    flops = 0.0
    peak = 0
    while len(terms) > 1:
        cand = None
        for i, j in itertools.combinations(range(len(terms)), 2):
            a, b = terms[i], terms[j]
            others = [t for k, t in enumerate(terms) if k not in (i, j)]
            r = _pair_result(a, b, others, out)
            f, size = cost_of(a, b, r)
            connected = bool(set(a) & set(b))
            key = (not connected, f + memory_weight * size)
            if cand is None or key < cand[0]:
                cand = (key, i, j, a, b, r, f, size, others)
        assert cand is not None
        _, i, j, a, b, r, f, size, others = cand
        steps.append((i, j, a, b, r))
        flops += f
        if len(terms) > 2:
            peak = max(peak, size)
        terms = others + [r]
    return ContractionPlan(steps=steps, flops=flops, largest_intermediate=peak, output=out)


# --------------------------------------------------------------------------
# pairwise contraction (TTGT)
# --------------------------------------------------------------------------
@dataclass
class PairSpec:
    """Matrix view of ``A[a_idx] * B[b_idx] -> C[out_idx]``."""
    a_idx: str
    b_idx: str
    out_idx: str
    sizes: dict[str, int]
    summed: str          # contracted indices, in the order used for both operands
    free_a: str          # indices of A that survive (row multi-index)
    free_b: str          # indices of B that survive (column multi-index)
    simple: bool         # True if TTGT applies; otherwise use xp.einsum
    perm_a: tuple[int, ...] = ()
    perm_b: tuple[int, ...] = ()
    perm_out: tuple[int, ...] = ()

    @property
    def rows(self) -> int:
        return _prod(self.free_a, self.sizes)

    @property
    def cols(self) -> int:
        return _prod(self.free_b, self.sizes)

    @property
    def inner(self) -> int:
        return _prod(self.summed, self.sizes)

    @property
    def flops(self) -> float:
        return 2.0 * self.rows * self.cols * self.inner

    @property
    def out_shape(self) -> tuple[int, ...]:
        return tuple(self.sizes[c] for c in self.out_idx)

    def gemm_dims(self) -> tuple[int, int, int]:
        return self.rows, self.inner, self.cols


def pair_spec(a_idx: str, b_idx: str, out_idx: str, sizes: dict[str, int]) -> PairSpec:
    sa, sb, so = set(a_idx), set(b_idx), set(out_idx)
    simple = (len(sa) == len(a_idx) and len(sb) == len(b_idx)  # no traces
              and not (sa & sb & so)                           # no batch indices
              and (sa ^ sb) == so                              # nothing summed inside one operand
              and all(sizes[c] > 0 for c in sa | sb))
    summed_set = sa & sb
    # Keep the summed indices in whichever order avoids a transpose of the
    # operand that is more expensive to permute (the larger one).
    size_a, size_b = _prod(a_idx, sizes), _prod(b_idx, sizes)
    order_src = a_idx if size_a >= size_b else b_idx
    summed = "".join(c for c in order_src if c in summed_set)
    free_a = "".join(c for c in a_idx if c not in summed_set)
    free_b = "".join(c for c in b_idx if c not in summed_set)
    spec = PairSpec(a_idx, b_idx, out_idx, sizes, summed, free_a, free_b, simple)
    if simple:
        spec.perm_a = tuple(a_idx.index(c) for c in free_a + summed)
        spec.perm_b = tuple(b_idx.index(c) for c in summed + free_b)
        natural = free_a + free_b
        spec.perm_out = tuple(natural.index(c) for c in out_idx)
    return spec


def _is_identity(perm: tuple[int, ...]) -> bool:
    return all(i == p for i, p in enumerate(perm))


def as_matrix_a(xp: Any, a: Any, spec: PairSpec) -> Any:
    """A permuted and reshaped to ``(rows, inner)`` (contiguous)."""
    if not _is_identity(spec.perm_a):
        a = a.transpose(spec.perm_a)
    return xp.ascontiguousarray(a).reshape(spec.rows, spec.inner)


def as_matrix_b(xp: Any, b: Any, spec: PairSpec) -> Any:
    """B permuted and reshaped to ``(inner, cols)`` (contiguous)."""
    if not _is_identity(spec.perm_b):
        b = b.transpose(spec.perm_b)
    return xp.ascontiguousarray(b).reshape(spec.inner, spec.cols)


def matrix_to_output(xp: Any, c: Any, spec: PairSpec) -> Any:
    """Reshape the GEMM result back to the tensor layout of ``out_idx``."""
    natural_shape = tuple(spec.sizes[ch] for ch in spec.free_a + spec.free_b)
    c = c.reshape(natural_shape)
    if not _is_identity(spec.perm_out):
        c = xp.ascontiguousarray(c.transpose(spec.perm_out))
    return c


def _einsum_fallback(xp: Any, a: Any, b: Any, spec: PairSpec) -> Any:
    expr = f"{spec.a_idx},{spec.b_idx}->{spec.out_idx}"
    try:
        return xp.einsum(expr, a, b, optimize=True)
    except TypeError:
        return xp.einsum(expr, a, b)


def contract_pair(xp: Any, a: Any, a_idx: str, b: Any, b_idx: str, out_idx: str,
                  sizes: Optional[dict[str, int]] = None, cutensor: Any = None) -> Any:
    """Contract two tensors on array module ``xp`` (NumPy or CuPy).

    ``cutensor`` is the ``cupyx.cutensor`` module when native GPU contraction
    should be used.
    """
    if sizes is None:
        sizes = {}
        for term, arr in ((a_idx, a), (b_idx, b)):
            for ch, n in zip(term, arr.shape):
                sizes[ch] = int(n)
    spec = pair_spec(a_idx, b_idx, out_idx, sizes)
    if not spec.simple:
        return _einsum_fallback(xp, a, b, spec)
    if a.dtype != b.dtype:
        dt = xp.result_type(a.dtype, b.dtype)
        a = a.astype(dt, copy=False)
        b = b.astype(dt, copy=False)
    if cutensor is not None and a.ndim > 0 and b.ndim > 0 and spec.summed \
            and a.dtype.kind in "fc":
        out = xp.empty(spec.out_shape, dtype=a.dtype)
        a_c = xp.ascontiguousarray(a)
        b_c = xp.ascontiguousarray(b)
        return cutensor.contraction(1.0, a_c, a_idx, b_c, b_idx, 0.0, out, out_idx)
    am = as_matrix_a(xp, a, spec)
    bm = as_matrix_b(xp, b, spec)
    cm = am @ bm
    return matrix_to_output(xp, cm, spec)


def _reduce_single(xp: Any, a: Any, idx: str, out: str) -> Any:
    """Single-operand einsum (trace / sum / transpose)."""
    if idx == out:
        return a
    if len(set(idx)) == len(idx) and set(idx) == set(out):
        return a.transpose(tuple(idx.index(c) for c in out))
    return xp.einsum(f"{idx}->{out}", a)


def contract(xp: Any, subscripts: str, *operands: Any, cutensor: Any = None,
             plan: Optional[ContractionPlan] = None) -> Any:
    """General einsum on a single array module via pairwise TTGT steps."""
    shapes = [op.shape for op in operands]
    inputs, out, sizes = parse_subscripts(subscripts, shapes)
    ops = list(operands)
    terms = list(inputs)
    # pre-reduce indices that appear in one operand only and not in the output
    counts: dict[str, int] = {}
    for t in terms:
        for ch in set(t):
            counts[ch] = counts.get(ch, 0) + 1
    for k, t in enumerate(terms):
        lone = [ch for ch in set(t) if counts[ch] == 1 and ch not in out]
        if lone or len(set(t)) != len(t):
            keep = "".join(dict.fromkeys(ch for ch in t if ch not in lone))
            ops[k] = xp.einsum(f"{t}->{keep}", ops[k])
            terms[k] = keep
    if len(ops) == 1:
        return _reduce_single(xp, ops[0], terms[0], out)
    if plan is None:
        plan = plan_path(terms, out, sizes)
    for i, j, a_idx, b_idx, r_idx in plan.steps:
        a, b = ops[i], ops[j]
        res = contract_pair(xp, a, a_idx, b, b_idx, r_idx, sizes, cutensor=cutensor)
        ops = [op for k, op in enumerate(ops) if k not in (i, j)] + [res]
        terms = [t for k, t in enumerate(terms) if k not in (i, j)] + [r_idx]
    return _reduce_single(xp, ops[0], terms[0], out)
