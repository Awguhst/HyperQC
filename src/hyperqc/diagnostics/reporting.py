"""``hyperqc.performance_report()``: what the runtime actually did.

Everything in the report is measured: region wall times with device
attribution, CPU/GPU overlap computed from recorded intervals, transfer
volumes and bandwidths, placement decisions with the cost-model predictions
that led to them, fallbacks, and the state of the memory tiers.
"""
from __future__ import annotations

import json
from typing import Any

from ..core.profiler import get_profiler

__all__ = ["performance_report", "reset_profile"]


def reset_profile() -> None:
    """Clear all collected timings, decisions and counters."""
    get_profiler().reset()


def _collect() -> dict[str, Any]:
    prof = get_profiler()
    prof.sample_memory()
    snap = prof.snapshot()
    try:
        from ..memory.allocator import get_memory_manager
        from ..memory.pinned import get_pinned_pool
        from ..memory.pool import device_pool_stats

        snap["memory"] = {"tiers": get_memory_manager().stats(),
                          "pinned_pool": get_pinned_pool().stats(),
                          "device_pool": device_pool_stats()}
    except Exception as exc:  # noqa: BLE001 - reporting must never fail a calculation
        snap["memory"] = {"error": f"{type(exc).__name__}: {exc}"}
    try:
        from ..core import cost_model as _cm

        if _cm._model is not None:
            snap["cost_model_corrections"] = _cm._model.corrections()
    except Exception:  # noqa: BLE001
        pass
    return snap


def _gib(n: Any) -> str:
    return f"{(n or 0) / 2**30:.2f} GiB"


def _text(snap: dict[str, Any], md: bool) -> str:
    h = (lambda s: f"\n### {s}\n") if md else (lambda s: f"\n{s}\n{'-' * len(s)}")
    out = ["# HyperQC performance report" if md else "HyperQC performance report",
           f"wall time since last reset: {snap['wall_since_reset_s']:.3f} s"]
    out.append(h("Regions (wall time)"))
    if snap["regions"]:
        if md:
            out += ["| region | calls | total s | mean s | max s |", "|---|---:|---:|---:|---:|"]
        for name, st in snap["regions"].items():
            calls, total, mean, peak = int(st["count"]), st["total_s"], st["mean_s"], st["max_s"]
            if md:
                out.append(f"| {name} | {calls} | {total:.4f} | {mean:.4f} | {peak:.4f} |")
            else:
                out.append(f"  {name:28s} calls {calls:6d}  total {total:10.4f} s  "
                           f"mean {mean:9.4f} s  max {peak:9.4f} s")
    else:
        out.append("  (none recorded)")
    ov = snap["overlap"]
    out.append(h("CPU / GPU concurrency (from recorded intervals)"))
    out.append(f"  CPU busy {ov['cpu_busy_s']:.3f} s, GPU busy {ov['gpu_busy_s']:.3f} s, "
               f"both busy {ov['both_busy_s']:.3f} s "
               f"(overlap fraction {ov['overlap_fraction']:.2f})")
    out.append(h("Transfers"))
    if snap["transfers"]:
        for name, st in snap["transfers"].items():
            bw = f"{st['gib_per_s']:.2f} GiB/s" if st.get("gib_per_s") else "n/a"
            out.append(f"  {name:10s} {st['count']:6d} x  {_gib(st['bytes'])}  "
                       f"{st['seconds']:.4f} s  ({bw})")
    else:
        out.append("  (none)")
    out.append(h("Decisions"))
    counts = {k: v for k, v in snap["counters"].items() if k.startswith("decision:")}
    if counts:
        for k, v in sorted(counts.items()):
            out.append(f"  {k[len('decision:'):]:40s} {int(v)}")
    else:
        out.append("  (none)")
    out.append(h("Fallbacks"))
    if snap["fallbacks"]:
        for fb in snap["fallbacks"]:
            out.append(f"  {fb['what']} -> {fb['target']}: {fb['reason']}")
    else:
        out.append("  (none)")
    out.append(h("Memory"))
    out.append(f"  peak process RSS {_gib(snap['peak_ram_bytes'])}, "
               f"peak device memory in use {_gib(snap['peak_vram_bytes'])}")
    tiers = snap.get("memory", {}).get("tiers", {})
    for tier, st in tiers.items():
        out.append(f"  {tier:6s} budget {_gib(st['budget'])}  peak reserved {_gib(st['peak_reserved'])}"
                   f"  denied requests {st['denied_requests']}")
    return "\n".join(out) + "\n"


def performance_report(fmt: str = "text") -> Any:
    """Summarise the runtime's activity since the last :func:`reset_profile`.

    ``fmt``: ``"text"`` (default), ``"markdown"``, ``"json"`` (string) or
    ``"dict"`` (the raw data).
    """
    snap = _collect()
    if fmt == "dict":
        return snap
    if fmt == "json":
        return json.dumps(snap, indent=1, default=str)
    if fmt in ("text", "markdown"):
        return _text(snap, md=fmt == "markdown")
    raise ValueError("fmt must be 'text', 'markdown', 'json' or 'dict'")
