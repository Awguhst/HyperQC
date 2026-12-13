"""Turn the per-case records of a benchmark suite into JSON / CSV / Markdown / PNG.

    python benchmarks/report.py reports/raw/mp2 --name mp2
    python benchmarks/report.py reports/raw/scf --name scf --out reports/benchmarks

Nothing is measured here and nothing is filtered: every record found in the
input directory appears in the tables, failed cases included.  Speed-ups are
ratios of *warm medians*; the cold run (library loading, CUDA context, kernel
compilation) is listed in its own column.

Reference engines for the ratios (when present in the same suite):

* ``pyscf@stock``     PySCF exactly as installed
* ``pyscf``           PySCF with AVX2 BLAS kernels (``OPENBLAS_CORETYPE=Haswell``)
* ``pyscf@tuned``     AVX2 kernels and one NumPy/SciPy BLAS thread
* "best PySCF"        the fastest of the PySCF records present for the same case
* ``gpu4pyscf@stock`` GPU4PySCF exactly as installed (float64; contracts with ``cupy.einsum``
  where the pip wheels leave cuTENSOR unloadable)
* ``gpu4pyscf``       GPU4PySCF, float64, with cuTENSOR made loadable
* "best GPU4PySCF"    the faster of those two for the same case
* ``gpu4pyscf-fp32``  GPU4PySCF, float32 (compared against HyperQC's verified float32 mode only)

Energies are compared with the ``pyscf`` record of the same case (``pyscf@stock``
if that is the only CPU record).
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import statistics
import textwrap
import time
from typing import Any, Optional

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

ENGINE_ORDER = ["pyscf@stock", "pyscf", "pyscf@tuned", "gpu4pyscf@stock", "gpu4pyscf",
                "gpu4pyscf-fp32", "hyperqc-cpu", "hyperqc-cuda", "hyperqc-hybrid", "hyperqc-auto",
                "hyperqc-balanced", "hyperqc-fast"]
GPU4PYSCF_FP64 = ("gpu4pyscf", "gpu4pyscf@stock")
ENGINE_NAMES = {
    "pyscf@stock": "PySCF (as installed)", "pyscf": "PySCF (AVX2 BLAS kernels)",
    "pyscf@tuned": "PySCF (tuned: AVX2 kernels, 1 BLAS thread)",
    "gpu4pyscf@stock": "GPU4PySCF (as installed)", "gpu4pyscf": "GPU4PySCF (cuTENSOR loaded)",
    "gpu4pyscf-fp32": "GPU4PySCF FP32 (cuTENSOR loaded)",
    "hyperqc-cpu": "HyperQC cpu", "hyperqc-cuda": "HyperQC cuda",
    "hyperqc-hybrid": "HyperQC hybrid", "hyperqc-auto": "HyperQC auto",
    "hyperqc-balanced": "HyperQC balanced (FP32, verified)",
    "hyperqc-fast": "HyperQC experimental_fast",
}
# colours: the documented reference palette of the plotting guideline in use
ACCENT, MUTED = "#257de0", "#c2c2c2"
SERIES = ["#257de0", "#f47230", "#00b894"]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


# ------------------------------------------------------------------- loading
def _engine_key(case: dict[str, Any]) -> str:
    key = case["engine"]
    if case.get("variant"):
        key += "@" + case["variant"]
    return key


def _limits_tag(case: dict[str, Any]) -> str:
    parts = []
    if case.get("vram_limit_gb"):
        parts.append(f"VRAM {case['vram_limit_gb']:g} GiB")
    if case.get("ram_limit_gb"):
        parts.append(f"RAM {case['ram_limit_gb']:g} GiB")
    return ", ".join(parts)


def _hyperqc_summary(run: dict[str, Any]) -> str:
    info = run.get("hyperqc_info") or {}
    if not info:
        return ""
    if "ladder" in info:                       # CCSD adapter
        lad = info["ladder"]
        plans = ", ".join(f"{k}: {v['plan']}" for k, v in sorted(lad.get("plans", {}).items()))
        bits = [f"ladder on GPU ({plans})"]
        terms = info.get("terms") or {}
        beside = "concurrently on CPU" if info.get("overlap") else "in sequence"
        if terms.get("device") == "cuda":
            bits.append(f"(ov|vv) terms and one (vo|ov) chain on GPU "
                        f"({terms.get('seconds', 0.0):.1f} s)")
            bits.append(f"other terms {beside}")
        elif terms.get("reason"):
            bits.append(f"all other terms with PySCF's update_amps, {beside} "
                        f"({textwrap.shorten(str(terms['reason']), 170, placeholder=' ...')})")
        else:
            bits.append(f"other terms {beside}")
        if lad.get("scheme") == "fp64":
            bits.append(f"{lad.get('fp64_device', 0)} float64 evaluations, "
                        f"{lad.get('seconds', 0.0):.1f} s")
        else:
            bits.append(f"{lad.get('fp32', 0)} float32 increments, "
                        f"{lad.get('references', 0)} float64 references, "
                        f"{lad.get('seconds', 0.0):.1f} s")
            if lad.get("last_error_over_change") is not None:
                bits.append(f"last float32 error / change {lad['last_error_over_change']:.1e}")
        for note in lad.get("notes") or []:
            bits.append(textwrap.shorten(str(note), 170, placeholder=" ..."))
        mem = info.get("memory") or {}
        if mem.get("limited"):
            bits.append(f"**PySCF's blocks squeezed by max_memory** (down to {mem.get('min_block')} "
                        f"of {mem.get('nvir')} virtual orbitals, headroom "
                        f"{mem.get('min_headroom_mb', 0):.0f} MB)")
        return "; ".join(bits)
    if info.get("route") == "pyscf":
        return "handed to PySCF (" + ("small problem" if "threshold_seconds" in info
                                      else str(info.get("reason", ""))[:80]) + ")"
    if "pairs" in info:
        pr, ig = info["pairs"], info.get("integrals", {})
        bits = [f"pairs: {pr.get('device')}"]
        part = pr.get("partition") or {}
        if pr.get("device") == "hybrid" and part:
            bits[-1] += f" (CPU {100 * part.get('cpu_fraction', 0):.0f} % / GPU " \
                        f"{100 * part.get('gpu_fraction', 0):.0f} %)"
        if pr.get("gpu_gemm_dtype"):
            bits.append(str(pr["gpu_gemm_dtype"]))
        if pr.get("reverted"):
            bits.append("reverted to float64")
        ver = pr.get("verification")
        if ver:
            bits.append(f"verified bound {ver.get('error_bound_total', float('nan')):.1e} Eh")
        if ig:
            bits.append(f"B in {ig.get('home')}")
        cache = pr.get("tile_cache") or {}
        if cache.get("evictions"):
            bits.append(f"{cache['evictions']} tile evictions")
        return "; ".join(bits)
    if "engine" in info:                       # SCF adapter
        return f"ran on {info['engine']}: {info.get('reason', '')}"
    return ""


def load(directory: str) -> list[dict[str, Any]]:
    rows = []
    for path in sorted(glob.glob(os.path.join(directory, "*.json"))):
        if os.path.basename(path).startswith("_"):
            continue
        with open(path, encoding="utf-8") as fh:
            rec = json.load(fh)
        case = rec.get("case", {})
        mol = rec.get("mol", {})
        warm = rec.get("warm", {})
        res = rec.get("resources", {})
        runs = rec.get("runs") or [{}]
        row = {
            "file": os.path.basename(path),
            "system": case.get("system"), "basis": case.get("basis"),
            "method": case.get("method"), "xc": case.get("xc"),
            "engine": _engine_key(case), "limits": _limits_tag(case),
            "frozen_core": case.get("frozen_core"), "max_memory_mb": case.get("max_memory_mb"),
            "nao": mol.get("nao"), "nocc": mol.get("nocc_active", mol.get("nocc")),
            "nvir": mol.get("nvir"), "naux": mol.get("naux"),
            # cases run once only (long CCSD jobs) are compared on that run
            "cold_s": rec.get("cold_s"),
            "warm_median_s": warm.get("median_s", rec.get("cold_s")),
            "single_run": not warm and rec.get("cold_s") is not None,
            "warm_min_s": warm.get("min_s"), "warm_max_s": warm.get("max_s"),
            "warm_stdev_s": warm.get("stdev_s"), "warm_n": warm.get("n"),
            "energy": rec.get("energy"), "e_corr": runs[-1].get("e_corr"),
            "converged": runs[-1].get("converged"), "cycles": runs[-1].get("cycles"),
            "rss_peak_gib": (res.get("rss_peak_bytes") or 0) / 2**30 or None,
            "vram_peak_gib": (res.get("vram_peak_bytes") or 0) / 2**30 or None,
            "vram_baseline_gib": (res.get("vram_baseline_bytes") or 0) / 2**30 or None,
            "gpu_energy_j": res.get("gpu_energy_j"),
            "loadavg_start": (rec.get("loadavg_start") or [None])[0],
            "openblas_coretype": rec.get("env", {}).get("OPENBLAS_CORETYPE"),
            "openblas_num_threads": rec.get("env", {}).get("OPENBLAS_NUM_THREADS"),
            "what_ran": _hyperqc_summary(runs[-1]),
            "gpu4pyscf_contraction": rec.get("gpu4pyscf_contraction"),
            "error": rec.get("error"), "started": rec.get("started"),
            "versions": rec.get("versions", {}), "notes": mol.get("notes", []),
        }
        m = rec.get("machine") or {}
        probes = [x for x in (m.get("cpu_probe_start"), m.get("cpu_probe_end")) if x]
        host = m.get("host_load") or {}
        row.update({
            "machine_recorded": bool(m),
            "machine_valid": m.get("valid") if m else None,
            "host_load_max": host.get("max_percent"),
            "host_load_mean": host.get("mean_percent"),
            "host_load_limit": host.get("limit_percent"),
            "host_load_busiest": host.get("busiest"),
            "ac_online": (m.get("power_start") or {}).get("ac_online"),
            "battery_percent": (m.get("power_start") or {}).get("battery_percent"),
            "on_battery_fraction": m.get("on_battery_fraction"),
            "suspended_s": m.get("suspended_s"),
            "cpu_probe_start": m.get("cpu_probe_start"), "cpu_probe_end": m.get("cpu_probe_end"),
            "cpu_probe_min": min(probes) if probes else None,
            "gpu_probe_sgemm": (m.get("gpu_probe_start") or {}).get("sgemm_gflops"),
            "gpu_probe_dgemm": (m.get("gpu_probe_start") or {}).get("dgemm_gflops"),
        })
        rows.append(row)
    return rows


def case_key(row: dict[str, Any]) -> tuple:
    return (row["method"], row["xc"] or "", row["system"], row["basis"])


def derive(rows: list[dict[str, Any]]) -> None:
    """Add speed-ups and energy deviations relative to the reference engines."""
    groups: dict[tuple, dict[str, dict[str, Any]]] = {}
    for r in rows:
        if not r["limits"]:
            groups.setdefault(case_key(r), {})[r["engine"]] = r
    for r in rows:
        ref = groups.get(case_key(r), {})
        t = r["warm_median_s"]
        for name, col in (("pyscf", "speedup_vs_pyscf"), ("pyscf@stock", "speedup_vs_pyscf_stock"),
                          ("pyscf@tuned", "speedup_vs_pyscf_tuned"),
                          ("gpu4pyscf@stock", "speedup_vs_gpu4pyscf_stock"),
                          ("gpu4pyscf-fp32", "speedup_vs_gpu4pyscf_fp32")):
            base = ref.get(name, {}).get("warm_median_s")
            r[col] = (base / t) if (base and t) else None
        # GPU4PySCF in float64: the faster of its configurations, like "best PySCF"
        gbest = [ref[n]["warm_median_s"] for n in GPU4PYSCF_FP64
                 if ref.get(n, {}).get("warm_median_s")]
        r["speedup_vs_gpu4pyscf"] = (min(gbest) / t) if (gbest and t) else None
        cpu = ref.get("pyscf") or ref.get("pyscf@tuned") or ref.get("pyscf@stock") or {}
        best = [ref[n]["warm_median_s"] for n in ("pyscf", "pyscf@tuned", "pyscf@stock")
                if ref.get(n, {}).get("warm_median_s")]
        r["speedup_vs_best_pyscf"] = (min(best) / t) if (best and t) else None
        e0 = cpu.get("energy")
        r["delta_e"] = (r["energy"] - e0) if (e0 is not None and r["energy"] is not None) else None


def problem_size(row: dict[str, Any]) -> float:
    if row.get("method") in ("ccsd", "df-ccsd") and row.get("nocc") and row.get("nvir"):
        return float(row["nocc"]) ** 2 * float(row["nvir"]) ** 4
    if row.get("naux") and row.get("nocc") and row.get("nvir"):
        return float(row["nocc"]) ** 2 * float(row["nvir"]) ** 2 * float(row["naux"])
    return float(row.get("nao") or 0) ** 3


# ------------------------------------------------------------------ markdown
def _f(x: Optional[float], fmt: str = "{:.3f}") -> str:
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else fmt.format(x)


def _engine_rank(name: str) -> int:
    return ENGINE_ORDER.index(name) if name in ENGINE_ORDER else len(ENGINE_ORDER)


def _hardware_line() -> str:
    path = os.path.join(ROOT, "reports", "hardware_profile_wsl.json")
    try:
        with open(path, encoding="utf-8") as fh:
            hw = json.load(fh)
        cpu = hw.get("cpu", {})
        gpus = hw.get("gpus") or [{}]
        mem = hw.get("memory", {})
        system = str(hw.get('os_name', '')).strip()
        if hw.get("is_wsl"):
            system += " under WSL2"
        return (f"{cpu.get('model', 'CPU ?')} ({cpu.get('physical_cores', '?')} cores / "
                f"{cpu.get('logical_cores', '?')} threads), "
                f"{(mem.get('total_bytes') or 0) / 2**30:.1f} GiB RAM visible to the OS, "
                f"{gpus[0].get('name', 'GPU ?')} "
                f"({(gpus[0].get('memory_total_bytes') or 0) / 2**30:.0f} GiB VRAM), {system}")
    except (OSError, ValueError, AttributeError, IndexError):
        return "see reports/hardware_profile_*.md"


def not_comparable(row: dict[str, Any]) -> Optional[str]:
    """Why a case was not measured in a normal machine state (it then ran ...), or ``None``."""
    if row.get("machine_valid") is False:
        return (f"suspended for {row['suspended_s']:.0f} s" if (row.get("suspended_s") or 0) > 1
                else "on battery")
    top, limit = row.get("host_load_max"), row.get("host_load_limit")
    if top is not None and limit is not None and top >= limit:
        return (f"while other programs used up to {top:.0f} % of the CPUs "
                f"({row.get('host_load_busiest') or '?'})")
    return None


def _machine_lines(ok: list[dict[str, Any]]) -> list[str]:
    """Protocol lines about the state of the machine during the measurements."""
    out: list[str] = []
    rec = [r for r in ok if r.get("machine_recorded")]
    if not rec:
        return ["- Machine state (mains power, suspend, speed probe) was not recorded for these "
                "cases."]
    missing = len(ok) - len(rec)
    bad = [r for r in rec if r.get("machine_valid") is False]
    unknown = [r for r in rec if r.get("ac_online") is None]
    text = (f"- Machine state: {len(rec) - len(bad)} of {len(rec)} cases ran entirely on mains "
            "power without a suspend")
    if unknown:
        text += f" ({len(unknown)} without a readable power state)"
    if missing:
        text += f"; {missing} older records carry no state information"
    out.append(text + ".")
    hosted = [r for r in rec if r.get("host_load_max") is not None]
    if hosted:
        tops = [r["host_load_max"] for r in hosted]
        limits = sorted({r["host_load_limit"] for r in hosted if r.get("host_load_limit")})
        text = (f"- Load of the host by other programs (Windows processes outside the WSL2 "
                f"virtual machine, `scripts/host_load.ps1`), highest sample during each case: "
                f"median {statistics.median(tops):.1f} %, at most {max(tops):.1f} % of the CPUs")
        if limits:
            text += f"; limit {', '.join(f'{x:g}' for x in limits)} %"
        if len(hosted) < len(rec):
            text += f"; {len(rec) - len(hosted)} cases have no host-load record"
        out.append(text + ".")
    for r in rec:
        why = not_comparable(r)
        if why:
            out.append(f"- **Not comparable:** {r['system']}/{r['basis']} {r['method']} "
                       f"{r['engine']} ran {why}; its timings are listed but should be ignored.")
    probes = [r["cpu_probe_min"] for r in rec if r.get("cpu_probe_min")]
    if probes:
        med = statistics.median(probes)
        slow = [r for r in rec if r.get("cpu_probe_min") and r["cpu_probe_min"] < 0.85 * med]
        line = (f"- CPU speed probe taken before and after every case (all hardware threads; "
                f"lower of the two): median {med:.0f}, range {min(probes):.0f} to "
                f"{max(probes):.0f} million evaluations per second")
        if slow:
            line += ("; more than 15 % below the median for "
                     + ", ".join(sorted({f"{r['system']}/{r['basis']} {r['method']} {r['engine']}"
                                         for r in slow}))
                     + " (the machine was slower then: read those rows with care)")
        out.append(line + ".")
    for key, what in (("gpu_probe_sgemm", "float32"), ("gpu_probe_dgemm", "float64")):
        vals = [r[key] for r in rec if r.get(key)]
        if not vals:
            continue
        med = statistics.median(vals)
        slow = [r for r in rec if r.get(key) and r[key] < 0.85 * med]
        line = (f"- GPU speed probe before every case ({what} GEMM, separate process): median "
                f"{med:.0f}, range {min(vals):.0f} to {max(vals):.0f} GFLOP/s")
        if slow:
            line += ("; more than 15 % below the median for "
                     + ", ".join(sorted({f"{r['system']}/{r['basis']} {r['method']} {r['engine']}"
                                         for r in slow})))
        out.append(line + ".")
    return out


def _contraction_lines(ok: list[dict[str, Any]]) -> list[str]:
    """Protocol lines about the tensor contraction backend GPU4PySCF ran with."""
    g4 = [r for r in ok if r["engine"].startswith("gpu4pyscf")]
    if not g4:
        return []
    known = [r for r in g4 if r.get("gpu4pyscf_contraction")]
    if not known:
        return ["- GPU4PySCF's contraction backend (cuTENSOR or `cupy.einsum`) was not recorded for "
                "these cases."]
    out = []
    einsum = [r for r in known if r["gpu4pyscf_contraction"] != "cutensor"]
    text = (f"- GPU4PySCF contraction backend, recorded per case: cuTENSOR in "
            f"{len(known) - len(einsum)} of {len(known)} GPU4PySCF cases")
    if einsum:
        text += (f", `cupy.einsum` in {len(einsum)}. The *as installed* rows show what the pip "
                 "wheels give on this machine: the loader does not find the cuTENSOR libraries, "
                 "`import cupyx.cutensor` fails and GPU4PySCF falls back with a one-line "
                 "warning. The other GPU4PySCF rows pre-load the libraries first (the same "
                 "pre-load HyperQC does in its own processes), and ratios \"vs best GPU4PySCF\" "
                 "use the faster of the two")
    out.append(text + ".")
    wrong = [r for r in einsum if not r["engine"].endswith("@stock")]
    for r in wrong:
        out.append(f"- **Baseline handicapped:** {r['system']}/{r['basis']} {r['method']} "
                   f"{r['engine']} ran with `cupy.einsum` although cuTENSOR was meant to be loaded.")
    if len(known) < len(g4):
        out.append(f"- {len(g4) - len(known)} older GPU4PySCF records carry no backend information.")
    return out


def geomean(values: list[float]) -> Optional[float]:
    vals = [v for v in values if v and v > 0]
    return math.exp(statistics.fmean(math.log(v) for v in vals)) if vals else None


def markdown(rows: list[dict[str, Any]], name: str, suite: dict[str, Any],
             figures: list[tuple[str, str]]) -> str:
    out: list[str] = []
    ok = [r for r in rows if not r["error"]]
    versions = next((r["versions"] for r in ok if r["versions"]), {})
    out.append(f"# Benchmark suite `{name}`\n")
    if suite.get("description"):
        out.append(suite["description"][0].upper() + suite["description"][1:] + ".\n")
    out.append(f"- Generated {time.strftime('%Y-%m-%d %H:%M')} from {len(rows)} case records "
               f"({len(rows) - len(ok)} failed); measured "
               f"{min((r['started'] or '') for r in rows)[:10]}.")
    out.append(f"- Hardware: {_hardware_line()}.")
    out.append("- Software: " + ", ".join(f"{k} {v}" for k, v in versions.items()
                                          if v and k not in ("platform", "hyperqc_git_commit"))
               + ".")
    commits: dict[str, int] = {}
    for r in rows:
        c = (r["versions"] or {}).get("hyperqc_git_commit")
        if c:
            commits[c] = commits.get(c, 0) + 1
    if len(commits) == 1:
        out.append(f"- HyperQC commit: `{next(iter(commits))}`.")
    elif commits:
        out.append("- HyperQC commits: " + ", ".join(
            f"`{c}` ({n} cases)" for c, n in sorted(commits.items(), key=lambda kv: -kv[1]))
            + ". The suite was not measured at a single commit; see `BENCHMARK_RESULTS.md` for "
              "what changed between them.")
    counts = sorted({int(r["warm_n"]) for r in ok if r.get("warm_n")})
    n_txt = (f"{counts[0]}" if len(counts) == 1 else
             f"{counts[0]} to {counts[-1]} (fewer for the long cases)") if counts else "no"
    runs_txt = "one warm run" if counts == [1] else f"{n_txt} warm runs"
    out.append("- Protocol: one process per case, cases strictly sequential; one cold run, then "
               f"{runs_txt} with a fresh method object each; times are "
               "wall-clock seconds. Speed-ups are ratios of warm medians (>1: faster than the "
               "reference).")
    mp2 = any(r["method"] == "df-mp2" for r in rows)
    if mp2:
        out.append("- DF-MP2: only the correlation step is timed (three-centre integrals, "
                   "transformation, fit, pair energies; no amplitudes stored) on a converged "
                   "DF-RHF reference computed beforehand with PySCF; identical RI basis and "
                   "frozen core for every engine.")
    if any(r["method"] in ("ccsd", "df-ccsd") for r in rows):
        out.append("- CCSD: the whole coupled-cluster step is timed (integral transformation and "
                   "iterations to PySCF's default thresholds, conv_tol 1e-7 Eh and 1e-5 on the "
                   "amplitudes) on a converged RHF reference; frozen core. GPU4PySCF's CCSD is "
                   "integral-direct on the GPU and exists for conventional integrals only. For "
                   "conventional CCSD the CPU engines start with the AO integrals in memory "
                   "whenever PySCF would have kept them after the SCF (it then transforms them "
                   "in core), as in a script that runs SCF and CCSD in one process.")
    if any(r.get("single_run") for r in ok):
        out.append("- Cases marked *single run* were executed once (no warm repetitions); their "
                   "one wall time takes the place of the warm median, so they carry no "
                   "information about scatter.")
    mems = sorted({int(r["max_memory_mb"]) for r in rows if r.get("max_memory_mb")})
    if mems:
        out.append("- PySCF `max_memory`: " + ", ".join(f"{m} MB" for m in mems)
                   + " (the same for every engine of a case).")
    for note in sorted({n for r in rows for n in r["notes"]}):
        out.append(f"- Note: {note}.")
    out.extend(_contraction_lines(ok))
    out.extend(_machine_lines(ok))
    loads = [r["loadavg_start"] for r in ok if r["loadavg_start"] is not None]
    if loads:
        out.append(f"- 1-minute load average when the cases started: median "
                   f"{statistics.median(loads):.2f}, maximum {max(loads):.2f}. Cases follow each "
                   "other directly, so this mostly reflects the case that had just ended, not "
                   "foreign load. Expect run-to-run scatter of several percent on a laptop, more "
                   "for sub-second cases; min and max are listed for that reason.")
    out.append("")
    for title, fname in figures:
        out.append(f"![{title}]({fname})\n")

    # ---- summary of speed-ups
    cases = sorted({case_key(r) for r in rows},
                   key=lambda k: (k[0], k[1], min(problem_size(r) for r in rows
                                                 if case_key(r) == k)))
    by = {(case_key(r), r["engine"], r["limits"]): r for r in rows}
    for method in sorted({k[0] for k in cases}):
        mcases = [k for k in cases if k[0] == method]
        if method in ("ccsd", "df-ccsd"):
            cols = [("hyperqc-auto", "speedup_vs_pyscf_stock", "auto vs PySCF as installed"),
                    ("hyperqc-auto", "speedup_vs_best_pyscf", "auto vs best PySCF"),
                    ("hyperqc-balanced", "speedup_vs_best_pyscf", "balanced vs best PySCF"),
                    ("hyperqc-auto", "speedup_vs_gpu4pyscf_stock", "auto vs GPU4PySCF as installed"),
                    ("hyperqc-auto", "speedup_vs_gpu4pyscf", "auto vs best GPU4PySCF"),
                    (GPU4PYSCF_FP64, "speedup_vs_best_pyscf", "best GPU4PySCF vs best PySCF")]
        elif method == "df-mp2":
            cols = [("hyperqc-auto", "speedup_vs_pyscf_stock", "auto vs PySCF as installed"),
                    ("hyperqc-auto", "speedup_vs_best_pyscf", "auto vs best PySCF"),
                    ("hyperqc-auto", "speedup_vs_gpu4pyscf_stock", "auto vs GPU4PySCF as installed"),
                    ("hyperqc-auto", "speedup_vs_gpu4pyscf", "auto vs best GPU4PySCF"),
                    ("hyperqc-balanced", "speedup_vs_gpu4pyscf", "balanced vs best GPU4PySCF"),
                    ("hyperqc-balanced", "speedup_vs_gpu4pyscf_fp32", "balanced vs GPU4PySCF FP32"),
                    (GPU4PYSCF_FP64, "speedup_vs_best_pyscf", "best GPU4PySCF vs best PySCF")]
        else:
            cols = [("hyperqc-auto", "speedup_vs_pyscf_stock", "auto vs PySCF as installed"),
                    ("hyperqc-auto", "speedup_vs_best_pyscf", "auto vs best PySCF"),
                    ("hyperqc-auto", "speedup_vs_gpu4pyscf_stock", "auto vs GPU4PySCF as installed"),
                    ("hyperqc-auto", "speedup_vs_gpu4pyscf", "auto vs best GPU4PySCF"),
                    ("hyperqc-cpu", "speedup_vs_pyscf_stock", "cpu vs PySCF as installed"),
                    (GPU4PYSCF_FP64, "speedup_vs_best_pyscf", "best GPU4PySCF vs best PySCF")]
        acc: dict[str, list[float]] = {c[2]: [] for c in cols}
        table: list[tuple[str, str, Any, dict[str, Optional[float]]]] = []
        for k in mcases:
            any_row = next(r for r in rows if case_key(r) == k)
            values: dict[str, Optional[float]] = {}
            for eng, col, label in cols:
                # a tuple of engines: the best value among those present
                engs = (eng,) if isinstance(eng, str) else eng
                found = [x for x in ((by.get((k, e, "")) or {}).get(col) for e in engs) if x]
                v = max(found) if found else None
                values[label] = v
                if v:
                    acc[label].append(v)
            label = k[2] + (f" ({k[1]})" if k[1] else "")
            table.append((label, k[3], any_row["nao"] or "–", values))
        # a column no case of this suite can fill (no such engine was run) is left out,
        # and so is the whole table when nothing can be compared
        shown = [c[2] for c in cols if acc[c[2]]]
        if shown:
            out.append(f"## {method.upper()}: speed-up summary\n")
            out.append("| system | basis | N_ao | " + " | ".join(shown) + " |")
            out.append("|---|---|---:|" + "---:|" * len(shown))
            for label, basis, nao, values in table:
                out.append(f"| {label} | {basis} | {nao} | "
                           + " | ".join(_f(values[c], "{:.2f}x") for c in shown) + " |")
            if len(table) > 1:
                out.append("| **geometric mean** | | | "
                           + " | ".join(_f(geomean(acc[c]), "**{:.2f}x**") for c in shown) + " |")
            out.append("")
        if method == "df-mp2":
            out.append("HyperQC *auto* computes in float64 throughout (precision `strict`); "
                       "*balanced* runs the pair GEMMs in float32 and verifies a sample of pairs "
                       "in float64 before accepting the result.\n")

        # ---- per-case tables
        out.append(f"## {method.upper()}: all measurements\n")
        for k in mcases:
            crow = [r for r in rows if case_key(r) == k]
            first = crow[0]
            dims = f"N_ao = {first['nao']}"
            if first.get("naux"):
                dims += (f", active occupied = {first['nocc']}, virtual = {first['nvir']}, "
                         f"N_aux = {first['naux']}")
            out.append(f"### {k[2]} / {k[3]}" + (f" / {k[1]}" if k[1] else "") + f" ({dims})\n")
            out.append("| engine | cold s | warm median s | min | max | vs best PySCF | "
                       "vs best GPU4PySCF | ΔE vs PySCF (Eh) | peak RSS GiB | peak VRAM GiB | "
                       "what ran |")
            out.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
            for r in sorted(crow, key=lambda r: (_engine_rank(r["engine"]), r["limits"])):
                label = ENGINE_NAMES.get(r["engine"], r["engine"])
                if r["limits"]:
                    label += f" [{r['limits']}]"
                if r["error"]:
                    out.append(f"| {label} | – | – | – | – | – | – | – | – | – | "
                               f"**failed**: {str(r['error'])[:120]} |")
                    continue
                gpu_ref = "speedup_vs_gpu4pyscf_fp32" if r["engine"] in (
                    "hyperqc-balanced", "hyperqc-fast") and r.get("speedup_vs_gpu4pyscf_fp32") \
                    else "speedup_vs_gpu4pyscf"
                gtxt = _f(r.get(gpu_ref), "{:.2f}x")
                if gpu_ref.endswith("fp32") and gtxt != "–":
                    gtxt += " (FP32)"
                if r.get("single_run"):
                    label += " (single run)"
                if r.get("cycles") and r["cycles"] > 0 and method in ("ccsd", "df-ccsd"):
                    label += f", {r['cycles']} iterations"
                if r.get("converged") is False:
                    label += ", **not converged**"
                if r["engine"].startswith("gpu4pyscf") and r.get("gpu4pyscf_contraction"):
                    r["what_ran"] = f"contractions: {r['gpu4pyscf_contraction']}"
                out.append(
                    f"| {label} | {_f(r['cold_s'], '{:.2f}')} | {_f(r['warm_median_s'])} | "
                    f"{_f(r['warm_min_s'])} | {_f(r['warm_max_s'])} | "
                    f"{_f(r.get('speedup_vs_best_pyscf'), '{:.2f}x')} | {gtxt} | "
                    f"{_f(r.get('delta_e'), '{:+.1e}')} | {_f(r['rss_peak_gib'], '{:.2f}')} | "
                    f"{_f(r['vram_peak_gib'], '{:.2f}')} | {r['what_ran']} |")
            out.append("")
    # ---- accuracy
    acc_lines = []
    for eng in sorted({r["engine"] for r in ok}, key=_engine_rank):
        d = [abs(r["delta_e"]) for r in ok if r["engine"] == eng and r.get("delta_e") is not None]
        if d:
            acc_lines.append(f"| {ENGINE_NAMES.get(eng, eng)} | {len(d)} | {max(d):.1e} |")
    if acc_lines:
        out.append("## Accuracy\n")
        out.append("| engine | cases | max \\|ΔE\\| vs PySCF (Eh) |")
        out.append("|---|---:|---:|")
        out.extend(acc_lines)
        out.append("")
    out.append("Peak VRAM is read from the device (all processes), so it includes whatever the "
               "desktop session had allocated; peak RSS is this process' resident set.\n")
    failed = [r for r in rows if r["error"]]
    if failed:
        out.append("## Failed cases\n")
        for r in failed:
            out.append(f"- `{r['file']}`: {r['error']}")
        out.append("")
    return "\n".join(out)


# ------------------------------------------------------------------- figures
def _style(ax: Any) -> None:
    ax.set_facecolor("#ffffff")
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.spines["bottom"].set_linewidth(1.0)
    ax.tick_params(colors=INK2, length=0, labelsize=8)
    ax.xaxis.grid(True, color=GRID, linewidth=1.0)
    ax.set_axisbelow(True)


def figure_times(rows: list[dict[str, Any]], method: str, path: str) -> bool:
    """Small multiples: one panel per system, one bar per engine (warm median)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, Patch

    sel = [r for r in rows if r["method"] == method and not r["error"] and not r["limits"]
           and r["warm_median_s"]]
    cases = sorted({case_key(r) for r in sel},
                   key=lambda k: min(problem_size(r) for r in sel if case_key(r) == k))
    if not cases:
        return False
    ncol = min(4, len(cases))
    nrow = -(-len(cases) // ncol)
    engines = sorted({r["engine"] for r in sel}, key=_engine_rank)
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.6 * ncol + 2.0, 0.27 * len(engines) * nrow
                                                  + 1.0 * nrow + 1.3), squeeze=False)
    fig.patch.set_facecolor("#ffffff")
    for idx, k in enumerate(cases):
        ax = axes[idx // ncol][idx % ncol]
        _style(ax)
        crow = {r["engine"]: r for r in sel if case_key(r) == k}
        tmax = max(r["warm_max_s"] or r["warm_median_s"] for r in crow.values())
        ax.set_xlim(0, tmax * 1.32)
        ax.set_ylim(len(engines) - 0.5, -0.5)
        for y, eng in enumerate(engines):
            r = crow.get(eng)
            if r is None:
                continue
            t = r["warm_median_s"]
            colour = ACCENT if eng.startswith("hyperqc") else MUTED
            pad = 0.02 * tmax
            # rounded at the data end, square at the baseline (the left part is clipped)
            ax.add_patch(FancyBboxPatch((-10 * pad, y - 0.31), t + 10 * pad, 0.62,
                                        boxstyle=f"round,pad=0,rounding_size={min(pad, 0.3)}",
                                        mutation_aspect=0.62 / max(pad, 1e-9) * 0.5,
                                        facecolor=colour, edgecolor="none", clip_on=True))
            if r["warm_min_s"] and r["warm_max_s"] and r["warm_max_s"] > r["warm_min_s"]:
                ax.plot([r["warm_min_s"], r["warm_max_s"]], [y, y], color=INK, linewidth=1.0,
                        solid_capstyle="butt")
            ax.text(max(t, r["warm_max_s"] or t) + 1.5 * pad, y,
                    f"{t:.2f} s" if t < 10 else f"{t:.1f} s",
                    va="center", ha="left", fontsize=8, color=INK)
        ax.set_yticks(range(len(engines)))
        if idx % ncol == 0:
            ax.set_yticklabels([ENGINE_NAMES.get(e, e) for e in engines], fontsize=8, color=INK)
        else:
            ax.set_yticklabels([])
        first = next(iter(crow.values()))
        title = f"{k[2]} / {k[3]}" + (f" / {k[1]}" if k[1] else "")
        ax.set_title(f"{title}  ·  {first['nao']} AOs", fontsize=9, color=INK, loc="left", pad=6)
        ax.set_xlabel("seconds", fontsize=8, color=INK2)
    for idx in range(len(cases), nrow * ncol):
        axes[idx // ncol][idx % ncol].set_visible(False)
    what = {"df-mp2": "DF-MP2 correlation step", "df-rhf": "DF-RHF from scratch",
            "df-rks": "DF-RKS from scratch", "ccsd": "CCSD (conventional integrals)",
            "df-ccsd": "DF-CCSD"}.get(method, method)
    fig.suptitle(f"{what}: warm wall time per engine", x=0.01, ha="left", fontsize=12,
                 color=INK, fontweight="bold")
    fig.text(0.01, 1 - 0.55 / fig.get_figheight(),
             "Median of the warm runs; the thin black line spans the fastest and slowest warm run. "
             "Each panel has its own time axis.", fontsize=8.5, color=INK2, ha="left", va="top")
    fig.legend(handles=[Patch(facecolor=ACCENT, label="HyperQC"),
                        Patch(facecolor=MUTED, label="PySCF / GPU4PySCF")],
               loc="upper right", frameon=False, fontsize=8.5, ncol=2, labelcolor=INK2)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.85 / fig.get_figheight()))
    fig.savefig(path, dpi=160, facecolor="#ffffff")
    plt.close(fig)
    return True


def _spread(values: list[float], gap: float) -> list[float]:
    """Positions as close as possible to ``values`` that are at least ``gap`` apart.

    Used for the labels at the line ends: values that nearly coincide would otherwise be
    printed on top of each other. The order of the values is kept."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    clusters = [[values[i], [i]] for i in order]          # [centre, members]
    merged = True
    while merged:
        merged = False
        for a in range(len(clusters) - 1):
            (ca, ma), (cb, mb) = clusters[a], clusters[a + 1]
            if (cb - (len(mb) - 1) * gap / 2) - (ca + (len(ma) - 1) * gap / 2) < gap:
                n = len(ma) + len(mb)
                clusters[a:a + 2] = [[(ca * len(ma) + cb * len(mb)) / n, ma + mb]]
                merged = True
                break
    out = [0.0] * len(values)
    for centre, members in clusters:
        for j, i in enumerate(members):
            out[i] = centre + (j - (len(members) - 1) / 2) * gap
    return out


def figure_speedup(rows: list[dict[str, Any]], method: str, path: str) -> bool:
    """Speed-up over the reference implementations against problem size."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sel = {(case_key(r), r["engine"]): r for r in rows
           if r["method"] == method and not r["error"] and not r["limits"]}
    cases = sorted({k for k, _e in sel}, key=lambda k: min(problem_size(r) for (kk, _e), r
                                                           in sel.items() if kk == k))
    if method == "df-mp2":
        series = [("hyperqc-auto", "speedup_vs_gpu4pyscf",
                   "HyperQC auto vs GPU4PySCF (both float64; its faster configuration)"),
                  ("hyperqc-balanced", "speedup_vs_gpu4pyscf_fp32",
                   "HyperQC balanced vs GPU4PySCF FP32 (both float32)"),
                  ("hyperqc-auto", "speedup_vs_best_pyscf",
                   "HyperQC auto vs PySCF (best of its CPU configurations)")]
    else:
        series = [("hyperqc-auto", "speedup_vs_gpu4pyscf",
                   "HyperQC auto vs GPU4PySCF (its faster configuration)"),
                  ("hyperqc-auto", "speedup_vs_best_pyscf",
                   "HyperQC auto vs PySCF (best of its CPU configurations)"),
                  ("hyperqc-auto", "speedup_vs_pyscf_stock", "HyperQC auto vs PySCF as installed")]
    data = []
    for eng, col, label in series:
        ys = [(sel.get((k, eng)) or {}).get(col) for k in cases]
        if any(y for y in ys):
            data.append((label, ys))
    if not data or len(cases) < 2:
        return False
    fig, ax = plt.subplots(figsize=(max(7.0, 1.15 * len(cases) + 2.5), 4.3))
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=INK2, length=0, labelsize=8.5)
    ax.yaxis.grid(True, color=GRID, linewidth=1.0)
    ax.set_axisbelow(True)
    ax.axhline(1.0, color=AXIS, linewidth=1.0)
    ax.text(len(cases) - 0.55, 1.0, "parity", fontsize=8, color=INK2, va="bottom", ha="right")
    xs = list(range(len(cases)))
    top = max(y for _l, ys in data for y in ys if y)
    ymax = max(1.2, top * 1.15)
    ends = []
    for i, (label, ys) in enumerate(data):
        pts = [(x, y) for x, y in zip(xs, ys) if y]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=SERIES[i], linewidth=2.0,
                marker="o", markersize=7, markeredgecolor="#ffffff", markeredgewidth=2.0,
                solid_joinstyle="round", solid_capstyle="round", label=label, zorder=3)
        if pts:                      # label the last point only
            ends.append(pts[-1])
    # one text line is about 6 % of the axis height: keep the end labels that far apart
    for (x, y), ylab in zip(ends, _spread([p[1] for p in ends], 0.062 * ymax)):
        ax.text(x + 0.09, ylab, f"{y:.2f}x", fontsize=8.5, color=INK, va="center", ha="left")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{k[2]}\n{k[3]}" for k in cases], fontsize=8, color=INK)
    ax.set_xlim(-0.4, len(cases) - 0.35)
    ax.set_ylim(0, ymax)
    ax.set_ylabel("speed-up (ratio of warm medians)", fontsize=8.5, color=INK2)
    what = {"df-mp2": "DF-MP2 correlation step", "df-rhf": "DF-RHF", "df-rks": "DF-RKS",
            "ccsd": "CCSD", "df-ccsd": "DF-CCSD"}.get(method, method)
    ax.set_title(f"{what}: HyperQC relative to the reference implementations", fontsize=11.5,
                 color=INK, loc="left", fontweight="bold", pad=30)
    ax.text(0.0, 1.035, "Ordered by formal operation count; above 1 HyperQC is faster. "
            "Same machine, same inputs.", transform=ax.transAxes, fontsize=8.5, color=INK2)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), frameon=False, fontsize=8.5,
              ncol=1 if len(data) > 2 else 2, labelcolor=INK2)
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor="#ffffff")
    plt.close(fig)
    return True


# ---------------------------------------------------------------------- main
CSV_COLUMNS = ["method", "xc", "system", "basis", "engine", "limits", "nao", "nocc", "nvir", "naux",
               "cold_s", "warm_median_s", "warm_min_s", "warm_max_s", "warm_stdev_s", "warm_n",
               "speedup_vs_pyscf", "speedup_vs_pyscf_stock", "speedup_vs_pyscf_tuned",
               "speedup_vs_best_pyscf", "speedup_vs_gpu4pyscf_stock", "speedup_vs_gpu4pyscf",
               "speedup_vs_gpu4pyscf_fp32", "energy", "e_corr", "delta_e", "converged", "cycles",
               "rss_peak_gib", "vram_peak_gib", "vram_baseline_gib", "gpu_energy_j",
               "loadavg_start", "ac_online", "battery_percent", "on_battery_fraction",
               "suspended_s", "cpu_probe_start", "cpu_probe_end", "gpu_probe_sgemm",
               "gpu_probe_dgemm", "machine_valid", "host_load_max", "host_load_mean",
               "host_load_limit",
               "openblas_coretype", "max_memory_mb", "gpu4pyscf_contraction", "what_ran", "error",
               "started",
               "file"]


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("directory", help="directory with the per-case JSON records")
    ap.add_argument("--name", default=None, help="report name (default: directory name)")
    ap.add_argument("--out", default=os.path.join(ROOT, "reports", "benchmarks"))
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args(argv)
    name = args.name or os.path.basename(os.path.normpath(args.directory))
    rows = load(args.directory)
    if not rows:
        raise SystemExit(f"no case records in {args.directory}")
    derive(rows)
    suite: dict[str, Any] = {}
    try:
        with open(os.path.join(args.directory, "_suite.json"), encoding="utf-8") as fh:
            suite = json.load(fh)
    except (OSError, ValueError):
        pass
    os.makedirs(args.out, exist_ok=True)
    figures: list[tuple[str, str]] = []
    if not args.no_figures:
        try:
            for method in sorted({r["method"] for r in rows}):
                f1 = f"{name}_{method}_times.png"
                if figure_times(rows, method, os.path.join(args.out, f1)):
                    figures.append((f"{method}: warm wall time per engine", f1))
                f2 = f"{name}_{method}_speedup.png"
                if figure_speedup(rows, method, os.path.join(args.out, f2)):
                    figures.append((f"{method}: speed-up against problem size", f2))
        except ImportError:
            print("matplotlib is not installed: figures skipped")
    public = [{k: v for k, v in r.items() if k not in ("versions",)} for r in rows]
    with open(os.path.join(args.out, f"{name}.json"), "w", encoding="utf-8") as fh:
        json.dump({"name": name, "suite": suite,
                   "versions": next((r["versions"] for r in rows if r["versions"]), {}),
                   "rows": public}, fh, indent=1)
    with open(os.path.join(args.out, f"{name}.csv"), "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(args.out, f"{name}.md"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(markdown(rows, name, suite, figures))
    print(f"{len(rows)} records -> {os.path.join(args.out, name)}.{{md,json,csv}}"
          + (f" + {len(figures)} figure(s)" if figures else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
