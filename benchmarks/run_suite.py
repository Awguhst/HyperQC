"""Run a named benchmark suite: one fresh process per case, strictly sequential.

    python benchmarks/run_suite.py --list
    python benchmarks/run_suite.py --suite mp2 --out reports/raw/mp2
    python benchmarks/run_suite.py --suite mp2 --only 'anthracene.*hyperqc' --repeats 5
    python benchmarks/report.py reports/raw/mp2 --name mp2

Every case is executed by ``run_case.py`` in its own interpreter so that the
engines cannot influence each other, and the cases run one after another so
that they do not compete for the machine.  A case that fails or times out is
recorded as such and the suite continues.  ``--resume`` skips cases that
already have a successful record.

The runner waits for mains power before every case and measures a case again
when it lost mains power or the machine slept.  With ``--host-load FILE`` it
also waits until other programs have left the machine alone for a few minutes
and measures a case again when they did not during the case; under WSL2 those
programs run on the Windows host, where ``scripts/host_load.ps1`` writes FILE.

Engine names may carry an environment variant, ``engine@variant``:

``@stock``   the BLAS kernel selection is left to the library (no
             ``OPENBLAS_CORETYPE``): what a plain ``pip install pyscf`` gives.
             For GPU4PySCF also: no cuTENSOR pre-load, so it contracts with
             ``cupy.einsum`` where the pip wheels leave cuTENSOR unloadable.
``@tuned``   the best CPU configuration found for PySCF on the reference
             machine: AVX2 BLAS kernels and ``OPENBLAS_NUM_THREADS=1`` (PySCF's
             OpenMP kernels keep all their threads).  This is the "PySCF with
             optimised CPU libraries" baseline.
(no suffix)  the environment the suite itself was started in; under
             ``scripts/wsl_run.sh`` that means ``OPENBLAS_CORETYPE=Haswell`` on
             AVX2 CPUs that PySCF's bundled OpenBLAS does not recognise.
             GPU4PySCF gets cuTENSOR pre-loaded (see ``run_case.py``).

The suites are sized for a 6 GB GPU and ~8 GB of host RAM.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import re
import subprocess
import sys
import time
from typing import Any, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import machine_state  # noqa: E402  (same directory)

MP2_ENGINES = ("pyscf@stock", "pyscf", "pyscf@tuned", "gpu4pyscf@stock", "gpu4pyscf",
               "gpu4pyscf-fp32", "hyperqc-cpu", "hyperqc-cuda", "hyperqc-hybrid", "hyperqc-auto",
               "hyperqc-balanced")
SCF_ENGINES = ("pyscf@stock", "pyscf", "pyscf@tuned", "gpu4pyscf@stock", "gpu4pyscf",
               "hyperqc-cpu", "hyperqc-auto")


@dataclasses.dataclass(frozen=True)
class Case:
    system: str
    basis: str
    method: str
    engine: str                    # may carry "@variant"
    frozen_core: bool = False
    xc: Optional[str] = None
    vram_limit_gb: Optional[float] = None
    ram_limit_gb: Optional[float] = None
    tag: str = ""                  # distinguishes otherwise identical cases (resource limits)
    repeats: Optional[int] = None  # warm repetitions; None: the suite default
    max_memory_mb: Optional[int] = None  # PySCF max_memory; None: the suite default

    @property
    def ident(self) -> str:
        parts = [self.system, self.basis, self.method, self.engine.replace("@", "-")]
        if self.xc:
            parts.insert(3, self.xc)
        if self.tag:
            parts.append(self.tag)
        return re.sub(r"[^A-Za-z0-9_.+-]", "_", "__".join(parts))


def _mp2(systems: list[tuple[str, str]], engines: tuple[str, ...] = MP2_ENGINES) -> list[Case]:
    return [Case(s, b, "df-mp2", e, frozen_core=True) for s, b in systems for e in engines]


def _scf(systems: list[tuple[str, str]], method: str, xc: Optional[str] = None,
         engines: tuple[str, ...] = SCF_ENGINES) -> list[Case]:
    return [Case(s, b, method, e, xc=xc) for s, b in systems for e in engines]


CC_ENGINES = ("pyscf@stock", "pyscf", "gpu4pyscf", "hyperqc-auto", "hyperqc-balanced")
CC_ENGINES_SMALL = ("pyscf@stock", "pyscf", "pyscf@tuned", "gpu4pyscf@stock", "gpu4pyscf",
                    "hyperqc-auto", "hyperqc-balanced")


def _cc(systems: list[tuple[str, str]], method: str, engines: tuple[str, ...] = CC_ENGINES,
        repeats: Optional[int] = 1, max_memory_mb: Optional[int] = None) -> list[Case]:
    if method == "df-ccsd":         # GPU4PySCF has no density-fitted CCSD
        engines = tuple(e for e in engines if not e.startswith("gpu4pyscf"))
    tag = f"mem{max_memory_mb}" if max_memory_mb else ""
    return [Case(s, b, method, e, frozen_core=True, repeats=repeats, tag=tag,
                 max_memory_mb=max_memory_mb)
            for s, b in systems for e in engines]


SUITES: dict[str, tuple[str, list[Case]]] = {
    "smoke": ("two tiny cases per method, to check the tooling",
              _mp2([("water", "cc-pvdz")], ("pyscf", "hyperqc-auto"))
              + _scf([("water", "def2-svp")], "df-rhf", engines=("pyscf", "hyperqc-auto"))),
    "mp2": ("frozen-core DF-MP2 energy on a converged DF-RHF reference, small to medium systems",
            _mp2([("water10", "cc-pvdz"), ("benzene", "cc-pvtz"), ("naphthalene", "cc-pvtz"),
                  ("coronene", "cc-pvdz"), ("anthracene", "cc-pvtz")])),
    "mp2-more": ("further DF-MP2 systems (same protocol as 'mp2')",
                 _mp2([("anthracene", "cc-pvdz"), ("vitamin_c", "cc-pvtz"),
                       ("alkane8", "cc-pvtz")])),
    "mp2-large": ("frozen-core DF-MP2, the largest systems this machine holds",
                  _mp2([("tetracene", "cc-pvtz"), ("water32", "cc-pvdz")],
                       ("pyscf@tuned", "gpu4pyscf", "gpu4pyscf-fp32", "hyperqc-auto",
                        "hyperqc-balanced"))),
    "mp2-memory": ("DF-MP2 with artificially small VRAM / RAM budgets (tiled and out-of-core "
                   "execution) against the unconstrained run",
                   [Case("anthracene", "cc-pvtz", "df-mp2", "hyperqc-auto", frozen_core=True),
                    Case("anthracene", "cc-pvtz", "df-mp2", "hyperqc-auto", frozen_core=True,
                         vram_limit_gb=0.5, tag="vram0.5"),
                    Case("anthracene", "cc-pvtz", "df-mp2", "hyperqc-auto", frozen_core=True,
                         vram_limit_gb=0.25, tag="vram0.25"),
                    Case("anthracene", "cc-pvtz", "df-mp2", "hyperqc-auto", frozen_core=True,
                         vram_limit_gb=0.25, ram_limit_gb=0.25, tag="vram0.25-ram0.25"),
                    Case("anthracene", "cc-pvtz", "df-mp2", "hyperqc-cpu", frozen_core=True,
                         ram_limit_gb=0.25, tag="ram0.25")]),
    "scf": ("density-fitted RHF and RKS/B3LYP from scratch (HyperQC delegates to GPU4PySCF "
            "above a measured size and otherwise runs PySCF)",
            _scf([("water", "def2-tzvpp"), ("water5", "def2-svp"), ("benzene", "def2-tzvpp"),
                  ("water10", "def2-tzvpp"), ("vitamin_c", "def2-tzvpp")], "df-rhf")
            + _scf([("water", "def2-tzvpp"), ("water5", "def2-svp"), ("benzene", "def2-tzvpp"),
                    ("vitamin_c", "def2-tzvpp")], "df-rks", xc="b3lyp")),
    # The two small systems get three warm runs and every engine.  One naphthalene run takes
    # minutes: one warm run, PySCF with AVX2 kernels with and without the single BLAS thread
    # (which of the two is faster depends on the size and on the kind of integrals).
    "cc": ("frozen-core closed-shell CCSD to PySCF's default convergence on a converged RHF "
           "reference: integral transformation plus iterations (HyperQC: particle-particle "
           "ladder, (ov|vv) terms and one (vo|ov) chain on the GPU, the other terms "
           "concurrently on the CPU)",
           _cc([("water", "cc-pvtz"), ("benzene", "cc-pvdz")], "ccsd",
               CC_ENGINES_SMALL, repeats=3)
           + _cc([("water", "cc-pvtz"), ("benzene", "cc-pvdz")], "df-ccsd",
                 CC_ENGINES_SMALL, repeats=3)
           + _cc([("naphthalene", "cc-pvdz")], "df-ccsd",
                 ("pyscf@stock", "pyscf", "pyscf@tuned", "hyperqc-auto", "hyperqc-balanced"))
           + _cc([("naphthalene", "cc-pvdz")], "ccsd",
                 ("pyscf", "pyscf@tuned", "hyperqc-auto", "hyperqc-balanced"))
           + _cc([("naphthalene", "cc-pvdz")], "ccsd", ("gpu4pyscf@stock", "gpu4pyscf"),
                 repeats=0)),
    # PySCF sizes the blocks of its CCSD terms from max_memory minus the resident set, and
    # HyperQC's GPU runtime is resident memory: the same case as in 'cc' with 1000 MB more.
    "cc-memory": ("conventional CCSD on naphthalene/cc-pVDZ with max_memory = 4000 MB instead "
                  "of the 3000 MB of the 'cc' suite (same protocol otherwise)",
                  _cc([("naphthalene", "cc-pvdz")], "ccsd",
                      ("pyscf", "pyscf@tuned", "hyperqc-auto", "hyperqc-balanced"),
                      max_memory_mb=4000)),
    # Between water/cc-pVTZ and benzene/cc-pVDZ of 'cc': few occupied orbitals with many
    # virtuals, and a small alkane.  This is where the routing thresholds of D-079 lie.
    "cc-small": ("frozen-core closed-shell CCSD and DF-CCSD on two small molecules (same "
                 "protocol as 'cc'; GPU4PySCF's CCSD is covered there)",
                 _cc([("water", "cc-pvqz"), ("alkane4", "cc-pvdz")], "ccsd",
                     ("pyscf", "pyscf@tuned", "hyperqc-auto"), repeats=3)
                 + _cc([("water", "cc-pvqz"), ("alkane4", "cc-pvdz")], "df-ccsd",
                       ("pyscf", "pyscf@tuned", "hyperqc-auto"), repeats=3)),
}


def _invalid_machine_state(path: str) -> Optional[tuple[str, str]]:
    """``(kind, reason)`` when the record at ``path`` was not measured in a normal machine
    state, otherwise ``None``.  ``kind`` is ``"suspend"``, ``"battery"`` or ``"host"``."""
    try:
        with open(path, encoding="utf-8") as fh:
            m = json.load(fh).get("machine") or {}
    except (OSError, ValueError):
        return None
    if not m.get("valid", True):
        if m.get("suspended_s", 0) > 1.0:
            return "suspend", f"the machine was suspended for {m['suspended_s']:.0f} s during the case"
        return "battery", "the machine ran on battery during the case"
    host = m.get("host_load") or {}
    if host.get("max_percent", 0.0) >= host.get("limit_percent", float("inf")):
        return "host", (f"other programs on the host used up to {host['max_percent']:.0f} % of "
                        f"the CPUs during the case ({host.get('busiest') or '?'})")
    return None


def _command(case: Case, out: str, repeats: int, max_memory_mb: int, suite: str) -> list[str]:
    engine, _, variant = case.engine.partition("@")
    if case.repeats is not None:
        repeats = case.repeats
    cmd = [sys.executable, os.path.join(HERE, "run_case.py"), "--system", case.system,
           "--basis", case.basis, "--method", case.method, "--engine", engine,
           "--repeats", str(repeats),
           "--max-memory-mb", str(case.max_memory_mb or max_memory_mb),
           "--label", suite, "--out", out,
           "--scf-cache", os.path.join(os.path.dirname(os.path.dirname(out)), "_scf_cache")]
    if variant:
        cmd += ["--variant", variant]
    if case.frozen_core:
        cmd.append("--frozen-core")
    if case.xc:
        cmd += ["--xc", case.xc]
    if case.vram_limit_gb:
        cmd += ["--vram-limit-gb", str(case.vram_limit_gb)]
    if case.ram_limit_gb:
        cmd += ["--ram-limit-gb", str(case.ram_limit_gb)]
    return cmd


def _environment(case: Case) -> dict[str, str]:
    env = dict(os.environ)
    variant = case.engine.partition("@")[2]
    if variant == "stock":
        env.pop("OPENBLAS_CORETYPE", None)
        env["HYPERQC_STOCK_BLAS"] = "1"
    elif variant == "tuned":
        env["OPENBLAS_NUM_THREADS"] = "1"
    elif variant:
        raise SystemExit(f"unknown environment variant {variant!r} in {case.engine!r}")
    return env


def _gpu_probe() -> Optional[dict[str, float]]:
    """GPU speed just before a case, measured in a process of its own (see machine_state)."""
    try:
        proc = subprocess.run([sys.executable, os.path.join(HERE, "machine_state.py"),
                               "--gpu-probe"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                              text=True, timeout=120)
        res = json.loads(proc.stdout.strip().splitlines()[-1]) if proc.stdout.strip() else None
        return res if isinstance(res, dict) else None
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None


def _add_to_machine_record(path: str, **fields: Any) -> None:
    try:
        with open(path, encoding="utf-8") as fh:
            rec = json.load(fh)
        rec.setdefault("machine", {}).update(fields)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(rec, fh, indent=1)
    except (OSError, ValueError):
        pass


def _already_done(path: str) -> bool:
    try:
        with open(path, encoding="utf-8") as fh:
            rec = json.load(fh)
    except (OSError, ValueError):
        return False
    return "error" not in rec and bool(rec.get("runs"))


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--suite", default=None)
    ap.add_argument("--list", action="store_true", help="print the suites and their cases")
    ap.add_argument("--only", default=None, help="regular expression on the case identifier")
    ap.add_argument("--repeats", type=int, default=3, help="warm repetitions per case")
    ap.add_argument("--max-memory-mb", type=int, default=3000, help="PySCF max_memory")
    ap.add_argument("--timeout", type=float, default=2400.0, help="seconds per case")
    ap.add_argument("--pause", type=float, default=3.0, help="idle seconds between cases")
    ap.add_argument("--out", default=None, help="directory for the per-case JSON records")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--allow-battery", action="store_true",
                    help="measure even on battery power (records are marked; by default the "
                         "suite waits for mains power and repeats a case that lost it)")
    ap.add_argument("--battery-timeout", type=float, default=90.0,
                    help="minutes to wait for mains power before giving up")
    ap.add_argument("--no-gpu-probe", action="store_true",
                    help="skip the GPU speed probe that precedes every case (about 2 s each)")
    ap.add_argument("--host-load", default=None, metavar="FILE",
                    help="samples of the CPU load that other programs put on the host, written "
                         "by scripts/host_load.ps1 on the Windows side of WSL2: wait before "
                         "every case until the host has been quiet, record the load with the "
                         "case and repeat a case during which it was not quiet")
    ap.add_argument("--host-load-limit", type=float, default=8.0, metavar="PERCENT",
                    help="share of the host's logical CPUs that other programs may use in any "
                         "sample (default 8)")
    ap.add_argument("--host-quiet-min", type=float, default=3.0, metavar="MIN",
                    help="minutes below the limit before a case starts (default 3)")
    ap.add_argument("--host-timeout", type=float, default=720.0, metavar="MIN",
                    help="minutes to wait for a quiet host before giving up (default 720)")
    ap.add_argument("--attempts", type=int, default=3,
                    help="measurements of a case before a disturbed record is kept and marked")
    args = ap.parse_args(argv)

    if args.list or not args.suite:
        for name, (text, cases) in SUITES.items():
            print(f"{name}: {text} ({len(cases)} cases)")
            if args.list and args.suite in (None, name):
                for c in cases:
                    print("   ", c.ident)
        return 0
    if args.suite not in SUITES:
        raise SystemExit(f"unknown suite {args.suite!r}; available: {', '.join(SUITES)}")
    cases = SUITES[args.suite][1]
    if args.only:
        rx = re.compile(args.only)
        cases = [c for c in cases if rx.search(c.ident)]
    out_dir = args.out or os.path.join(os.path.dirname(HERE), "reports", "raw", args.suite)
    os.makedirs(out_dir, exist_ok=True)

    log: list[dict[str, Any]] = []
    t_suite = time.time()
    for n, case in enumerate(cases, 1):
        out = os.path.join(out_dir, case.ident + ".json")
        head = f"[{n}/{len(cases)}] {case.ident}"
        if args.resume and _already_done(out):
            print(head, "-- done already", flush=True)
            continue
        print(head, flush=True)
        t0 = time.time()
        entry: dict[str, Any] = {"case": case.ident, "status": "ok"}
        for attempt in range(max(1, args.attempts)):
            if not args.allow_battery:
                try:
                    waited = machine_state.wait_for_ac(args.battery_timeout * 60.0,
                                                       log=lambda m: print(m, flush=True))
                except TimeoutError as exc:
                    raise SystemExit(f"{exc}; stopping (use --resume to continue later)")
                if waited:
                    entry["waited_for_mains_s"] = entry.get("waited_for_mains_s", 0.0) + waited
            if args.host_load:
                try:
                    waited = machine_state.wait_for_quiet_host(
                        args.host_load, args.host_load_limit, args.host_quiet_min * 60.0,
                        args.host_timeout * 60.0, log=lambda m: print(m, flush=True))
                except TimeoutError as exc:
                    raise SystemExit(f"{exc}; stopping (use --resume to continue later)")
                if waited:
                    entry["waited_for_quiet_host_s"] = (entry.get("waited_for_quiet_host_s", 0.0)
                                                        + waited)
            gpu = None if args.no_gpu_probe else _gpu_probe()
            t_case = time.time()
            try:
                proc = subprocess.run(_command(case, out, args.repeats, args.max_memory_mb,
                                               args.suite),
                                      env=_environment(case), timeout=args.timeout,
                                      stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                for line in proc.stdout.splitlines():
                    if line.startswith("["):
                        print("   ", line, flush=True)
                if proc.returncode != 0:
                    entry["status"] = f"exit {proc.returncode}"
                    entry["stderr_tail"] = proc.stderr[-2000:]
                    print("    FAILED:", proc.stderr.strip().splitlines()[-1:] or proc.returncode,
                          flush=True)
            except subprocess.TimeoutExpired:
                entry["status"] = "timeout"
                with open(out, "w", encoding="utf-8") as fh:
                    json.dump({"case": dataclasses.asdict(case),
                               "error": f"timeout after {args.timeout:.0f} s"}, fh, indent=1)
                print("    TIMEOUT", flush=True)
            if gpu is not None:
                _add_to_machine_record(out, gpu_probe_start=gpu)
            if args.host_load:
                host = machine_state.host_load_record(args.host_load, t_case, time.time(),
                                                      args.host_load_limit)
                if host is not None:
                    _add_to_machine_record(out, host_load=host)
            why = _invalid_machine_state(out)
            tolerated = (why is not None and why[0] in ("battery", "suspend")
                         and args.allow_battery)
            if why is None or tolerated or attempt == max(1, args.attempts) - 1:
                if why is not None:
                    entry["machine_state"] = why[1]
                    print(f"    NOTE: {why[1]}; record kept and marked", flush=True)
                break
            # the case lost mains power, slept or shared the machine: keep the evidence,
            # measure again
            os.replace(out, out[:-5] + f".discarded{attempt + 1}")
            entry.setdefault("discarded", []).append(why[1])
            print(f"    {why[1]}: record discarded, repeating the case", flush=True)
        entry["seconds"] = time.time() - t0
        log.append(entry)
        time.sleep(max(0.0, args.pause))
    summary = {"suite": args.suite, "description": SUITES[args.suite][0],
               "started": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(t_suite)),
               "seconds": time.time() - t_suite, "repeats": args.repeats,
               "max_memory_mb": args.max_memory_mb, "attempts": args.attempts,
               "host_load": ({"file": args.host_load, "limit_percent": args.host_load_limit,
                              "quiet_min": args.host_quiet_min} if args.host_load else None),
               "cases": log}
    with open(os.path.join(out_dir, "_suite.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=1)
    failed = [e for e in log if e["status"] != "ok"]
    print(f"{len(log) - len(failed)} ok, {len(failed)} failed, {time.time() - t_suite:.0f} s")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
