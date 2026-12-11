"""``hyperqc`` command-line interface.

    hyperqc doctor                 check the installation and point out performance traps
    hyperqc hardware [--write DIR] probe the machine (Markdown, or JSON with --json)
    hyperqc calibrate [--full]     measure the rates the scheduler works with
    hyperqc validate               compare HyperQC with PySCF on small molecules
    hyperqc benchmark              quick DF-MP2 timing: PySCF vs HyperQC (vs GPU4PySCF)
    hyperqc report DIR             tables and figures from benchmark records
    hyperqc compatibility          what is accelerated, delegated or left to PySCF

Every command exits with 0 on success and 1 when it found a problem, so the
commands can be used in scripts and CI.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Optional

__all__ = ["main"]

WATER_CLUSTER = """
O  0.000  0.000  0.117; H  0.000  0.757 -0.470; H  0.000 -0.757 -0.470
O  2.900  0.300  0.200; H  3.400  1.000 -0.250; H  3.350 -0.520  0.050
O  1.300  2.600 -0.300; H  1.900  2.000  0.200; H  0.500  2.100 -0.500
O -2.400  1.500  0.600; H -1.600  1.000  0.400; H -2.300  2.300  0.100
"""


def _gib(n: Any) -> str:
    return f"{(n or 0) / 2**30:.2f} GiB"


# ------------------------------------------------------------------- doctor
def cmd_doctor(args: argparse.Namespace) -> int:
    from . import __version__
    from .hardware import topology
    from .hardware.capabilities import capabilities
    from .hardware.discovery import detect

    problems: list[str] = []
    hints: list[str] = []
    prof = detect()
    caps = capabilities()
    pk = prof.software.packages
    print(f"HyperQC {__version__}  |  Python {prof.software.python_version}  |  "
          f"{prof.os_name}{' (WSL2)' if prof.is_wsl else ''}")
    print(f"CPU   {prof.cpu.model}: {prof.cpu.physical_cores} cores / "
          f"{prof.cpu.logical_cores} threads; compute threads used: {caps.cpu_threads}")
    print(f"RAM   {_gib(prof.memory.total_bytes)} total, budget {_gib(caps.ram_budget_bytes)}")
    def version_of(name: str) -> Optional[str]:
        # wheels carry the CUDA version in their name (cupy-cuda12x, ...)
        return next((v for k, v in pk.items() if v and (k == name or k.startswith(name + "-cuda"))),
                    None)

    for name in ("numpy", "scipy", "pyscf", "cupy", "gpu4pyscf"):
        print(f"      {name:10s} {version_of(name) or 'not installed'}")
    if not pk.get("pyscf"):
        problems.append("PySCF is not installed: nothing can run.")
    if caps.has_cuda:
        print(f"GPU   {caps.gpu_name}: {_gib(caps.vram_total_bytes)} total, budget "
              f"{_gib(caps.vram_budget_bytes)}; cuTENSOR {'yes' if caps.has_cutensor else 'no'}; "
              f"GPU4PySCF {'yes' if caps.has_gpu4pyscf else 'no'}")
        if not caps.has_cutensor:
            hints.append("cuTENSOR is not available: contractions that are not a single GEMM "
                         "fall back to CuPy's slower einsum (pip install cutensor-cu12).")
        if not caps.has_gpu4pyscf:
            hints.append("GPU4PySCF is not installed: SCF stays on the CPU "
                         "(pip install gpu4pyscf-cuda12x; Linux only).")
    elif prof.gpus:
        problems.append("An NVIDIA GPU is visible but CuPy cannot use it; HyperQC runs CPU-only. "
                        "Install the cuda extra: pip install 'hyperqc[cuda]'.")
    else:
        print("GPU   none detected: CPU-only operation")
    try:
        from importlib import metadata

        if metadata.version("gpu4pyscf-libxc-cuda12x") == "0.9.0":
            problems.append("gpu4pyscf-libxc-cuda12x 0.9.0 crashed with a segmentation fault on "
                            "hybrid functionals on the reference machine; install 0.8.1.")
    except Exception:  # noqa: BLE001 - not installed
        pass
    for note in prof.probe_notes:
        if "Error" in note or "Exception" in note:
            problems.append(f"hardware probe failed: {note}")

    # ---- thread pools
    try:
        import numpy as np

        np.ones((2, 2)) @ np.ones((2, 2))
        import pyscf.lib  # noqa: F401
    except Exception:  # noqa: BLE001
        pass
    pools = topology.blas_thread_state()
    print("Thread pools")
    for lib in pools:
        print(f"      {lib['user_api']:7s} {str(lib['internal_api']):9s} threads={lib['num_threads']}"
              f"  kernel={lib.get('architecture')}  {os.path.basename(lib.get('filepath') or '')}")
    warn = topology.pyscf_blas_kernel_warning()
    if warn:
        problems.append(warn)
    blas_threads = [lib["num_threads"] for lib in pools if lib["user_api"] == "blas"
                    and lib.get("threading_layer") != "openmp" and "/pyscf/" not in
                    (lib.get("filepath") or "").replace("\\", "/")]
    if any(n > 1 for n in blas_threads) and any(lib["user_api"] == "openmp" for lib in pools):
        hints.append("NumPy/SciPy BLAS pools and PySCF's OpenMP pool are both multi-threaded. "
                     "Stock PySCF SCF then loses a factor of 1.3 to 9 on the reference machine; "
                     "hyperqc.accelerate() applies a thread budget, or set "
                     "OPENBLAS_NUM_THREADS=1 for plain PySCF runs.")

    # ---- calibration
    from .hardware.calibration import calibration_path

    path = calibration_path()
    if os.path.isfile(path):
        age = (time.time() - os.path.getmtime(path)) / 86400
        print(f"Calibration: {path} ({age:.0f} days old)")
        if age > 90:
            hints.append("The calibration is more than 90 days old: run `hyperqc calibrate`.")
    else:
        print("Calibration: none yet (a quick one runs on first use; `hyperqc calibrate --full` "
              "is more accurate)")
    for h in hints:
        print(f"hint: {h}")
    for p in problems:
        print(f"PROBLEM: {p}")
    print("OK" if not problems else f"{len(problems)} problem(s) found")
    return 1 if problems else 0


# ----------------------------------------------------------------- hardware
def cmd_hardware(args: argparse.Namespace) -> int:
    from .hardware.discovery import detect

    prof = detect(refresh=True, full=True)
    if args.write:
        os.makedirs(args.write, exist_ok=True)
        base = os.path.join(args.write, f"hardware_profile{('_' + args.tag) if args.tag else ''}")
        with open(base + ".json", "w", encoding="utf-8", newline="\n") as fh:
            fh.write(prof.to_json())
        with open(base + ".md", "w", encoding="utf-8", newline="\n") as fh:
            fh.write(prof.to_markdown())
        print(f"wrote {base}.json and {base}.md")
    else:
        print(prof.to_json() if args.json else prof.to_markdown())
    return 0


# ---------------------------------------------------------------- calibrate
def cmd_calibrate(args: argparse.Namespace) -> int:
    from .hardware.calibration import calibration_path, run_calibration

    cal = run_calibration(quick=not args.full, save=True, verbose=not args.json)
    if args.json:
        print(json.dumps(cal.to_dict(), indent=1))
    else:
        for key, value in cal.summary().items():
            print(f"{key:36s} {value}")
        print(f"saved to {calibration_path()}")
    if args.write:
        with open(args.write, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(cal.to_dict(), fh, indent=1)
    return 0


# ----------------------------------------------------------------- validate
def _validation_cases() -> list[tuple[str, Any]]:
    from pyscf import gto

    return [("water dimer / cc-pVDZ", gto.M(atom=WATER_CLUSTER.strip().split("\n")[0] + ";"
                                            + WATER_CLUSTER.strip().split("\n")[1],
                                            basis="cc-pvdz", verbose=0)),
            ("(H2O)4 / cc-pVDZ", gto.M(atom=WATER_CLUSTER, basis="cc-pvdz", verbose=0))]


def cmd_validate(args: argparse.Namespace) -> int:
    import warnings

    import numpy as np
    from pyscf import scf
    from pyscf.mp import dfmp2

    import hyperqc
    from hyperqc.hardware.capabilities import capabilities

    hyperqc.configure(tuning={"mp2_upstream_below_s": 0.0, "mp2_fp32_min_seconds": 0.0,
                              "ccsd_upstream_below_s": 0.0})
    caps = capabilities()
    devices = ["cpu"] + (["cuda", "hybrid"] if caps.has_cuda else [])
    failures = 0
    rows = []

    def check(label: str, got: float, ref: float, tol: float) -> None:
        nonlocal failures
        ok = abs(got - ref) <= tol
        failures += 0 if ok else 1
        rows.append((label, got - ref, tol, ok))

    # tensor backend
    be = hyperqc.get_backend()
    rng = np.random.default_rng(7)
    a, b = rng.standard_normal((120, 90)), rng.standard_normal((90, 70))
    t3, t4 = rng.standard_normal((12, 9, 14)), rng.standard_normal((14, 9, 11))
    for dev in devices:
        check(f"einsum ij,jk->ik [{dev}]",
              float(np.abs(be.einsum("ij,jk->ik", a, b, device=dev) - a @ b).max()), 0.0, 1e-10)
        ref = np.einsum("iaP,Pab->ib", t3, t4)
        check(f"einsum iaP,Pab->ib [{dev}]",
              float(np.abs(be.einsum("iaP,Pab->ib", t3, t4, device=dev) - ref).max()), 0.0, 1e-10)

    for name, mol in _validation_cases():
        mf = scf.RHF(mol).density_fit().run(conv_tol=1e-11)
        ref = dfmp2.DFMP2(mf)
        ref.kernel(with_t2=False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for dev in devices:
                pt = hyperqc.accelerate(dfmp2.DFMP2(mf), device=dev, precision="strict")
                pt.kernel(with_t2=False)
                check(f"DF-MP2 {name} [{dev}, strict]", pt.e_corr, ref.e_corr, 1e-9)
            if caps.has_cuda:
                pt = hyperqc.accelerate(dfmp2.DFMP2(mf), device="cuda", precision="balanced")
                pt.kernel(with_t2=False)
                check(f"DF-MP2 {name} [cuda, balanced]", pt.e_corr, ref.e_corr, 1e-6)
            sm = hyperqc.accelerate(scf.RHF(mol).density_fit(), device="auto")
            sm.conv_tol = 1e-11
            sm.kernel()
            check(f"DF-RHF {name} [auto: {sm.hyperqc_info.get('engine')}]", sm.e_tot, mf.e_tot, 1e-7)
            if caps.has_gpu4pyscf:
                sm = hyperqc.accelerate(scf.RHF(mol).density_fit(), device="cuda")
                sm.conv_tol = 1e-11
                sm.kernel()
                check(f"DF-RHF {name} [cuda: {sm.hyperqc_info.get('engine')}]",
                      sm.e_tot, mf.e_tot, 1e-7)
    # coupled cluster: the GPU ladder against PySCF (smallest validation molecule)
    from pyscf import cc

    name, mol = _validation_cases()[0]
    for kind in ("CCSD", "DF-CCSD"):
        mf = (scf.RHF(mol).density_fit() if kind.startswith("DF") else scf.RHF(mol)).run(
            conv_tol=1e-11)
        ref = cc.CCSD(mf, frozen=2)
        ref.conv_tol, ref.conv_tol_normt = 1e-9, 1e-7
        ref.kernel()
        modes = [("cpu", "strict")] + ([("cuda", "strict"), ("cuda", "balanced")]
                                       if caps.has_cuda else [])
        for dev, prec in modes:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                my = hyperqc.accelerate(cc.CCSD(mf, frozen=2), device=dev, precision=prec)
                my.conv_tol, my.conv_tol_normt = 1e-9, 1e-7
                my.kernel()
            check(f"{kind} {name} [{dev}, {prec}]", my.e_corr, ref.e_corr, 1e-8)
    width = max(len(r[0]) for r in rows)
    for label, diff, tol, ok in rows:
        print(f"{label:{width}s}  deviation {diff:+.2e}  tolerance {tol:.0e}  "
              f"{'ok' if ok else 'FAILED'}")
    if not caps.has_cuda:
        print("no usable GPU: GPU and hybrid paths were NOT validated")
    print("all checks passed" if not failures else f"{failures} check(s) FAILED")
    return 1 if failures else 0


# ---------------------------------------------------------------- benchmark
def cmd_benchmark(args: argparse.Namespace) -> int:
    """A quick, in-process comparison.  The rigorous suite (one process per
    engine, cold and warm runs, GPU4PySCF, reports) is ``benchmarks/run_suite.py``
    in the source repository."""
    import statistics
    import warnings

    from pyscf import df, gto, scf
    from pyscf.mp import dfmp2

    import hyperqc
    from hyperqc.hardware.capabilities import capabilities

    atoms = WATER_CLUSTER if args.atom is None else args.atom
    mol = gto.M(atom=atoms, basis=args.basis, verbose=0)
    ri = args.auxbasis or (args.basis + "-ri")
    print(f"DF-MP2, {mol.natm} atoms, {mol.nao_nr()} basis functions, basis {args.basis}, "
          f"RI basis {ri}; {args.repeats} warm runs each")
    mf = scf.RHF(mol).density_fit().run(conv_tol=1e-10)
    mf.with_df._cderi = None
    caps = capabilities()
    engines: list[tuple[str, Any]] = [("PySCF", None), ("HyperQC cpu", ("cpu", "strict"))]
    if caps.has_cuda:
        engines += [("HyperQC auto", ("auto", "strict")), ("HyperQC balanced", ("auto", "balanced"))]
    results = []
    e_ref = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name, mode in engines:
            times = []
            for k in range(args.repeats + 1):
                pt = dfmp2.DFMP2(mf)
                pt.with_df = df.DF(mol, auxbasis=ri)
                if mode is not None:
                    pt = hyperqc.accelerate(pt, device=mode[0], precision=mode[1])
                t0 = time.perf_counter()
                pt.kernel(with_t2=False)
                times.append(time.perf_counter() - t0)
            e_ref = pt.e_corr if e_ref is None else e_ref
            warm = times[1:] or times
            results.append((name, times[0], statistics.median(warm), min(warm), max(warm),
                            pt.e_corr - e_ref, getattr(pt, "hyperqc_info", {}).get("route", "")))
    base = results[0][2]
    print(f"{'engine':18s} {'first':>8s} {'median':>8s} {'min':>8s} {'max':>8s} {'vs PySCF':>9s} "
          f"{'dE (Eh)':>10s}")
    for name, cold, med, lo, hi, de, route in results:
        note = "  (handed to PySCF: small problem)" if route == "pyscf" else ""
        print(f"{name:18s} {cold:8.3f} {med:8.3f} {lo:8.3f} {hi:8.3f} {base / med:8.2f}x "
              f"{de:+10.1e}{note}")
    print("In-process timings on a possibly busy machine: indicative only. PySCF here runs with "
          "the thread settings of this process.")
    return 0


# ------------------------------------------------------------------- report
def cmd_report(args: argparse.Namespace) -> int:
    here = os.path.dirname(os.path.abspath(__file__))
    script = os.path.join(os.path.dirname(os.path.dirname(here)), "benchmarks", "report.py")
    if not os.path.isfile(script):
        print("`hyperqc report` needs the source repository (benchmarks/report.py is not part "
              "of the installed package).", file=sys.stderr)
        return 1
    import runpy

    argv = [script, args.directory] + (["--name", args.name] if args.name else []) \
        + (["--out", args.out] if args.out else []) + (["--no-figures"] if args.no_figures else [])
    old = sys.argv
    sys.argv = argv
    try:
        runpy.run_path(script, run_name="__main__")
    except SystemExit as exc:
        if isinstance(exc.code, str):          # an error message, not an exit status
            print(exc.code, file=sys.stderr)
            return 1
        return int(exc.code or 0)
    finally:
        sys.argv = old
    return 0


# ------------------------------------------------------------ compatibility
def cmd_compatibility(args: argparse.Namespace) -> int:
    from . import compatibility

    if args.write:
        for path in compatibility.write_files():
            print(f"wrote {path}")
        return 0
    print(compatibility.to_json() if args.json else compatibility.to_markdown())
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="hyperqc", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("doctor", help="check the installation").set_defaults(fn=cmd_doctor)
    p = sub.add_parser("hardware", help="probe the machine")
    p.add_argument("--json", action="store_true")
    p.add_argument("--write", metavar="DIR", help="write hardware_profile.{json,md} into DIR")
    p.add_argument("--tag", default="", help="suffix for the written file names")
    p.set_defaults(fn=cmd_hardware)
    p = sub.add_parser("calibrate", help="measure device rates for the scheduler")
    p.add_argument("--full", action="store_true", help="longer, more accurate measurement")
    p.add_argument("--json", action="store_true")
    p.add_argument("--write", metavar="FILE", help="also write the calibration to FILE")
    p.set_defaults(fn=cmd_calibrate)
    sub.add_parser("validate", help="compare with PySCF on small molecules").set_defaults(
        fn=cmd_validate)
    p = sub.add_parser("benchmark", help="quick DF-MP2 timing against PySCF")
    p.add_argument("--atom", default=None, help="PySCF atom string (default: a water tetramer)")
    p.add_argument("--basis", default="cc-pvtz")
    p.add_argument("--auxbasis", default=None)
    p.add_argument("--repeats", type=int, default=3)
    p.set_defaults(fn=cmd_benchmark)
    p = sub.add_parser("report", help="tables and figures from benchmark records")
    p.add_argument("directory")
    p.add_argument("--name", default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--no-figures", action="store_true")
    p.set_defaults(fn=cmd_report)
    p = sub.add_parser("compatibility", help="print the compatibility matrix")
    p.add_argument("--json", action="store_true")
    p.add_argument("--write", action="store_true",
                   help="regenerate compatibility.json and COMPATIBILITY.md")
    p.set_defaults(fn=cmd_compatibility)
    args = ap.parse_args(argv)
    return int(args.fn(args))


if __name__ == "__main__":
    raise SystemExit(main())
