"""Run ONE benchmark case in this process and write a JSON record.

A case = system x basis x method x engine.  One process per case keeps the
engines from contaminating each other (GPU4PySCF replaces CuPy's allocator on
import; BLAS kernels are selected from the environment at library load).

Engines
-------
pyscf              stock PySCF on the CPU (BLAS kernel: whatever the environment selects)
gpu4pyscf          GPU4PySCF, defaults (float64), with cuTENSOR made loadable (see below)
gpu4pyscf-fp32     GPU4PySCF DF-MP2 with fp_type='FP32', likewise
hyperqc-cpu        HyperQC, device="cpu",    precision="strict"
hyperqc-cuda       HyperQC, device="cuda",   precision="strict"
hyperqc-hybrid     HyperQC, device="hybrid", precision="strict"
hyperqc-auto       HyperQC, device="auto",   precision="strict"
hyperqc-balanced   HyperQC, device="auto",   precision="balanced"
hyperqc-fast       HyperQC, device="auto",   precision="experimental_fast"
(--vram-limit-gb / --ram-limit-gb turn any hyperqc engine into a tiled / out-of-core run)

Methods
-------
df-rhf     density-fitted RHF, timed from scratch (same JK fitting basis in every engine)
df-rks     density-fitted RKS (--xc, default b3lyp)
df-mp2     density-fitted MP2 on a converged reference; ONLY the MP2 step is
           timed (integral build + energy), the same RI basis in every engine,
           no amplitudes kept (with_t2=False)

cuTENSOR: with the pip wheels (CuPy 14, cutensor-cu12) ``import cupyx.cutensor``
fails in a plain process because the loader does not find the cuTENSOR
libraries, and GPU4PySCF then contracts with ``cupy.einsum`` (it prints a
one-line warning).  HyperQC pre-loads the libraries in its own processes, so a
GPU4PySCF process gets the same pre-load here: the baseline is GPU4PySCF in
its best working configuration.  ``--variant stock`` leaves the
installation as it is.  Which contraction backend GPU4PySCF ended up with is
stored with every record (``gpu4pyscf_contraction``).

Protocol: run 0 is the cold run (library loading, CUDA context, kernel
compilation); it is reported separately.  The following ``--repeats`` runs
are warm; their median / min / max / standard deviation are reported.  Every
run builds a fresh method object, so nothing is cached between repeats.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import time
import traceback
from typing import Any, Callable, Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ENGINES = ("pyscf", "gpu4pyscf", "gpu4pyscf-fp32", "hyperqc-cpu", "hyperqc-cuda",
           "hyperqc-hybrid", "hyperqc-auto", "hyperqc-balanced", "hyperqc-fast")
METHODS = ("df-rhf", "df-rks", "df-mp2", "ccsd", "df-ccsd")
HQ = {"hyperqc-cpu": ("cpu", "strict"), "hyperqc-cuda": ("cuda", "strict"),
      "hyperqc-hybrid": ("hybrid", "strict"), "hyperqc-auto": ("auto", "strict"),
      "hyperqc-balanced": ("auto", "balanced"), "hyperqc-fast": ("auto", "experimental_fast")}


def _ri_basis(basis: str) -> str:
    b = basis.lower().replace("_", "-")
    known = {"def2-svp": "def2-svp-ri", "def2-tzvp": "def2-tzvp-ri", "def2-tzvpp": "def2-tzvpp-ri",
             "def2-qzvp": "def2-qzvp-ri", "def2-qzvpp": "def2-qzvpp-ri",
             "cc-pvdz": "cc-pvdz-ri", "cc-pvtz": "cc-pvtz-ri", "cc-pvqz": "cc-pvqz-ri",
             "aug-cc-pvdz": "aug-cc-pvdz-ri", "aug-cc-pvtz": "aug-cc-pvtz-ri"}
    if b not in known:
        raise SystemExit(f"no RI fitting basis known for {basis!r}; pass --auxbasis")
    return known[b]


def _gpu_sync() -> None:
    try:
        import cupy as cp

        cp.cuda.Stream.null.synchronize()
    except Exception:  # noqa: BLE001
        pass


def _versions() -> dict[str, Any]:
    # distribution metadata only: importing gpu4pyscf here would install its
    # CuPy allocator in every engine's process
    from importlib import metadata

    out: dict[str, Any] = {"python": platform.python_version(), "platform": platform.platform()}
    for dist in ("numpy", "scipy", "pyscf", "cupy-cuda12x", "gpu4pyscf-cuda12x", "cutensor-cu12",
                 "hyperqc"):
        try:
            out[dist] = metadata.version(dist)
        except metadata.PackageNotFoundError:
            out[dist] = None
    return out


def _prepare_gpu4pyscf(variant: Optional[str]) -> dict[str, Any]:
    """Make cuTENSOR loadable before GPU4PySCF is imported (not for the ``stock`` variant).

    The same ``dlopen`` HyperQC performs in its own processes; without it
    GPU4PySCF falls back to ``cupy.einsum`` on this pip-installed CUDA stack.
    """
    if variant == "stock":
        return {"cutensor_preload": None}
    from hyperqc._cuda_env import ensure_cuda_libraries

    return {"cutensor_preload": ensure_cuda_libraries()}


def _gpu4pyscf_contraction() -> Optional[str]:
    """Contraction backend GPU4PySCF chose in this process, ``None`` if it was not imported."""
    mod = sys.modules.get("gpu4pyscf.lib.cutensor")
    if mod is None:
        return None
    # GPU4PySCF sets ``contract_engine`` only when it does NOT use cuTENSOR
    # (cuTENSOR not importable, or the CONTRACT_ENGINE environment variable)
    engine = getattr(mod, "contract_engine", None)
    if engine is None:
        return "cutensor" if getattr(mod, "cutensor", None) is not None else "unknown"
    return "cupy.einsum" if engine == "cupy" else str(engine)


def _git_commit() -> Optional[str]:
    """Commit the working tree is based on (read from .git; no git executable needed)."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        with open(os.path.join(root, ".git", "HEAD"), encoding="utf-8") as fh:
            head = fh.read().strip()
        if head.startswith("ref:"):
            with open(os.path.join(root, ".git", *head[4:].strip().split("/")),
                      encoding="utf-8") as fh:
                head = fh.read().strip()
        return head[:12]
    except OSError:
        return None


def _reference_scf(mf: Any, mol: Any, kind: str, args: argparse.Namespace) -> dict[str, Any]:
    """Converge the reference SCF, or load it from the cache.

    Every engine of a case then starts from bit-identical orbitals, and a
    suite does not spend most of its time repeating the same (untimed) SCF.
    The key contains a hash of geometry and basis, so a changed molecule
    never meets a stale file."""
    import hashlib

    import numpy as np
    from pyscf.lib import chkfile

    t0 = time.perf_counter()
    path = None
    if args.scf_cache:
        tag = hashlib.sha1(np.ascontiguousarray(mol.atom_coords()).tobytes()
                           + repr(sorted(mol._basis.keys())).encode()
                           + str(mol.nao_nr()).encode()).hexdigest()[:12]
        path = os.path.join(args.scf_cache, f"{args.system}__{args.basis}__{kind}__{tag}.chk")
        if os.path.exists(path):
            try:
                data = chkfile.load(path, "scf")
            except Exception:  # noqa: BLE001 - unreadable cache: recompute
                data = None
            if data and data.get("mo_coeff") is not None:
                mf.e_tot = float(data["e_tot"])
                mf.mo_energy, mf.mo_occ, mf.mo_coeff = (data["mo_energy"], data["mo_occ"],
                                                        data["mo_coeff"])
                mf.converged = True
                return {"e_tot": mf.e_tot, "converged": True, "cached": True,
                        "seconds": time.perf_counter() - t0}
    mf.conv_tol = 1e-10
    mf.kernel()
    if not mf.converged:
        raise SystemExit("reference SCF did not converge")
    if path:
        os.makedirs(args.scf_cache, exist_ok=True)
        chkfile.save(path, "scf", {"e_tot": mf.e_tot, "mo_energy": mf.mo_energy,
                                   "mo_occ": mf.mo_occ, "mo_coeff": mf.mo_coeff})
    return {"e_tot": float(mf.e_tot), "converged": True, "cached": False,
            "seconds": time.perf_counter() - t0}


def build_case(args: argparse.Namespace) -> tuple[Callable[[], dict[str, Any]], dict[str, Any]]:
    """Return ``(run_once, meta)``; ``run_once`` performs one timed execution."""
    import numpy as np
    from pyscf import df, lib, scf
    from pyscf.mp import dfmp2

    import molecules

    mol = molecules.build(args.system, args.basis, max_memory=args.max_memory_mb)
    nocc = mol.nelectron // 2
    meta: dict[str, Any] = {"natm": mol.natm, "nelectron": mol.nelectron, "nao": mol.nao_nr(),
                            "nocc": nocc, "nvir": mol.nao_nr() - nocc, "spin": mol.spin,
                            "omp_threads": lib.num_threads()}
    engine = args.engine
    hq = HQ.get(engine)
    if hq is not None:
        import hyperqc

        limits: dict[str, Any] = {}
        if args.vram_limit_gb:
            limits["vram_limit_gb"] = args.vram_limit_gb
        if args.ram_limit_gb:
            limits["ram_limit_gb"] = args.ram_limit_gb
        hyperqc.configure(warn_on_fallback=True, **limits)

    # ------------------------------------------------------------------ SCF
    if args.method in ("df-rhf", "df-rks"):
        jk = args.auxbasis or "def2-universal-jkfit"
        meta["auxbasis"] = jk

        def make_cpu() -> Any:
            if args.method == "df-rks":
                from pyscf import dft

                mf = dft.RKS(mol, xc=args.xc).density_fit(auxbasis=jk)
                mf.grids.level = 3
            else:
                mf = scf.RHF(mol).density_fit(auxbasis=jk)
            mf.conv_tol = 1e-9
            mf.max_cycle = 100
            return mf

        def run_once() -> dict[str, Any]:
            t0 = time.perf_counter()
            if engine == "pyscf":
                mf = make_cpu()
                e = mf.kernel()
                extra: dict[str, Any] = {}
            elif engine == "gpu4pyscf":
                mf = make_cpu().to_gpu()
                e = float(mf.kernel())
                _gpu_sync()
                extra = {}
            elif hq is not None:
                import hyperqc

                mf = hyperqc.accelerate(make_cpu(), device=hq[0], precision=hq[1])
                e = mf.kernel()
                extra = {"hyperqc_info": mf.hyperqc_info}
            else:
                raise SystemExit(f"engine {engine} does not apply to {args.method}")
            wall = time.perf_counter() - t0
            return {"wall_s": wall, "energy": float(e), "converged": bool(mf.converged),
                    "cycles": int(getattr(mf, "cycles", -1) or -1), **extra}
        return run_once, meta

    # ------------------------------------------------------------------ CCSD
    if args.method in ("ccsd", "df-ccsd"):
        return _build_cc_case(args, mol, meta, hq), meta

    # ------------------------------------------------------------------ MP2
    ri = args.auxbasis or _ri_basis(args.basis)
    meta["auxbasis"] = ri
    auxmol = df.addons.make_auxmol(mol, ri)
    meta["naux"] = auxmol.nao_nr()
    frozen = None
    if args.frozen_core:
        from pyscf.data import elements

        frozen = elements.chemcore(mol)
        meta["frozen"] = frozen
        meta["nocc_active"] = nocc - frozen
    # reference: converged DF-RHF on the CPU, identical for every engine, not timed
    mf = scf.RHF(mol).density_fit(auxbasis="def2-universal-jkfit")
    meta["reference"] = {"method": "DF-RHF/def2-universal-jkfit (PySCF CPU)",
                         **_reference_scf(mf, mol, "df-rhf", args)}
    mf.with_df._cderi = None        # free the JK tensor: the MP2 step must not benefit from it
    gmf = None
    e_ref = float(mf.e_tot)
    if engine.startswith("gpu4pyscf"):
        gmf = mf.to_gpu()
        meta["notes"] = ["GPU4PySCF: get_e_hf() replaced by the reference SCF energy so that "
                         "its kernel() does not re-evaluate Hartree-Fock inside the timed region"]

    def run_once() -> dict[str, Any]:
        extra: dict[str, Any] = {}
        t0 = time.perf_counter()
        if engine == "pyscf":
            pt = dfmp2.DFMP2(mf, frozen=frozen)
            pt.with_df = df.DF(mol, auxbasis=ri)
            pt.kernel(with_t2=False)
        elif engine.startswith("gpu4pyscf"):
            from gpu4pyscf.mp import dfmp2 as gdfmp2

            pt = gdfmp2.DFMP2(gmf, frozen=frozen, auxbasis=ri)
            if engine.endswith("fp32"):
                pt.fp_type = "FP32"
            # GPU4PySCF's kernel() re-evaluates the Hartree-Fock energy, which
            # here means rebuilding the JK fitting tensor that was dropped
            # above (seconds).  PySCF and HyperQC reuse the converged SCF
            # energy, so GPU4PySCF is given the same shortcut: only the
            # correlation step is timed for every engine.
            pt.get_e_hf = lambda *a, **k: e_ref
            pt.kernel()
            _gpu_sync()
        else:
            import hyperqc

            pt = dfmp2.DFMP2(mf, frozen=frozen)
            pt.with_df = df.DF(mol, auxbasis=ri)
            pt = hyperqc.accelerate(pt, device=hq[0], precision=hq[1])
            pt.kernel(with_t2=False)
            extra = {"hyperqc_info": pt.hyperqc_info}
        wall = time.perf_counter() - t0
        return {"wall_s": wall, "energy": float(pt.e_tot), "e_corr": float(pt.e_corr),
                "e_corr_ss": float(pt.e_corr_ss), "e_corr_os": float(pt.e_corr_os), **extra}
    return run_once, meta


def _build_cc_case(args: argparse.Namespace, mol: Any, meta: dict[str, Any],
                   hq: Optional[tuple[str, str]]) -> Callable[[], dict[str, Any]]:
    """Closed-shell CCSD from a converged reference SCF.  The timed region is
    the whole coupled-cluster step: integral transformation plus iterations to
    PySCF's default convergence thresholds (the same for every engine)."""
    from pyscf import df, scf
    from pyscf.cc import ccsd, dfccsd
    from pyscf.data import elements

    engine = args.engine
    use_df = args.method == "df-ccsd"
    frozen = elements.chemcore(mol) if args.frozen_core else None
    nocc = mol.nelectron // 2 - (frozen or 0)
    meta.update(frozen=frozen, nocc_active=nocc, nvir=mol.nao_nr() - mol.nelectron // 2)
    if use_df:
        ri = args.auxbasis or _ri_basis(args.basis)
        meta["auxbasis"] = ri
        meta["naux"] = df.addons.make_auxmol(mol, ri).nao_nr()
        mf = scf.RHF(mol).density_fit(auxbasis="def2-universal-jkfit")
        meta["reference"] = {"method": "DF-RHF/def2-universal-jkfit (PySCF CPU)",
                             **_reference_scf(mf, mol, "df-rhf", args)}
    else:
        mf = scf.RHF(mol)
        meta["reference"] = {"method": "RHF, exact integrals (PySCF CPU)",
                             **_reference_scf(mf, mol, "rhf", args)}
        # Same in-memory state for every engine, whether the orbitals were just
        # converged or came from the cache.  PySCF keeps the AO integrals after an
        # SCF when they fit in max_memory, and its CCSD (which HyperQC inherits)
        # then transforms them in core -- so reproduce exactly that decision
        # here.  GPU4PySCF does not use host integrals.
        import gc

        mf._eri = None
        gc.collect()
        if not engine.startswith("gpu4pyscf") and mf._is_mem_enough():
            mf._eri = mol.intor("int2e", aosym="s8")
        meta["reference"]["ao_integrals_in_memory"] = mf._eri is not None
    if use_df:
        mf.with_df._cderi = None    # the CC step must not benefit from the JK tensor
    e_ref = float(mf.e_tot)
    gmf = None
    if engine.startswith("gpu4pyscf"):
        if use_df or engine != "gpu4pyscf":
            raise SystemExit(f"engine {engine} does not apply to {args.method} "
                             "(GPU4PySCF has no density-fitted CCSD)")
        gmf = mf.to_gpu()
        meta["notes"] = ["GPU4PySCF: get_e_hf() replaced by the reference SCF energy"]

    def make_cpu() -> Any:
        if use_df:
            mycc = dfccsd.RCCSD(mf, frozen=frozen)
            mycc.with_df = df.DF(mol, auxbasis=ri)
        else:
            mycc = ccsd.CCSD(mf, frozen=frozen)
        return mycc

    def run_once() -> dict[str, Any]:
        extra: dict[str, Any] = {}
        t0 = time.perf_counter()
        if engine == "pyscf":
            mycc = make_cpu()
            mycc.kernel()
        elif engine == "gpu4pyscf":
            from gpu4pyscf.cc import ccsd_incore

            mycc = ccsd_incore.CCSD(gmf, frozen=frozen)
            mycc.get_e_hf = lambda *a, **k: e_ref
            mycc.kernel()
            _gpu_sync()
        elif hq is not None:
            import hyperqc

            mycc = hyperqc.accelerate(make_cpu(), device=hq[0], precision=hq[1])
            mycc.kernel()
            extra = {"hyperqc_info": mycc.hyperqc_info}
        else:
            raise SystemExit(f"engine {engine} does not apply to {args.method}")
        wall = time.perf_counter() - t0
        e_corr = float(mycc.e_corr)
        return {"wall_s": wall, "energy": e_ref + e_corr, "e_corr": e_corr,
                "converged": bool(mycc.converged),
                "cycles": int(getattr(mycc, "cycles", -1) or -1), **extra}
    return run_once


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--system", required=True)
    ap.add_argument("--basis", required=True)
    ap.add_argument("--method", required=True, choices=METHODS)
    ap.add_argument("--engine", required=True, choices=ENGINES)
    ap.add_argument("--auxbasis", default=None)
    ap.add_argument("--xc", default="b3lyp")
    ap.add_argument("--frozen-core", action="store_true")
    ap.add_argument("--repeats", type=int, default=3, help="warm repetitions after the cold run")
    ap.add_argument("--max-memory-mb", type=int, default=3000)
    ap.add_argument("--vram-limit-gb", type=float, default=None)
    ap.add_argument("--ram-limit-gb", type=float, default=None)
    ap.add_argument("--label", default=None, help="free-form tag stored with the record")
    ap.add_argument("--variant", default=None,
                    help="name of the environment variant this process was started in "
                         "(set by run_suite.py; stored with the record)")
    ap.add_argument("--scf-cache", default=None,
                    help="directory for converged reference SCF orbitals (MP2 / CC cases)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    record: dict[str, Any] = {
        "case": {"system": args.system, "basis": args.basis, "method": args.method,
                 "engine": args.engine, "frozen_core": args.frozen_core, "label": args.label,
                 "variant": args.variant, "xc": args.xc if args.method == "df-rks" else None,
                 "vram_limit_gb": args.vram_limit_gb, "ram_limit_gb": args.ram_limit_gb,
                 "max_memory_mb": args.max_memory_mb},
        "env": {"OPENBLAS_CORETYPE": os.environ.get("OPENBLAS_CORETYPE"),
                "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
                "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
                "HYPERQC_STOCK_BLAS": os.environ.get("HYPERQC_STOCK_BLAS")},
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        # other activity on the machine is the main source of timing noise
        "loadavg_start": list(os.getloadavg()) if hasattr(os, "getloadavg") else None,
    }
    status = 0
    watch = None
    try:
        import machine_state

        # evidence that the machine was in a normal state: mains power, no
        # suspend, and the same speed before and after (see machine_state.py)
        record["machine"] = {"power_start": machine_state.power_state(),
                             "cpu_probe_start": machine_state.cpu_probe()}
        watch = machine_state.StateWatch().start()
        from hyperqc.diagnostics.monitoring import ResourceMonitor

        if args.engine.startswith("gpu4pyscf"):
            record["gpu4pyscf_setup"] = _prepare_gpu4pyscf(args.variant)
        t_setup = time.perf_counter()
        run_once, meta = build_case(args)
        record["mol"] = meta
        record["setup_s"] = time.perf_counter() - t_setup
        record["versions"] = _versions()
        record["versions"]["hyperqc_git_commit"] = _git_commit()
        runs = []
        mon = ResourceMonitor(interval_s=0.1).start()
        try:
            for k in range(1 + max(0, args.repeats)):
                if args.engine.startswith("hyperqc"):
                    import hyperqc

                    hyperqc.reset_profile()
                res = run_once()
                res["kind"] = "cold" if k == 0 else "warm"
                runs.append(res)
                print(f"[{args.system}/{args.basis} {args.method} {args.engine}] "
                      f"{res['kind']:4s} {res['wall_s']:9.3f} s  E = {res['energy']:.10f}",
                      flush=True)
        finally:
            record["resources"] = mon.stop().as_dict()
        record["runs"] = runs
        record["cold_s"] = runs[0]["wall_s"]
        warm = [r["wall_s"] for r in runs[1:]]
        if warm:
            record["warm"] = {"n": len(warm), "median_s": statistics.median(warm),
                              "min_s": min(warm), "max_s": max(warm),
                              "mean_s": statistics.fmean(warm),
                              "stdev_s": statistics.stdev(warm) if len(warm) > 1 else 0.0}
        record["energy"] = runs[-1]["energy"]
        if args.engine.startswith("hyperqc"):
            import hyperqc

            record["profile"] = hyperqc.performance_report(fmt="dict")
    except SystemExit as exc:
        record["error"] = str(exc)
        status = 2
    except BaseException as exc:  # noqa: BLE001 - recorded, the suite goes on
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["traceback"] = traceback.format_exc()
        status = 1
        print(record["traceback"], file=sys.stderr)
    if watch is not None:
        import machine_state

        m = record["machine"]
        m.update(watch.stop())
        m["power_end"] = machine_state.power_state()
        m["cpu_probe_end"] = machine_state.cpu_probe()
        m["valid"] = not (machine_state.on_battery(m["power_start"])
                          or machine_state.on_battery(m["power_end"])
                          or m["on_battery_fraction"] > 0 or m["suspended_s"] > 1.0)
    record["gpu4pyscf_contraction"] = _gpu4pyscf_contraction()
    record["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    text = json.dumps(record, indent=1, default=str)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(text)
    else:
        print(text)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
