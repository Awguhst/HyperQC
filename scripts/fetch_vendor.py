#!/usr/bin/env python3
"""Clone the upstream repositories HyperQC studies or builds upon.

The clones land in ``vendor/repositories/`` (git-ignored).  They are used for
source analysis only -- HyperQC itself depends on the *released wheels* of
PySCF / GPU4PySCF / CuPy, never on these working trees.

Usage::

    python scripts/fetch_vendor.py            # clone missing repos (shallow)
    python scripts/fetch_vendor.py --pinned   # check out the recorded commits
    python scripts/fetch_vendor.py --only pyscf gpu4pyscf

A manifest with the resolved commit hashes, commit dates, detected license
files and the download date is written to ``vendor/MANIFEST.json``.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "vendor" / "repositories"
MANIFEST = ROOT / "vendor" / "MANIFEST.json"

# name -> (url, why we want it)
REPOSITORIES: dict[str, tuple[str, str]] = {
    "pyscf": (
        "https://github.com/pyscf/pyscf",
        "Reference CPU implementation; public API that HyperQC adapters preserve.",
    ),
    "gpu4pyscf": (
        "https://github.com/pyscf/gpu4pyscf",
        "Reference GPU implementation; delegation target and benchmark baseline.",
    ),
    "mpi4pyscf": (
        "https://github.com/pyscf/mpi4pyscf",
        "Distributed-memory task decomposition patterns for J/K and CC.",
    ),
    # NOTE: the project brief listed https://github.com/pyscf/libcint, but that
    # fork has been frozen since 2019-04-13 (commit 544042e5).  The maintained
    # upstream that PySCF actually builds against is sunqm/libcint.
    "libcint": (
        "https://github.com/sunqm/libcint",
        "Gaussian integral engine used by PySCF (integral cost model input).",
    ),
    "cupy": (
        "https://github.com/cupy/cupy",
        "GPU array library: memory pools, pinned memory, streams, cuTENSOR glue.",
    ),
    "cuda-samples": (
        "https://github.com/NVIDIA/cuda-samples",
        "Reference usage of streams, events, pinned memory, unified memory, graphs.",
    ),
    "cutlass": (
        "https://github.com/NVIDIA/cutlass",
        "Tensor-Core GEMM templates (reference for mixed-precision GEMM design).",
    ),
    "opt_einsum": (
        "https://github.com/dgasmith/opt_einsum",
        "Contraction-path optimisation algorithms (reference for our planner).",
    ),
    "tblis": (
        "https://github.com/devinamatthews/tblis",
        "BLIS-based native tensor contraction (CPU contraction without transposes).",
    ),
    "pyscf-forge": (
        "https://github.com/pyscf/pyscf-forge",
        "Staging area for new PySCF methods; checked for existing accelerations.",
    ),
}

LICENSE_NAMES = (
    "LICENSE", "LICENSE.txt", "LICENSE.md", "LICENCE", "COPYING", "COPYING.txt",
    "LICENSE.rst", "NOTICE", "EULA.txt",
)


def _git(*args: str, cwd: Path | None = None, check: bool = True) -> str:
    proc = subprocess.run(
        ["git", "-c", "core.autocrlf=false", "-c", "core.longpaths=true", *args],
        cwd=cwd, capture_output=True, text=True,
    )
    if check and proc.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed:\n{proc.stderr.strip()}")
    return proc.stdout.strip()


def _load_manifest() -> dict:
    if MANIFEST.exists():
        return json.loads(MANIFEST.read_text(encoding="utf-8"))
    return {"repositories": {}}


def fetch(name: str, url: str, pinned: str | None) -> dict:
    path = DEST / name
    if not (path / ".git").exists():
        print(f"[clone] {name} <- {url}", flush=True)
        _git("clone", "--depth", "1", "--no-tags", url, str(path))
    if pinned:
        head = _git("rev-parse", "HEAD", cwd=path)
        if head != pinned:
            print(f"[pin]   {name} -> {pinned[:12]}", flush=True)
            _git("fetch", "--depth", "1", "origin", pinned, cwd=path)
            _git("checkout", "--detach", pinned, cwd=path)
    commit = _git("rev-parse", "HEAD", cwd=path)
    commit_date = _git("log", "-1", "--format=%cI", cwd=path)
    describe = _git("describe", "--tags", "--always", cwd=path, check=False)
    licenses = sorted(p.name for p in path.iterdir() if p.name in LICENSE_NAMES)
    return {
        "url": url,
        "commit": commit,
        "commit_date": commit_date,
        "describe": describe,
        "license_files": licenses,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--pinned", action="store_true",
                    help="check out the commits recorded in vendor/MANIFEST.json")
    ap.add_argument("--only", nargs="*", default=None, help="subset of repository names")
    args = ap.parse_args(argv)

    DEST.mkdir(parents=True, exist_ok=True)
    manifest = _load_manifest()
    names = args.only or list(REPOSITORIES)
    failures = []
    for name in names:
        if name not in REPOSITORIES:
            print(f"unknown repository: {name}", file=sys.stderr)
            failures.append(name)
            continue
        url, purpose = REPOSITORIES[name]
        prev = manifest["repositories"].get(name, {})
        pinned = prev.get("commit") if args.pinned else None
        try:
            info = fetch(name, url, pinned)
        except Exception as exc:  # network failures must not abort the rest
            print(f"[FAIL]  {name}: {exc}", file=sys.stderr, flush=True)
            failures.append(name)
            continue
        info["purpose"] = purpose
        # keep hand-curated fields (SPDX id etc.) from a previous manifest
        for key in ("license_spdx", "notes"):
            if key in prev:
                info[key] = prev[key]
        info["downloaded"] = prev.get("downloaded") if prev.get("commit") == info["commit"] \
            and prev.get("downloaded") else _dt.date.today().isoformat()
        manifest["repositories"][name] = info
        print(f"[ok]    {name} @ {info['commit'][:12]} ({info['commit_date']})", flush=True)

    MANIFEST.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"manifest written: {MANIFEST}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
