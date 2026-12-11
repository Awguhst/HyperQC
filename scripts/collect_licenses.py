"""Copy the licence files of the vendored repositories into research/licenses/
and record the repositories (URL, commit, licence files) in research/SOURCES.json.

    python scripts/fetch_vendor.py        # clone / update vendor/repositories
    python scripts/collect_licenses.py

The clones themselves stay out of version control; the licence texts and the
exact commits that were studied are what the repository keeps.
"""
from __future__ import annotations

import io
import json
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _spdx_guess(text: str) -> str:
    head = text[:1500].lower()
    if "apache license" in head and "version 2.0" in head:
        return "Apache-2.0"
    if "bsd 2-clause" in head or "redistributions in binary form" in head and "neither the name" not in text.lower():
        return "BSD-2-Clause"
    if "neither the name" in text.lower() and "redistribution and use" in head:
        return "BSD-3-Clause"
    if "permission is hereby granted, free of charge" in head:
        return "MIT"
    if "gnu general public license" in head:
        return "GPL-3.0" if "version 3" in head else "GPL"
    if "nvidia software license agreement" in head:
        return "NVIDIA Software License Agreement (parts of the repository)"
    return "see file"


def main() -> int:
    manifest_path = os.path.join(ROOT, "vendor", "MANIFEST.json")
    with io.open(manifest_path, encoding="utf-8") as fh:
        manifest = json.load(fh)["repositories"]
    out_dir = os.path.join(ROOT, "research", "licenses")
    os.makedirs(out_dir, exist_ok=True)
    repos = []
    for name in sorted(manifest):
        entry = manifest[name]
        copied, kinds = [], []
        for lic in entry.get("license_files", []):
            src = os.path.join(ROOT, "vendor", "repositories", name, lic)
            if not os.path.isfile(src):
                print(f"{name}: {lic} not found (run scripts/fetch_vendor.py)", file=sys.stderr)
                continue
            dst_name = f"{name}--{lic}"
            shutil.copyfile(src, os.path.join(out_dir, dst_name))
            copied.append(f"licenses/{dst_name}")
            if lic.upper().startswith(("LICENSE", "LICENCE", "COPYING", "EULA")):
                with io.open(src, encoding="utf-8", errors="replace") as fh:
                    kinds.append(_spdx_guess(fh.read()))
        repos.append({"name": name, "url": entry.get("url"), "commit": entry.get("commit"),
                      "commit_date": entry.get("commit_date"),
                      "downloaded": entry.get("downloaded"), "purpose": entry.get("purpose"),
                      "license": " + ".join(dict.fromkeys(kinds)) or "see file",
                      "license_files": copied,
                      "local_path": f"vendor/repositories/{name} (not in version control)"})
        print(f"{name:14s} {entry.get('commit', '')[:10]}  {repos[-1]['license']}")
    sources_path = os.path.join(ROOT, "research", "SOURCES.json")
    with io.open(sources_path, encoding="utf-8") as fh:
        sources = json.load(fh)
    sources["repositories"] = repos
    with io.open(sources_path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(sources, fh, indent=1, ensure_ascii=False)
        fh.write("\n")
    print(f"{len(repos)} repositories recorded in research/SOURCES.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
