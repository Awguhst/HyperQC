#!/usr/bin/env bash
# Create the isolated HyperQC development environment on Linux / WSL2.
#
#   bash scripts/setup_env.sh            # CPU + CUDA 12 stack if a GPU is visible
#   HYPERQC_VENV=/path bash scripts/setup_env.sh
#   HYPERQC_CPU_ONLY=1 bash scripts/setup_env.sh
#
# Nothing is installed system-wide: everything lives inside the virtualenv.
# The CUDA user-space libraries come from NVIDIA's pip wheels (cuda-toolkit
# meta-package pulled in by cupy-cuda12x[ctk]); only the GPU *driver* must
# already exist on the host.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# On WSL2 the repository usually lives on /mnt/c (9p, slow for many small
# files), so the default venv location is on the native Linux filesystem.
VENV="${HYPERQC_VENV:-$HOME/.venvs/hyperqc}"
PY="${HYPERQC_PYTHON:-python3}"

echo "[setup] repository : $ROOT"
echo "[setup] virtualenv : $VENV"
"$PY" -m venv "$VENV"
PIP="$VENV/bin/pip"
"$PIP" install --quiet --upgrade pip wheel

"$PIP" install \
    "numpy>=2.0" "scipy>=1.14" "h5py>=3.8" "psutil>=5.9" \
    "pyscf>=2.8" \
    "threadpoolctl>=3.2" \
    "pytest>=8" "pytest-timeout" "matplotlib>=3.8" "opt_einsum>=3.3"

HAVE_GPU=0
if [[ "${HYPERQC_CPU_ONLY:-0}" != "1" ]] && command -v nvidia-smi >/dev/null 2>&1 \
        && nvidia-smi -L >/dev/null 2>&1; then
    HAVE_GPU=1
fi

if [[ "$HAVE_GPU" == "1" ]]; then
    echo "[setup] NVIDIA GPU detected -> installing CUDA 12 stack"
    "$PIP" install "cupy-cuda12x[ctk]>=13.3" "cutensor-cu12>=2.0"
    # GPU4PySCF is an optional delegation target and the benchmark baseline.
    # Its XC library is pinned: gpu4pyscf-libxc-cuda12x 0.9.0 crashed with a
    # segmentation fault on hybrid functionals (hyb_gga_xc_b3lyp) on the
    # reference machine, in GPU4PySCF's own code path; 0.8.1 works.
    "$PIP" install "gpu4pyscf-cuda12x" "gpu4pyscf-libxc-cuda12x==0.8.1" || \
        echo "[setup] WARNING: gpu4pyscf-cuda12x failed to install; GPU4PySCF delegation disabled"
    # GPU4PySCF (lib/cusolver.py) dlopen()s cuSOLVER by its *unversioned* name
    # "libcusolver.so".  NVIDIA's pip wheels only ship "libcusolver.so.11", so
    # without a system-wide CUDA toolkit the import dies with
    # "OSError: Unable to load libcusolver".  A symlink inside the virtualenv
    # (nothing outside the venv is touched) resolves it.
    CUSOLVER_DIR="$("$VENV/bin/python" - <<'EOF'
import os
try:
    import nvidia.cusolver as m
    print(os.path.join(list(m.__path__)[0], "lib"))
except Exception:
    print("")
EOF
)"
    if [[ -n "$CUSOLVER_DIR" && -d "$CUSOLVER_DIR" && ! -e "$CUSOLVER_DIR/libcusolver.so" ]]; then
        target="$(ls "$CUSOLVER_DIR"/libcusolver.so.* 2>/dev/null | head -1)"
        if [[ -n "$target" ]]; then
            ln -s "$(basename "$target")" "$CUSOLVER_DIR/libcusolver.so"
            echo "[setup] linked libcusolver.so -> $(basename "$target") inside the venv"
        fi
    fi
else
    echo "[setup] no usable NVIDIA GPU -> CPU-only environment"
fi

# Editable install of HyperQC itself once the package exists.
if [[ -f "$ROOT/pyproject.toml" ]]; then
    "$PIP" install --no-deps -e "$ROOT"
fi

"$VENV/bin/python" - <<'EOF'
import importlib, sys
print("[setup] python", sys.version.split()[0])
for name in ("numpy", "scipy", "h5py", "psutil", "pyscf", "cupy", "cutensor", "gpu4pyscf"):
    try:
        mod = importlib.import_module(name)
        print(f"[setup] {name:10s} {getattr(mod, '__version__', '?')}")
    except Exception as exc:  # report, never abort: GPU pieces are optional
        print(f"[setup] {name:10s} unavailable ({type(exc).__name__}: {exc})")
EOF
"$PIP" freeze > "$ROOT/reports/environment_freeze_linux.txt" 2>/dev/null || true
echo "[setup] done. Activate with: source $VENV/bin/activate"
