#!/usr/bin/env bash
# Run a command inside the HyperQC virtualenv from the repository root.
#   wsl -- bash scripts/wsl_run.sh python -m pytest -q
# (developer convenience for the Windows-host + WSL2 setup; on plain Linux
# just activate the virtualenv.)
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="${HYPERQC_VENV:-$HOME/.venvs/hyperqc}"
cd "$ROOT" || exit 1
export PATH="$VENV/bin:$PATH"
# PySCF's bundled OpenBLAS 0.3.3 does not recognise recent CPUs (see
# docs/performance_tuning.md); pick AVX2 kernels unless the caller decided.
if [[ -z "${OPENBLAS_CORETYPE:-}" && "${HYPERQC_STOCK_BLAS:-0}" != "1" ]] \
        && grep -qw avx2 /proc/cpuinfo 2>/dev/null && ! grep -qw avx512f /proc/cpuinfo 2>/dev/null; then
    export OPENBLAS_CORETYPE=Haswell
fi
exec "$@"
