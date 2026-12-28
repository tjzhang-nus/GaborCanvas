#!/usr/bin/env bash
set -euo pipefail
REPO="${GABORCANVAS_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}"
PY="${PYTHON:-python3}"
CODE="$REPO/denoising/fmd"
export GABORCANVAS_ROOT="$REPO"
export PYTHONPATH="$REPO/common:$CODE${PYTHONPATH:+:$PYTHONPATH}"
cd "$CODE"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
mkdir -p "${GABORCANVAS_FMD_OUTPUT:-$REPO/outputs/fmd_main}"
exec 9>"${GABORCANVAS_FMD_OUTPUT:-$REPO/outputs/fmd_main}/run.lock"
flock 9
"$PY" -u run_fmd.py
"$PY" -u summarize_fmd.py
