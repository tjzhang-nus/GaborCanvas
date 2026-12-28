#!/usr/bin/env bash
set -euo pipefail
repo="${GABORCANVAS_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}"
cd "$repo"
export GABORCANVAS_ROOT="$repo"
export PYTHONPATH="$repo/common:$repo/denoising/sidd${PYTHONPATH:+:$PYTHONPATH}"
export GABORCANVAS_SIDD_TRAIN_ROOT="${GABORCANVAS_SIDD_TRAIN_ROOT:-$repo/checkpoints/sidd}"
run="${GABORCANVAS_SIDD_VAL_OUTPUT:-$repo/outputs/sidd_validation}"
export GABORCANVAS_SIDD_VAL_OUTPUT="$run"
script="$repo/denoising/sidd/sidd_evaluate.py"
mkdir -p "$run"
exec 9>"$run/run.lock"
flock -n 9 || exit 0
[[ -f "$run/DONE.txt" ]] && exit 0
attempt=0
while [[ ! -f "$run/DONE.txt" ]]; do
  attempt=$((attempt+1)); rm -f "$run/FAILED.txt"
  echo "START attempt=$attempt utc=$(date -u +%FT%TZ)" | tee -a "$run/console.log"
  failed=0; pids=()
  if [[ "$failed" == 0 ]]; then
    for spec in 0:0 1:1 2:2; do rank=${spec%%:*}; gpu=${spec##*:}; CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=2 python3 -u "$script" full --rank "$rank" >> "$run/full_rank${rank}.log" 2>&1 & pids+=("$!"); done
    for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
    if [[ "$failed" == 0 ]]; then python3 -u "$script" full-summary >> "$run/full_summary.log" 2>&1 || failed=1; fi
  fi
  [[ "$failed" == 0 && -f "$run/DONE.txt" ]] && break
  echo "FAILED attempt=$attempt utc=$(date -u +%FT%TZ)" | tee "$run/FAILED.txt" | tee -a "$run/console.log"
  (( attempt>=5 )) && exit 1
  sleep 15
done
echo "FINISHED utc=$(date -u +%FT%TZ)" >> "$run/console.log"
