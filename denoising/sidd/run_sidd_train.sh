#!/usr/bin/env bash
set -euo pipefail
repo="${GABORCANVAS_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}"
cd "$repo"
export PYTHONPATH="$repo/common:$repo/denoising/sidd${PYTHONPATH:+:$PYTHONPATH}"
run="${GABORCANVAS_SIDD_TRAIN_OUTPUT:-$repo/outputs/sidd_training}"
pairs="${GABORCANVAS_SIDD_PAIRS:-$repo/data/SIDD/pairs}"
script="$repo/denoising/sidd/sidd_train.py"
mkdir -p "$run"
exec 9>"$run/run.lock"
flock -n 9 || exit 0
[[ -f "$run/DONE.txt" ]] && exit 0
attempt=0
while [[ ! -f "$run/DONE.txt" ]]; do
  attempt=$((attempt+1)); rm -f "$run/FAILED.txt"
  echo "START attempt=$attempt utc=$(date -u +%FT%TZ)" | tee -a "$run/console.log"
  set +e
  CUDA_VISIBLE_DEVICES=1,2,3 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
    python3 -m torch.distributed.run --standalone --nproc_per_node=3 \
    "$script" \
    --config "$repo/denoising/sidd/sidd_train.yaml" \
    --pairs "$pairs" \
    --out "$run" >> "$run/console.log" 2>&1
  code=$?
  set -e
  if [[ "$code" == 0 && -f "$run/DONE.txt" ]]; then
    echo "FINISHED utc=$(date -u +%FT%TZ)" | tee -a "$run/console.log"
    break
  fi
  echo "FAILED attempt=$attempt code=$code utc=$(date -u +%FT%TZ)" | tee "$run/FAILED.txt" | tee -a "$run/console.log"
  (( attempt>=8 )) && exit 1
  sleep 15
done
