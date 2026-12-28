#!/usr/bin/env bash
set -euo pipefail

ROOT="${GABORCANVAS_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
TRAIN_ROOT="${GABORCANVAS_SR_TRAIN_OUTPUT:-$ROOT/checkpoints}"
mkdir -p "$TRAIN_ROOT"
cd "$ROOT"
export GABORCANVAS_ROOT="$ROOT"
export PYTHONPATH="$ROOT/common:$ROOT/super_resolution${PYTHONPATH:+:$PYTHONPATH}"
script="$ROOT/super_resolution/sr_train.py"

images=(baboon barbara bridge coastguard comic face flowers foreman lenna man monarch pepper ppt3 zebra)

run_scale() {
  local scale="$1" gpu="$2" image train_dir
  for image in "${images[@]}"; do
    train_dir="$TRAIN_ROOT/sr_x${scale}/${image}"
    mkdir -p "$train_dir"
    if [[ ! -s "$train_dir/model.pt" ]]; then
      printf 'START train x%s %s %s\n' "$scale" "$image" "$(date --iso-8601=seconds)"
      python3 "$script" \
        --scale "$scale" --image "$image" --steps 100 --whole_region \
        --rounds 3 --inner_steps 40 --multiplier auto --validate_every 10 \
        --out_dir "$train_dir" --device "cuda:$gpu" > "$train_dir/train.log" 2>&1
      printf 'DONE train x%s %s %s\n' "$scale" "$image" "$(date --iso-8601=seconds)"
    else
      printf 'SKIP train x%s %s %s\n' "$scale" "$image" "$(date --iso-8601=seconds)"
    fi
  done
}

run_scale 2 "${GABORCANVAS_SR_GPU_X2:-0}" > "$TRAIN_ROOT/x2_worker.log" 2>&1 & p2=$!
run_scale 4 "${GABORCANVAS_SR_GPU_X4:-1}" > "$TRAIN_ROOT/x4_worker.log" 2>&1 & p4=$!
failed=0
wait "$p2" || failed=1
wait "$p4" || failed=1
if [[ "$failed" -ne 0 ]]; then
  date --iso-8601=seconds > "$TRAIN_ROOT/FAILED.txt"
  exit 1
fi
date --iso-8601=seconds > "$TRAIN_ROOT/DONE.txt"
