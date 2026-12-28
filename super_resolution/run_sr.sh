#!/usr/bin/env bash
set -euo pipefail

ROOT="${GABORCANVAS_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
OUT="${GABORCANVAS_OUTPUT_ROOT:-$ROOT/outputs}/sr_main"
SCRIPT="$ROOT/super_resolution/sr_reconstruct.py"
export GABORCANVAS_ROOT="$ROOT"
export PYTHONPATH="$ROOT/common:$ROOT/super_resolution${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$OUT"
images=(baboon barbara bridge coastguard comic face flowers foreman lenna man monarch pepper ppt3 zebra)

run_scale() {
  local scale="$1" gpu="$2" image checkpoint result_dir
  for image in "${images[@]}"; do
    checkpoint="$ROOT/checkpoints/sr_x${scale}/${image}/model.pt"
    result_dir="$OUT/x${scale}/adaptive/${image}"
    mkdir -p "$result_dir"
    if [[ -s "$result_dir/results.json" ]]; then
      echo "CACHED x${scale} ${image}"
      continue
    fi
    echo "START x${scale} ${image} $(date --iso-8601=seconds)"
    python3 -u "$SCRIPT" --scale "$scale" --image "$image" --mode adaptive \
      --rounds 3 --steps_per_round 40 --checkpoint "$checkpoint" \
      --out_dir "$result_dir" --device "cuda:${gpu}" > "$result_dir/run.log" 2>&1
    echo "DONE x${scale} ${image} $(date --iso-8601=seconds)"
  done
}

run_scale 2 "${GABORCANVAS_SR_GPU_X2:-0}" > "$OUT/x2_worker.log" 2>&1 & p2=$!
run_scale 4 "${GABORCANVAS_SR_GPU_X4:-1}" > "$OUT/x4_worker.log" 2>&1 & p4=$!
wait "$p2"
wait "$p4"
date --iso-8601=seconds > "$OUT/DONE.txt"
