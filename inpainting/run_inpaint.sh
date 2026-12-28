#!/usr/bin/env bash
set -euo pipefail

repo="${GABORCANVAS_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
cd "$repo"
export PYTHONPATH="$repo/common${PYTHONPATH:+:$PYTHONPATH}"
data="${GABORCANVAS_SET14_HR:-$repo/data/Set14/image_SRF_4}"
root="${GABORCANVAS_OUTPUT_ROOT:-$repo/outputs}/inpainting_main"
script="$repo/inpainting/inpaint.py"
summarizer="$repo/inpainting/summarize_inpaint.py"
mkdir -p "$root/ours"
date -Iseconds > "$root/STARTED.txt"

jobs=()
for fraction in 30 50; do
  for image in $(seq 1 14); do
    jobs+=("$fraction $image")
  done
done

run_one() {
  local fraction=$1 image=$2 gpu=$3
  local tag out ratio image_path
  tag=$(printf 'img_%03d_m%02d' "$image" "$fraction")
  out="$root/ours/$tag"
  image_path="$data/$(printf 'img_%03d_SRF_4_HR.png' "$image")"
  ratio=$(python3 -c "print($fraction / 100)")
  mkdir -p "$out"
  if [[ -s "$out/metrics.json" && -s "$out/model.pt" && -s "$out/estimate.png" ]]; then
    printf 'SKIP %s\n' "$tag"
    return
  fi
  printf 'START %s %s\n' "$tag" "$(date -Iseconds)"
  CUDA_VISIBLE_DEVICES="$gpu" python3 "$script" \
    --image "$image_path" --out_dir "$out" \
    --masked_fraction "$ratio" --mask_seed 2026 \
    --patch 8 --context 32 --stride 4 --atoms 128 \
    --train_variants 8 --val_variants 2 --holdout_fraction .08 \
    --train_steps 1200 --train_batch 64 --inner_steps 8 --eval_steps 8 \
    --step_size 15 --learning_rate 8e-5 --strength_learning_rate 2e-3 \
    --initial_strength .1 --frame_weight 1e-4 \
    --val_interval 50 --val_patches 512 --eval_chunk 128 \
    --device cuda:0 > "$out/run.log" 2>&1
  printf 'DONE %s %s\n' "$tag" "$(date -Iseconds)"
}

pids=()
for gpu in 0 1 2 3; do
  (
    for index in $(seq "$gpu" 4 $((${#jobs[@]} - 1))); do
      read -r fraction image <<< "${jobs[$index]}"
      run_one "$fraction" "$image" "$gpu"
    done
  ) > "$root/gpu${gpu}.log" 2>&1 &
  pids+=("$!")
done

failed=0
for pid in "${pids[@]}"; do
  wait "$pid" || failed=1
done
if [[ "$failed" != 0 ]]; then
  date -Iseconds > "$root/FAILED.txt"
  exit 1
fi

if ! python3 "$summarizer" --root "$root" --data "$data" \
  --device cuda:0 > "$root/summary.log" 2>&1; then
  date -Iseconds > "$root/FAILED.txt"
  exit 1
fi
date -Iseconds > "$root/DONE.txt"
