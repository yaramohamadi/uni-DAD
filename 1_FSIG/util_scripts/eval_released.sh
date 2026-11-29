#!/usr/bin/env bash
# Evaluate a released Uni-DAD FSIG generator (FID + Intra-LPIPS, NFE 3).
#
# Usage (from the repository root):
#   bash 1_FSIG/util_scripts/eval_released.sh <babies|metfaces> /path/to/pytorch_model.bin [num_samples]
#
# The evaluator expects checkpoint folders, so the file is linked into a temporary
# folder and scored there. Results are printed and written to <workdir>/stats.json.
set -Eeuo pipefail

DS="${1:?usage: eval_released.sh <babies|metfaces> /path/to/pytorch_model.bin [num_samples]}"
WEIGHTS="$(cd "$(dirname "${2:?missing path to pytorch_model.bin}")" && pwd)/$(basename "$2")"
N="${3:-5000}"
[[ -f "$WEIGHTS" ]] || { echo "not found: $WEIGHTS"; exit 1; }

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WORK="${WORK_DIR:-$REPO/1_FSIG/checkpoint_path/eval_released_${DS}}"
CKPT="$WORK/checkpoint_model_000000"
mkdir -p "$CKPT"
ln -sf "$WEIGHTS" "$CKPT/pytorch_model.bin"
touch "$CKPT/.READY"

export DATASET_NAME="$DS" CATEGORY="$DS" DATASET_SIZE=10
export OUTPUT_PATH="$WORK" EXPERIMENT_NAME="eval_released_${DS}" WANDB_NAME="eval_released_${DS}"
export TOTAL_EVAL_SAMPLES="$N" NUM_DENOISING_STEP=3
# defaults.sh uses TEST_GPUS=1 (a second GPU); default to GPU 0 here so a single-GPU machine
# does not silently fall back to the CPU
export TEST_GPUS="${TEST_GPUS:-0}"
export WANDB_MODE="${WANDB_MODE:-offline}"
export UNIDAD_FAST_LPIPS=1 UNIDAD_EVAL_EXIT_WHEN_IDLE=1

bash "$REPO/1_FSIG/experiments/test.sh" 2>&1 | tee "$WORK/eval.log" | grep -a -E "^checkpoint .* FID" \
  | sed -E 's#^checkpoint .* FID ([0-9.]+) .*Intra-LPIPS ([0-9.]+).*#FID '"($N samples)"' \1   Intra-LPIPS \2#'
