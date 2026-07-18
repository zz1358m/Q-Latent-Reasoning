#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT/Coconut"

: "${LOAD_MODEL_PATH:?Set LOAD_MODEL_PATH to a Coconut initialization checkpoint file}"
[[ -f "$LOAD_MODEL_PATH" ]] || { echo "Checkpoint file not found: $LOAD_MODEL_PATH" >&2; exit 2; }

K="${K:-64}"
export MODEL_ID="${MODEL_ID:-gpt2}"
export DATA_DIR="${DATA_DIR:-$REPO_ROOT/data}"
export SAVE_PATH="${SAVE_PATH:-$REPO_ROOT/outputs}"
export LOAD_MODEL_PATH
export RESUME="${RESUME:-0}"
export USE_VQ=True
export VQ_CODEBOOK_SIZE="$K"
export VQ_TYPE="${VQ_TYPE:-positionwise}"
export VQ_NUM_CODEBOOKS="${VQ_NUM_CODEBOOKS:-1}"
export VQ_NUM_POSITIONS="${VQ_NUM_POSITIONS:-0}"
export VQ_WARMUP_RATIO="${VQ_WARMUP_RATIO:-0.05}"
export RUN_NAME_SUFFIX="${RUN_NAME_SUFFIX:-_qk${K}}"
NPROC="${NPROC:-1}"

[[ -f "$DATA_DIR/train_gsm8k_aug_coconut.json" ]] || { echo "Missing $DATA_DIR/train_gsm8k_aug_coconut.json" >&2; exit 2; }
[[ -f "$DATA_DIR/gsm8k.json" ]] || { echo "Missing $DATA_DIR/gsm8k.json" >&2; exit 2; }

torchrun --nnodes 1 --nproc_per_node "$NPROC" run.py args/gsm_simcot.yaml
