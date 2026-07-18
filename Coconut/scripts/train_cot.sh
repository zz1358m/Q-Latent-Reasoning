#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT/Coconut"

export MODEL_ID="${MODEL_ID:-gpt2}"
export DATA_DIR="${DATA_DIR:-$REPO_ROOT/data}"
export SAVE_PATH="${SAVE_PATH:-$REPO_ROOT/outputs}"
NPROC="${NPROC:-1}"

[[ -f "$DATA_DIR/train_gsm8k_aug_coconut.json" ]] || { echo "Missing $DATA_DIR/train_gsm8k_aug_coconut.json" >&2; exit 2; }
[[ -f "$DATA_DIR/gsm8k.json" ]] || { echo "Missing $DATA_DIR/gsm8k.json" >&2; exit 2; }

torchrun --nnodes 1 --nproc_per_node "$NPROC" run.py args/gsm_cot.yaml
