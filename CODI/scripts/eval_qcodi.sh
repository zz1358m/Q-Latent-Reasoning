#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT/CODI"

: "${CKPT_DIR:?Set CKPT_DIR to the saved Q-CODI checkpoint directory}"
K="${K:-64}"
MODEL_ID="${MODEL_ID:-gpt2}"
DATA_DIR="${DATA_DIR:-$REPO_ROOT/data}"
EVAL_FILE="${EVAL_FILE:-$DATA_DIR/gsm8k.json}"
RESULT_DIR="${RESULT_DIR:-$REPO_ROOT/results/codi}"
PYTHON_BIN="${PYTHON_BIN:-python}"
VQ_TYPE="${VQ_TYPE:-ema}"
NUM_LATENT="${NUM_LATENT:-6}"
PRJ_DIM="${PRJ_DIM:-768}"

if [[ ! -d "$CKPT_DIR" ]]; then
  echo "Checkpoint directory not found: $CKPT_DIR" >&2
  exit 2
fi
if [[ ! -f "$EVAL_FILE" ]]; then
  echo "Evaluation file not found: $EVAL_FILE" >&2
  exit 2
fi

precision_args=()
if [[ "${BF16:-true}" == "true" ]]; then
  precision_args+=(--bf16)
fi

"$PYTHON_BIN" test.py \
  --data_name "${DATA_NAME:-gsm8k}" \
  --data_dir "$DATA_DIR" \
  --eval_file "$EVAL_FILE" \
  --result_dir "$RESULT_DIR" \
  --output_dir "$RESULT_DIR" \
  --model_name_or_path "$MODEL_ID" \
  --seed 11 \
  --model_max_length 512 \
  "${precision_args[@]}" \
  --lora_r 128 \
  --lora_alpha 32 \
  --lora_init \
  --batch_size "${BATCH_SIZE:-128}" \
  --greedy True \
  --num_latent "$NUM_LATENT" \
  --use_prj True \
  --prj_dim "$PRJ_DIM" \
  --prj_dropout 0.0 \
  --inf_latent_iterations "$NUM_LATENT" \
  --inf_num_iterations 1 \
  --remove_eos True \
  --use_lora True \
  --use_vq True \
  --vq_type "$VQ_TYPE" \
  --vq_codebook_size "$K" \
  --vq_num_codebooks "${VQ_NUM_CODEBOOKS:-1}" \
  --vq_num_positions "${VQ_NUM_POSITIONS:-0}" \
  --ckpt_dir "$CKPT_DIR"
