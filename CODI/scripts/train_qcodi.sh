#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT/CODI"

K="${K:-64}"
MODEL_ID="${MODEL_ID:-gpt2}"
DATA_DIR="${DATA_DIR:-$REPO_ROOT/data}"
SAVE_DIR="${SAVE_DIR:-$REPO_ROOT/outputs/qcodi-k${K}}"
LOG_DIR="${LOG_DIR:-$SAVE_DIR/logs}"
PYTHON_BIN="${PYTHON_BIN:-python}"
VQ_TYPE="${VQ_TYPE:-ema}"
VQ_NUM_CODEBOOKS="${VQ_NUM_CODEBOOKS:-1}"
VQ_NUM_POSITIONS="${VQ_NUM_POSITIONS:-0}"
VQ_WARMUP_RATIO="${VQ_WARMUP_RATIO:-0.05}"
NUM_LATENT="${NUM_LATENT:-6}"
PRJ_DIM="${PRJ_DIM:-768}"
BATCH_SIZE="${BATCH_SIZE:-64}"
GRAD_ACCUM="${GRAD_ACCUM:-2}"
EPOCHS="${EPOCHS:-40}"
LEARNING_RATE="${LEARNING_RATE:-3e-3}"
TRAIN_VARIANT="${TRAIN_VARIANT:-qcodi}"

TRAIN_FILE="${TRAIN_FILE:-$DATA_DIR/train_gsm8k_aug_codi.json}"
if [[ ! -f "$TRAIN_FILE" ]]; then
  echo "Missing CODI training file: $TRAIN_FILE" >&2
  echo "See data/README.md for the required schema." >&2
  exit 2
fi

mkdir -p "$SAVE_DIR" "$LOG_DIR"
precision_args=()
if [[ "${BF16:-true}" == "true" ]]; then
  precision_args+=(--bf16)
fi
decoder_args=()
if [[ "$TRAIN_VARIANT" == "qsimcodi" ]]; then
  decoder_args+=(--use_decoder True)
fi

"$PYTHON_BIN" train.py \
  --output_dir "$SAVE_DIR" \
  --expt_name "gsm8k_${TRAIN_VARIANT}_k${K}" \
  --logging_dir "$LOG_DIR" \
  --logging_steps 10 \
  --model_name_or_path "$MODEL_ID" \
  --data_name icot \
  --data_dir "$DATA_DIR" \
  --train_file "$TRAIN_FILE" \
  --seed 11 \
  --model_max_length 512 \
  --per_device_train_batch_size "$BATCH_SIZE" \
  --gradient_accumulation_steps "$GRAD_ACCUM" \
  "${precision_args[@]}" \
  --num_train_epochs "$EPOCHS" \
  --learning_rate "$LEARNING_RATE" \
  --max_grad_norm 2.0 \
  --use_lora True \
  --lora_r 128 \
  --lora_alpha 32 \
  --lora_init \
  --save_strategy no \
  --save_safetensors False \
  --save_total_limit 1 \
  --weight_decay 0.1 \
  --warmup_ratio 0.03 \
  --lr_scheduler_type cosine \
  --do_train \
  --report_to tensorboard \
  --num_latent "$NUM_LATENT" \
  --logging_strategy steps \
  --use_prj True \
  --prj_dim "$PRJ_DIM" \
  --prj_dropout 0.0 \
  --distill_loss_div_std True \
  --remove_eos True \
  --print_ref_model_stats True \
  --codi_eval_steps 0 \
  "${decoder_args[@]}" \
  --use_vq True \
  --vq_type "$VQ_TYPE" \
  --vq_codebook_size "$K" \
  --vq_num_codebooks "$VQ_NUM_CODEBOOKS" \
  --vq_num_positions "$VQ_NUM_POSITIONS" \
  --vq_loss_factor 1.0 \
  --vq_warmup_ratio "$VQ_WARMUP_RATIO"
