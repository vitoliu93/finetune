#!/usr/bin/env bash
# LoRA fine-tune Gemma 4 E4B on Alpaca-GPT4 Chinese SFT data.
# Dataset: data/train.jsonl (2000) + data/valid.jsonl (150, manual eval for now).
#
# Speed knobs (48GB M4 defaults tuned for throughput):
#   BATCH_SIZE=4          # was 1 → ~4× fewer steps per epoch
#   MAX_SEQ_LENGTH=1024   # 99% samples <928 chars; only 2 exceed 1500
#   GRAD_CHECKPOINT=1     # enable if OOM; off is much faster
#
# Example: EPOCHS=1 BATCH_SIZE=4 ./scripts/train_lora.sh
set -euo pipefail

cd "$(dirname "$0")/.."

MODEL_PATH="${MODEL_PATH:-./models/gemma-4-e4b-4bit}"
EPOCHS="${EPOCHS:-2}"
BATCH_SIZE="${BATCH_SIZE:-4}"
MAX_SEQ_LENGTH="${MAX_SEQ_LENGTH:-1024}"
GRAD_CHECKPOINT="${GRAD_CHECKPOINT:-0}"

ARGS=(
  --model-path "${MODEL_PATH}"
  --dataset ./data
  --split train
  --train-mode sft
  --epochs "${EPOCHS}"
  --batch-size "${BATCH_SIZE}"
  --learning-rate 1e-4
  --lora-rank 8
  --lora-alpha 16
  --max-seq-length "${MAX_SEQ_LENGTH}"
  --steps-per-report 25
  --steps-per-save 250
  --train-on-completions
  --assistant-id 74314
  --output-path ./adapters
)

if [[ "${GRAD_CHECKPOINT}" == "1" ]]; then
  ARGS+=(--grad-checkpoint)
fi

uv run python -m mlx_vlm.lora "${ARGS[@]}"
