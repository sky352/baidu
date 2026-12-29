#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"

BASE_MODEL="${BASE_MODEL:-/ssd3/qianxiyu/models/Qwen2.5-7B-Instruct}"
SPLIT_DIR="${SPLIT_DIR:-/ssd3/qianxiyu/data/papersearchqa/complex_train_validation_20260415/fixed_eval_split_ge2full_20260415/train_ge2_500_split}"
OUTPUT_DIR="${OUTPUT_DIR:-/ssd3/qianxiyu/data/papersearchqa/complex_train_validation_20260415/fixed_eval_split_ge2full_20260415/train_ge2_500_value_head_fsdp_pairwise}"

NPROC_PER_NODE="${NPROC_PER_NODE:-4}"
EPOCHS="${EPOCHS:-2}"
BATCH_SIZE="${BATCH_SIZE:-1}"
GRAD_ACCUM_STEPS="${GRAD_ACCUM_STEPS:-1}"
MAX_LENGTH="${MAX_LENGTH:-1024}"
NUM_WORKERS="${NUM_WORKERS:-0}"
LOG_EVERY="${LOG_EVERY:-10}"
TRAJECTORY_BATCH_SIZE="${TRAJECTORY_BATCH_SIZE:-1}"
EVAL_TRAJECTORY_BATCH_SIZE="${EVAL_TRAJECTORY_BATCH_SIZE:-1}"
REGRESSION_WEIGHT="${REGRESSION_WEIGHT:-0.5}"
PAIRWISE_WEIGHT="${PAIRWISE_WEIGHT:-1.0}"
ALPHA_CLS="${ALPHA_CLS:-0.05}"

cd "$(dirname "$0")/../.."

torchrun --nproc_per_node="$NPROC_PER_NODE" \
  papersearchqa_exp/training/train_value_head_supervised.py \
  --use_fsdp \
  --use_lora \
  --gradient_checkpointing \
  --group_by_trajectory \
  --model_path "$BASE_MODEL" \
  --train_path "$SPLIT_DIR/train.jsonl" \
  --val_path "$SPLIT_DIR/val.jsonl" \
  --output_dir "$OUTPUT_DIR" \
  --epochs "$EPOCHS" \
  --batch_size "$BATCH_SIZE" \
  --grad_accum_steps "$GRAD_ACCUM_STEPS" \
  --trajectory_batch_size "$TRAJECTORY_BATCH_SIZE" \
  --eval_trajectory_batch_size "$EVAL_TRAJECTORY_BATCH_SIZE" \
  --max_length "$MAX_LENGTH" \
  --num_workers "$NUM_WORKERS" \
  --log_every "$LOG_EVERY" \
  --regression_weight "$REGRESSION_WEIGHT" \
  --pairwise_weight "$PAIRWISE_WEIGHT" \
  --alpha_cls "$ALPHA_CLS"
