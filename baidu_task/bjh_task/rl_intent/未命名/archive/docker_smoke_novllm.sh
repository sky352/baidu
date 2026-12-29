#!/bin/bash
set -euo pipefail
LOG_DIR="/workspace/rl_intent/docker_logs"
MODEL_PATH="${MODEL_PATH:-$MODEL_DIR}"
TRAIN_DATA_PATH="${TRAIN_DATA_PATH:-/workspace/rl_intent/train.json}"
VAL_DATA_PATH="${VAL_DATA_PATH:-/workspace/rl_intent/val.json}"
OUTPUT_PATH="${OUTPUT_PATH:-/workspace/rl_intent/checkpoints_smoke_novllm}"
mkdir -p "$LOG_DIR"
CUDA_VISIBLE_DEVICES=0 python /workspace/rl_intent/train_grpo.py \
  --model_path "$MODEL_PATH" \
  --train_data "$TRAIN_DATA_PATH" \
  --val_data "$VAL_DATA_PATH" \
  --output_dir "$OUTPUT_PATH" \
  --num_train_epochs 1 \
  --max_steps 1 \
  --per_device_train_batch_size 2 \
  --gradient_accumulation_steps 1 \
  --num_generations 2 \
  --learning_rate 1e-5 \
  --max_new_tokens 32 \
  --lora_r 16 \
  --lora_alpha 32 \
  --torch_empty_cache_steps 1 \
  --disable_gradient_checkpointing \
  2>&1 | tee "$LOG_DIR/train_smoke_novllm.log"
