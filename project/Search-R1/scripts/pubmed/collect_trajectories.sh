#!/bin/bash
# Collect trajectories from SearchR1 model on PaperSearchQA training data
# Step 1 of the experimental pipeline
#
# Prerequisites:
#   - PubMed 16M retrieval server running on port 8004
#   - SearchR1 model at /home/qianxiyu/models/SearchR1-qwen2.5-7b-em-ppo

set -euo pipefail

MODEL_PATH=${MODEL_PATH:-"/home/qianxiyu/models/SearchR1-qwen2.5-7b-em-ppo"}
DATA_PATH=${DATA_PATH:-"/ssd3/qianxiyu/data/papersearchqa/search_r1_format/train.parquet"}
RETRIEVER_URL=${RETRIEVER_URL:-"http://127.0.0.1:8004/retrieve"}
NUM_SAMPLES=${NUM_SAMPLES:-1000}
MAX_TURNS=${MAX_TURNS:-6}
TOPK=${TOPK:-3}
TEMPERATURE=${TEMPERATURE:-0.7}
OUTPUT=${OUTPUT:-"/ssd3/qianxiyu/data/papersearchqa/trajectories/train_trajectories.jsonl"}

cd "$(dirname "$0")/../../"

echo "========================================="
echo "  Trajectory Collection - PaperSearchQA"
echo "========================================="
echo "  Model: $MODEL_PATH"
echo "  Data:  $DATA_PATH"
echo "  Retriever: $RETRIEVER_URL (topk=$TOPK)"
echo "  Samples: $NUM_SAMPLES, Max turns: $MAX_TURNS"
echo "  Output: $OUTPUT"
echo "========================================="

mkdir -p "$(dirname "$OUTPUT")"

CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-"6"} python experiments/diagnostic/batch_inference.py \
    --model_path "$MODEL_PATH" \
    --data_path "$DATA_PATH" \
    --retriever_url "$RETRIEVER_URL" \
    --topk "$TOPK" \
    --num_samples "$NUM_SAMPLES" \
    --max_turns "$MAX_TURNS" \
    --max_new_tokens 512 \
    --temperature "$TEMPERATURE" \
    --output "$OUTPUT" \
    --seed 42
