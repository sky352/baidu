#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MODEL_PATH="${MODEL_PATH:-/home/qianxiyu/models/SearchR1-qwen2.5-7b-em-ppo}"
DATA_PATH="${DATA_PATH:-/ssd3/qianxiyu/data/papersearchqa/search_r1_format/test.parquet}"
RETRIEVER_URL="${RETRIEVER_URL:-http://127.0.0.1:8004/retrieve}"
TOPK="${TOPK:-3}"
MAX_TURNS="${MAX_TURNS:-6}"
TEMPERATURE="${TEMPERATURE:-0.0}"
NUM_SAMPLES="${NUM_SAMPLES:-999999999}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-512}"
OUTPUT="${OUTPUT:-/ssd3/qianxiyu/data/papersearchqa/eval/baseline_test_trajectories.jsonl}"

cd "$ROOT_DIR"
mkdir -p "$(dirname "$OUTPUT")"

echo "========================================="
echo "  PaperSearchQA Baseline Evaluation"
echo "========================================="
echo "  Model:      $MODEL_PATH"
echo "  Data:       $DATA_PATH"
echo "  Retriever:  $RETRIEVER_URL (topk=$TOPK)"
echo "  Max turns:  $MAX_TURNS"
echo "  Temperature:$TEMPERATURE"
echo "  Samples:    $NUM_SAMPLES"
echo "  Target:     Table 1 SearchR1 7B ~= 51.0%"
echo "  Output:     $OUTPUT"
echo "========================================="

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" python experiments/diagnostic/batch_inference.py \
    --model_path "$MODEL_PATH" \
    --data_path "$DATA_PATH" \
    --retriever_url "$RETRIEVER_URL" \
    --topk "$TOPK" \
    --num_samples "$NUM_SAMPLES" \
    --max_turns "$MAX_TURNS" \
    --max_new_tokens "$MAX_NEW_TOKENS" \
    --temperature "$TEMPERATURE" \
    --output "$OUTPUT" \
    --seed 42
