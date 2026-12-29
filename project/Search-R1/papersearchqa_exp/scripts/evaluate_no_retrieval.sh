#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MODEL_PATH="${MODEL_PATH:-/home/qianxiyu/models/Qwen2.5-7B-Instruct}"
DATA_PATH="${DATA_PATH:-/ssd3/qianxiyu/data/papersearchqa/search_r1_format/test.parquet}"
NUM_SAMPLES="${NUM_SAMPLES:-5000}"
BATCH_SIZE="${BATCH_SIZE:-8}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-256}"
TEMPERATURE="${TEMPERATURE:-0.0}"
OUTPUT="${OUTPUT:-/ssd3/qianxiyu/data/papersearchqa/eval/no_retrieval_qwen25_7b_instruct_test.jsonl}"
W_SEARCH="${W_SEARCH:-0.1}"
W_DOCS="${W_DOCS:-0.05}"
W_REASONING="${W_REASONING:-0.001}"

cd "$ROOT_DIR"
mkdir -p "$(dirname "$OUTPUT")"
export PYTHONPATH="$ROOT_DIR:${PYTHONPATH:-}"

echo "========================================="
echo "  PaperSearchQA No-Retrieval Baseline"
echo "========================================="
echo "  Model:      $MODEL_PATH"
echo "  Data:       $DATA_PATH"
echo "  Samples:    $NUM_SAMPLES"
echo "  Batch size: $BATCH_SIZE"
echo "  Temperature:$TEMPERATURE"
echo "  Cost wts:   search=$W_SEARCH docs=$W_DOCS reasoning=$W_REASONING"
echo "  Output:     $OUTPUT"
echo "========================================="

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4,5}" python papersearchqa_exp/evaluation/evaluate_no_retrieval.py \
    --model_path "$MODEL_PATH" \
    --data_path "$DATA_PATH" \
    --num_samples "$NUM_SAMPLES" \
    --hf_batch_size "$BATCH_SIZE" \
    --max_new_tokens "$MAX_NEW_TOKENS" \
    --temperature "$TEMPERATURE" \
    --output "$OUTPUT" \
    --w_search "$W_SEARCH" \
    --w_docs "$W_DOCS" \
    --w_reasoning "$W_REASONING" \
    --seed 42
