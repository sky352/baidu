#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

SOURCE_PARQUET="${SOURCE_PARQUET:-/ssd3/qianxiyu/data/papersearchqa/search_r1_format/train.parquet}"
SPLIT_DIR="${SPLIT_DIR:-/ssd3/qianxiyu/data/papersearchqa/complex_train_validation_20260415/fixed_eval_split_ge2full_20260415}"
OUTPUT_DIR="${OUTPUT_DIR:-$SPLIT_DIR/oracle_grpo_data}"

mkdir -p "$OUTPUT_DIR"

python papersearchqa_exp/data/filter_search_r1_parquet_by_questions.py \
  --input_parquet "$SOURCE_PARQUET" \
  --questions_jsonl "$SPLIT_DIR/train_ge2_500.jsonl" \
  --output_parquet "$OUTPUT_DIR/train_ge2_500.parquet"

python papersearchqa_exp/data/filter_search_r1_parquet_by_questions.py \
  --input_parquet "$SOURCE_PARQUET" \
  --questions_jsonl "$SPLIT_DIR/test_ge2_100.jsonl" \
  --output_parquet "$OUTPUT_DIR/val_ge2_100.parquet"
