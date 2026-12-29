#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="/ssd3/qianxiyu/task/prompt_opt"
VLLM_PYTHON="/ssd3/qianxiyu/miniforge3/envs/vllm/bin/python"
EMBEDDING_PYTHON="/ssd3/qianxiyu/miniforge3/envs/myenv/bin/python"
SELECTION_CONFIG="${PROJECT_DIR}/data_selection/configs/finance_p1_selection.json"
OUTPUT_DIR="${PROJECT_DIR}/data_selection_out/finance_p1_v2_temporal_bge"

"${VLLM_PYTHON}" "${PROJECT_DIR}/data_selection/build_finance_p1_master.py" \
  --output "${OUTPUT_DIR}/p1_master.jsonl" \
  --stats-output "${OUTPUT_DIR}/p1_master_stats.json" \
  --workers 4

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" \
  "${EMBEDDING_PYTHON}" \
  "${PROJECT_DIR}/data_selection/select_finance_p1_coreset.py" \
  --config "${SELECTION_CONFIG}"

"${EMBEDDING_PYTHON}" \
  "${PROJECT_DIR}/data_selection/validate_finance_p1_outputs.py" \
  --output-dir "${OUTPUT_DIR}"
