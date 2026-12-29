#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="/ssd3/qianxiyu/task/prompt_opt"
VLLM_PYTHON="/ssd3/qianxiyu/miniforge3/envs/vllm/bin/python"
P2_DIR="${PROJECT_DIR}/data_selection_out/finance_p2_v3_temporal"
P2_INPUT="${P2_DIR}/label_map_v2_security_events15_day7.jsonl"
P2_VALIDATION_DIR="${PROJECT_DIR}/data_selection_out/finance_p2_v3_temporal_validation"

"${VLLM_PYTHON}" "${PROJECT_DIR}/data_selection/build_finance_p1_master.py" \
  --label-map /ssd3/qianxiyu/tmp_bos_download/test_data/label_map_v2.json \
  --output "${P2_INPUT}" \
  --stats-output "${P2_DIR}/label_map_v2_security_events15_day7_stats.json" \
  --data-source test_data_label_map_v2_temporal_p2

"${VLLM_PYTHON}" "${PROJECT_DIR}/data_selection/split_finance_p2_validation.py" \
  --input "${P2_INPUT}" \
  --out-dir "${P2_VALIDATION_DIR}" \
  --dev-ratio 0.5 \
  --seed 42
