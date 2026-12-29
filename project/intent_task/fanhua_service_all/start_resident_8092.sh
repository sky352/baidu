#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

export PYTHONUNBUFFERED=1
export CAR_SERVICE_GPU_ID="${CAR_SERVICE_GPU_ID:-4}"
export CAR_SERVICE_NAME="${CAR_SERVICE_NAME:-car-resident-gpu4}"
export CAR_SERVICE_PORT="${CAR_SERVICE_PORT:-8092}"
export CAR_DEFAULT_MODEL_PATH="${CAR_DEFAULT_MODEL_PATH:-/ssd3/qianxiyu/Qwen3-30B-A3B-Instruct-2507}"
export CAR_RESIDENT_MAX_MODEL_LEN="${CAR_RESIDENT_MAX_MODEL_LEN:-8192}"
export CAR_RESIDENT_GPU_MEMORY_UTILIZATION="${CAR_RESIDENT_GPU_MEMORY_UTILIZATION:-0.85}"
export CAR_ENFORCE_EAGER="${CAR_ENFORCE_EAGER:-1}"
export CAR_INTENT_CACHE_PATH="${CAR_INTENT_CACHE_PATH:-$(pwd)/cache/car_intent_query_cache.pkl}"
export CAR_INTENT_CACHE_DB_PATH="${CAR_INTENT_CACHE_DB_PATH:-$(pwd)/cache/car_intent_query_cache.db}"

exec /home/qianxiyu/miniforge3/envs/vllm/bin/uvicorn \
  intent_service_resident_gpu:app \
  --host 0.0.0.0 \
  --port 8092
