#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

export PYTHONUNBUFFERED=1
export GATEWAY_SERVICE_NAME="${GATEWAY_SERVICE_NAME:-gateway-resident-gpu4}"
export GATEWAY_PORT_HINT="${GATEWAY_PORT_HINT:-8091}"
export CAR_BACKENDS="${CAR_BACKENDS:-http://127.0.0.1:8092}"

exec /home/qianxiyu/miniforge3/envs/vllm/bin/uvicorn \
  bos_gateway_single_gpu:app \
  --host 0.0.0.0 \
  --port 8091
