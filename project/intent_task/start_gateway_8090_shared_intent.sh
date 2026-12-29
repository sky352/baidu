#!/bin/bash
set -euo pipefail

# 8090 remains the public gateway. Requests are adapted to the shared 18191
# service, which routes car and jiazhuang work by prompt_id.
WORK_DIR="${WORK_DIR:-/ssd3/qianxiyu/project/intent_task}"
SERVICE_HOST="${SERVICE_HOST:-0.0.0.0}"
GATEWAY_PORT="${GATEWAY_PORT:-8090}"
CAR_BACKENDS="${CAR_BACKENDS:-http://127.0.0.1:18191}"
SHARED_INTENT_BACKEND="${SHARED_INTENT_BACKEND:-http://127.0.0.1:18191}"
PYTHON_BIN="${PYTHON_BIN:-/ssd3/qianxiyu/miniforge3/envs/vllm/bin/python}"
SHARED_INTENT_MAX_POLL_SECONDS="${SHARED_INTENT_MAX_POLL_SECONDS:-21600}"

cd "$WORK_DIR"

exec env \
    CAR_BACKENDS="$CAR_BACKENDS" \
    SHARED_INTENT_BACKEND_ENABLED=1 \
    SHARED_INTENT_BACKEND="$SHARED_INTENT_BACKEND" \
    SHARED_INTENT_MAX_POLL_SECONDS="$SHARED_INTENT_MAX_POLL_SECONDS" \
    GATEWAY_SERVICE_NAME="gateway-shared-intent" \
    GATEWAY_PORT_HINT="$GATEWAY_PORT" \
    "$PYTHON_BIN" -m uvicorn bos_gateway_single_gpu:app \
    --host "$SERVICE_HOST" --port "$GATEWAY_PORT"
