#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK_DIR="${WORK_DIR:-$(cd "$SCRIPT_DIR/.." && pwd)}"
DEPLOY_ENV_FILE="${DEPLOY_ENV_FILE:-$WORK_DIR/deploy.env}"
if [ -f "$DEPLOY_ENV_FILE" ]; then
    set -a
    # shellcheck disable=SC1090
    . "$DEPLOY_ENV_FILE"
    set +a
fi
PYTHON_ENV_DIR="${PYTHON_ENV_DIR:-$WORK_DIR/python_env}"
PYTHON_BIN="${PYTHON_BIN:-$PYTHON_ENV_DIR/bin/python}"
SERVICE_HOST="${SERVICE_HOST:-127.0.0.1}"
CAR_SERVICE_GPU_ID="${CAR_SERVICE_GPU_ID:-0}"
CAR_SERVICE_PORT="${CAR_SERVICE_PORT:-8090}"
GATEWAY_PORT="${GATEWAY_PORT:-8091}"
START_GATEWAY="${START_GATEWAY:-1}"
CAR_DEFAULT_MODEL_PATH="${CAR_DEFAULT_MODEL_PATH:-}"
CAR_RESIDENT_MAX_MODEL_LEN="${CAR_RESIDENT_MAX_MODEL_LEN:-8192}"
CAR_RESIDENT_GPU_MEMORY_UTILIZATION="${CAR_RESIDENT_GPU_MEMORY_UTILIZATION:-0.85}"

echo "=========================================="
echo "Resident car single-GPU service startup"
echo "=========================================="
echo "WORK_DIR=$WORK_DIR"
echo "PYTHON_ENV_DIR=$PYTHON_ENV_DIR"
echo "PYTHON_BIN=$PYTHON_BIN"
echo "CAR_SERVICE_GPU_ID=$CAR_SERVICE_GPU_ID"
echo "CAR_SERVICE_PORT=$CAR_SERVICE_PORT"
echo "GATEWAY_PORT=$GATEWAY_PORT"
echo "START_GATEWAY=$START_GATEWAY"
echo "CAR_DEFAULT_MODEL_PATH=$CAR_DEFAULT_MODEL_PATH"
echo "CAR_RESIDENT_MAX_MODEL_LEN=$CAR_RESIDENT_MAX_MODEL_LEN"
echo "CAR_RESIDENT_GPU_MEMORY_UTILIZATION=$CAR_RESIDENT_GPU_MEMORY_UTILIZATION"
echo "=========================================="

cd "$WORK_DIR"
mkdir -p runtime/logs

if [ ! -x "$PYTHON_BIN" ]; then
    echo "Python runtime not found or not executable: $PYTHON_BIN"
    echo "Please package python_env with build.sh or set PYTHON_BIN to a valid Python executable."
    exit 1
fi

if [ -z "$CAR_DEFAULT_MODEL_PATH" ] || [ ! -d "$CAR_DEFAULT_MODEL_PATH" ]; then
    echo "CAR_DEFAULT_MODEL_PATH must point to an existing local model directory"
    exit 1
fi

export PYTHONPATH="$WORK_DIR:$WORK_DIR/third_party${PYTHONPATH:+:$PYTHONPATH}"
export PATH="$(dirname "$PYTHON_BIN"):$PATH"

if [ -x "$PYTHON_ENV_DIR/bin/conda-unpack" ] && [ ! -f "$PYTHON_ENV_DIR/.conda_unpacked" ]; then
    "$PYTHON_ENV_DIR/bin/conda-unpack"
    touch "$PYTHON_ENV_DIR/.conda_unpacked"
fi

CAR_SERVICE_NAME="car-resident-gpu${CAR_SERVICE_GPU_ID}"
LOG_DIR="runtime/logs"
CAR_LOG="$LOG_DIR/${CAR_SERVICE_NAME}_port${CAR_SERVICE_PORT}.log"
GATEWAY_LOG="$LOG_DIR/gateway_resident_gpu${CAR_SERVICE_GPU_ID}_port${GATEWAY_PORT}.log"

echo ""
echo "[1/2] Starting resident car backend"
echo "  - service=$CAR_SERVICE_NAME gpu=$CAR_SERVICE_GPU_ID port=$CAR_SERVICE_PORT"
setsid nohup env \
    CUDA_VISIBLE_DEVICES="$CAR_SERVICE_GPU_ID" \
    CAR_SERVICE_NAME="$CAR_SERVICE_NAME" \
    CAR_SERVICE_PORT="$CAR_SERVICE_PORT" \
    CAR_SERVICE_GPU_ID="$CAR_SERVICE_GPU_ID" \
    CAR_DEFAULT_MODEL_PATH="$CAR_DEFAULT_MODEL_PATH" \
    CAR_RESIDENT_MAX_MODEL_LEN="$CAR_RESIDENT_MAX_MODEL_LEN" \
    CAR_RESIDENT_GPU_MEMORY_UTILIZATION="$CAR_RESIDENT_GPU_MEMORY_UTILIZATION" \
    "$PYTHON_BIN" -m uvicorn app.services.car.resident_gpu:app --host "$SERVICE_HOST" --port "$CAR_SERVICE_PORT" \
    >> "$CAR_LOG" 2>&1 < /dev/null &
CAR_PID=$!
echo "    pid=$CAR_PID"
echo "    log=$CAR_LOG"

if [ "$START_GATEWAY" = "1" ]; then
    echo ""
    echo "[2/2] Starting gateway for resident backend"
    echo "  - gateway_port=$GATEWAY_PORT"
    echo "  - car_backend=http://127.0.0.1:${CAR_SERVICE_PORT}"
    setsid nohup env \
        CAR_BACKENDS="http://127.0.0.1:${CAR_SERVICE_PORT}" \
        GATEWAY_SERVICE_NAME="gateway-resident-gpu${CAR_SERVICE_GPU_ID}" \
        GATEWAY_PORT_HINT="$GATEWAY_PORT" \
        "$PYTHON_BIN" -m uvicorn app.gateway.single_gpu:app --host "$SERVICE_HOST" --port "$GATEWAY_PORT" \
        >> "$GATEWAY_LOG" 2>&1 < /dev/null &
    GATEWAY_PID=$!
    echo "    pid=$GATEWAY_PID"
    echo "    log=$GATEWAY_LOG"
else
    GATEWAY_PID=""
fi

echo ""
echo "Backend loads the model during startup. Check readiness with:"
echo "  curl -sS http://127.0.0.1:${CAR_SERVICE_PORT}/health"
if [ "$START_GATEWAY" = "1" ]; then
    echo "  curl -sS http://127.0.0.1:${GATEWAY_PORT}/health"
fi
echo ""
echo "Logs:"
echo "  tail -f $CAR_LOG"
if [ "$START_GATEWAY" = "1" ]; then
    echo "  tail -f $GATEWAY_LOG"
fi
echo ""
echo "Stop:"
if [ "$START_GATEWAY" = "1" ]; then
    echo "  kill $CAR_PID $GATEWAY_PID"
else
    echo "  kill $CAR_PID"
fi
echo "=========================================="
