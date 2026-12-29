#!/bin/bash
set -euo pipefail

CONDA_ENV="${CONDA_ENV:-vllm}"
WORK_DIR="${WORK_DIR:-/ssd3/qianxiyu/project/intent_task}"
SERVICE_HOST="${SERVICE_HOST:-0.0.0.0}"
CAR_SERVICE_GPU_ID="${CAR_SERVICE_GPU_ID:-4}"
CAR_SERVICE_PORT="${CAR_SERVICE_PORT:-8090}"
GATEWAY_PORT="${GATEWAY_PORT:-8091}"
START_GATEWAY="${START_GATEWAY:-1}"
# 开启后，保持 8090/8091 网关入口不变，将 car 与 jiazhuang 请求统一转发到共享服务。
# 共享服务仍监听独立端口（默认 8096），避免与网关端口冲突。
SHARED_INTENT_BACKEND_ENABLED="${SHARED_INTENT_BACKEND_ENABLED:-0}"
SHARED_INTENT_BACKEND="${SHARED_INTENT_BACKEND:-http://127.0.0.1:8096}"
CAR_DEFAULT_MODEL_PATH="${CAR_DEFAULT_MODEL_PATH:-/ssd3/qianxiyu/Qwen3-30B-A3B-Instruct-2507}"
CAR_RESIDENT_MAX_MODEL_LEN="${CAR_RESIDENT_MAX_MODEL_LEN:-8192}"
CAR_RESIDENT_GPU_MEMORY_UTILIZATION="${CAR_RESIDENT_GPU_MEMORY_UTILIZATION:-0.85}"

echo "=========================================="
echo "Resident car single-GPU service startup"
echo "=========================================="
echo "WORK_DIR=$WORK_DIR"
echo "CONDA_ENV=$CONDA_ENV"
echo "CAR_SERVICE_GPU_ID=$CAR_SERVICE_GPU_ID"
echo "CAR_SERVICE_PORT=$CAR_SERVICE_PORT"
echo "GATEWAY_PORT=$GATEWAY_PORT"
echo "START_GATEWAY=$START_GATEWAY"
echo "SHARED_INTENT_BACKEND_ENABLED=$SHARED_INTENT_BACKEND_ENABLED"
echo "SHARED_INTENT_BACKEND=$SHARED_INTENT_BACKEND"
echo "CAR_DEFAULT_MODEL_PATH=$CAR_DEFAULT_MODEL_PATH"
echo "CAR_RESIDENT_MAX_MODEL_LEN=$CAR_RESIDENT_MAX_MODEL_LEN"
echo "CAR_RESIDENT_GPU_MEMORY_UTILIZATION=$CAR_RESIDENT_GPU_MEMORY_UTILIZATION"
echo "=========================================="

cd "$WORK_DIR"
mkdir -p logs

set +u
source /home/qianxiyu/miniforge3/bin/activate "$CONDA_ENV"
set -u

CAR_SERVICE_NAME="car-resident-gpu${CAR_SERVICE_GPU_ID}"
CAR_LOG="logs/${CAR_SERVICE_NAME}_port${CAR_SERVICE_PORT}.log"
GATEWAY_LOG="logs/gateway_resident_gpu${CAR_SERVICE_GPU_ID}_port${GATEWAY_PORT}.log"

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
    uvicorn intent_service_resident_gpu:app --host "$SERVICE_HOST" --port "$CAR_SERVICE_PORT" \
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
        SHARED_INTENT_BACKEND_ENABLED="$SHARED_INTENT_BACKEND_ENABLED" \
        SHARED_INTENT_BACKEND="$SHARED_INTENT_BACKEND" \
        GATEWAY_SERVICE_NAME="gateway-resident-gpu${CAR_SERVICE_GPU_ID}" \
        GATEWAY_PORT_HINT="$GATEWAY_PORT" \
        uvicorn bos_gateway_single_gpu:app --host "$SERVICE_HOST" --port "$GATEWAY_PORT" \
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
