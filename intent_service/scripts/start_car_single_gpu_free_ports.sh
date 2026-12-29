#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
WORK_DIR="${WORK_DIR:-$ROOT_DIR}"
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
PORT_RANGE_START="${PORT_RANGE_START:-8000}"
PORT_RANGE_END="${PORT_RANGE_END:-8080}"
GATEWAY_PORT="${GATEWAY_PORT:-8003}"
CAR_SERVICE_GPU_ID="${CAR_SERVICE_GPU_ID:-auto}"
CAR_DEFAULT_MODEL_PATH="${CAR_DEFAULT_MODEL_PATH:-}"
LOG_DIR="${LOG_DIR:-$WORK_DIR/runtime/logs}"
RUNTIME_TMP_DIR="${RUNTIME_TMP_DIR:-$WORK_DIR/runtime/tmp}"
LOCAL_OUTPUT_ROOT="${LOCAL_OUTPUT_ROOT:-$WORK_DIR/runtime/output}"
CAR_GPU_LEASE_FILE="${CAR_GPU_LEASE_FILE:-$RUNTIME_TMP_DIR/car_single_gpu_leases.json}"

echo "=========================================="
echo "汽车单卡服务启动"
echo "=========================================="
echo "WORK_DIR=$WORK_DIR"
echo "PYTHON_ENV_DIR=$PYTHON_ENV_DIR"
echo "PYTHON_BIN=$PYTHON_BIN"
echo "PORT_RANGE=${PORT_RANGE_START}-${PORT_RANGE_END}"
echo "GATEWAY_PORT=$GATEWAY_PORT"
echo "CAR_SERVICE_GPU_ID=$CAR_SERVICE_GPU_ID"
echo "CAR_DEFAULT_MODEL_PATH=$CAR_DEFAULT_MODEL_PATH"
echo "=========================================="

cd "$WORK_DIR"
mkdir -p "$LOG_DIR" "$RUNTIME_TMP_DIR" "$LOCAL_OUTPUT_ROOT"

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

if [ "$PORT_RANGE_END" -lt "$PORT_RANGE_START" ]; then
    echo "端口范围非法: ${PORT_RANGE_START}-${PORT_RANGE_END}"
    exit 1
fi

if [ "$GATEWAY_PORT" -lt "$PORT_RANGE_START" ] || [ "$GATEWAY_PORT" -gt "$PORT_RANGE_END" ]; then
    echo "GATEWAY_PORT=$GATEWAY_PORT 不在 ${PORT_RANGE_START}-${PORT_RANGE_END} 范围内"
    exit 1
fi

set +e
SELECTED_PORTS_RAW="$(
    "$PYTHON_BIN" "$SCRIPT_DIR/select_free_port.py" \
        --start "$PORT_RANGE_START" \
        --end "$PORT_RANGE_END" \
        --reserved "$GATEWAY_PORT"
)"
py_status=$?
set -e

SELECTED_PORTS=()
if [ -n "$SELECTED_PORTS_RAW" ]; then
    mapfile -t SELECTED_PORTS <<< "$SELECTED_PORTS_RAW"
fi

if [ "$py_status" -eq 2 ]; then
    echo "固定 gateway 端口 $GATEWAY_PORT 已被占用，请换一个 GATEWAY_PORT"
    exit 1
fi

if [ "$py_status" -ne 0 ] || [ "${#SELECTED_PORTS[@]}" -ne 1 ]; then
    echo "在 ${PORT_RANGE_START}-${PORT_RANGE_END} 内未找到 car 服务可用端口"
    exit 1
fi

CAR_SERVICE_PORT="${SELECTED_PORTS[0]}"
CAR_BACKEND_URL="http://127.0.0.1:${CAR_SERVICE_PORT}"

if [ "$CAR_SERVICE_GPU_ID" = "auto" ]; then
    CAR_SERVICE_NAME="car-single-auto"
else
    CAR_SERVICE_NAME="car-gpu${CAR_SERVICE_GPU_ID}-single"
fi
GATEWAY_SERVICE_NAME="${GATEWAY_SERVICE_NAME:-gateway-single-gpu}"
CAR_LOG="$LOG_DIR/${CAR_SERVICE_NAME}_port${CAR_SERVICE_PORT}.log"
GATEWAY_LOG="$LOG_DIR/gateway_single_gpu_port${GATEWAY_PORT}.log"

echo ""
echo "[1/2] 启动 car 单卡服务"
echo "  - service=$CAR_SERVICE_NAME gpu=$CAR_SERVICE_GPU_ID port=$CAR_SERVICE_PORT"
nohup env \
    CAR_SERVICE_NAME="$CAR_SERVICE_NAME" \
    CAR_SERVICE_PORT="$CAR_SERVICE_PORT" \
    CAR_SERVICE_GPU_ID="$CAR_SERVICE_GPU_ID" \
    CAR_GPU_LEASE_FILE="$CAR_GPU_LEASE_FILE" \
    CAR_DEFAULT_MODEL_PATH="$CAR_DEFAULT_MODEL_PATH" \
    LOCAL_OUTPUT_ROOT="$LOCAL_OUTPUT_ROOT" \
    "$PYTHON_BIN" -m uvicorn app.services.car.single_gpu:app --host "$SERVICE_HOST" --port "$CAR_SERVICE_PORT" \
    > "$CAR_LOG" 2>&1 &
CAR_PID=$!
echo "    pid=$CAR_PID"

sleep 2

echo ""
echo "[2/2] 启动单卡专用 gateway"
echo "  - gateway_port=$GATEWAY_PORT"
echo "  - car_backend=$CAR_BACKEND_URL"
nohup env \
    CAR_BACKENDS="$CAR_BACKEND_URL" \
    GATEWAY_SERVICE_NAME="$GATEWAY_SERVICE_NAME" \
    GATEWAY_PORT_HINT="$GATEWAY_PORT" \
    LOCAL_OUTPUT_ROOT="$LOCAL_OUTPUT_ROOT" \
    "$PYTHON_BIN" -m uvicorn app.gateway.single_gpu:app --host "$SERVICE_HOST" --port "$GATEWAY_PORT" \
    > "$GATEWAY_LOG" 2>&1 &
GATEWAY_PID=$!
echo "    pid=$GATEWAY_PID"

echo ""
echo "=========================================="
echo "健康检查"
echo "=========================================="
sleep 2

if curl -fsS "http://127.0.0.1:${CAR_SERVICE_PORT}/health" > /dev/null; then
    echo "car service ok: http://127.0.0.1:${CAR_SERVICE_PORT}"
else
    echo "car service failed: http://127.0.0.1:${CAR_SERVICE_PORT}"
fi

if curl -fsS "http://127.0.0.1:${GATEWAY_PORT}/health" > /dev/null; then
    echo "gateway ok: http://127.0.0.1:${GATEWAY_PORT}"
else
    echo "gateway failed: http://127.0.0.1:${GATEWAY_PORT}"
fi

echo ""
echo "=========================================="
echo "使用说明"
echo "=========================================="
echo "car service:"
echo "  $CAR_BACKEND_URL"
echo "gateway:"
echo "  http://127.0.0.1:${GATEWAY_PORT}"
echo ""
echo "查看日志:"
echo "  tail -f $CAR_LOG"
echo "  tail -f $GATEWAY_LOG"
echo ""
echo "停止服务:"
echo "  kill $CAR_PID $GATEWAY_PID"
echo "=========================================="
