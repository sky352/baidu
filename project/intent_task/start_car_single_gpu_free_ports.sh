#!/bin/bash
set -euo pipefail

CONDA_ENV="${CONDA_ENV:-vllm}"
WORK_DIR="${WORK_DIR:-/home/qianxiyu/project/intent_task}"
SERVICE_HOST="${SERVICE_HOST:-0.0.0.0}"
PORT_RANGE_START="${PORT_RANGE_START:-8000}"
PORT_RANGE_END="${PORT_RANGE_END:-8080}"
GATEWAY_PORT="${GATEWAY_PORT:-8003}"
CAR_SERVICE_GPU_ID="${CAR_SERVICE_GPU_ID:-auto}"
CAR_DEFAULT_MODEL_PATH="${CAR_DEFAULT_MODEL_PATH:-/ssd3/qianxiyu/Qwen3-30B-A3B-Instruct-2507}"

echo "=========================================="
echo "汽车单卡服务启动"
echo "=========================================="
echo "WORK_DIR=$WORK_DIR"
echo "CONDA_ENV=$CONDA_ENV"
echo "PORT_RANGE=${PORT_RANGE_START}-${PORT_RANGE_END}"
echo "GATEWAY_PORT=$GATEWAY_PORT"
echo "CAR_SERVICE_GPU_ID=$CAR_SERVICE_GPU_ID"
echo "CAR_DEFAULT_MODEL_PATH=$CAR_DEFAULT_MODEL_PATH"
echo "=========================================="

cd "$WORK_DIR"
mkdir -p logs

# conda activate 阶段临时关闭 nounset，避免激活脚本读取未定义变量时报错
set +u
source /home/qianxiyu/miniforge3/bin/activate "$CONDA_ENV"
set -u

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
python - "$PORT_RANGE_START" "$PORT_RANGE_END" "$GATEWAY_PORT" <<'PY'
import socket
import sys

start = int(sys.argv[1])
end = int(sys.argv[2])
gateway_port = int(sys.argv[3])

def is_port_in_use(port: int) -> bool:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(0.2)
    try:
        return sock.connect_ex(("127.0.0.1", port)) == 0
    except OSError:
        return True
    else:
        sock.close()

def can_bind(port: int) -> bool:
    if is_port_in_use(port):
        return False

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind(("0.0.0.0", port))
    except OSError:
        return False
    else:
        return True
    finally:
        sock.close()

if not can_bind(gateway_port):
    sys.exit(2)

for port in range(start, end + 1):
    if port == gateway_port:
        continue
    if can_bind(port):
        print(port)
        sys.exit(0)

sys.exit(1)
PY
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
CAR_LOG="logs/${CAR_SERVICE_NAME}_port${CAR_SERVICE_PORT}.log"
GATEWAY_LOG="logs/gateway_single_gpu_port${GATEWAY_PORT}.log"

echo ""
echo "[1/2] 启动 car 单卡服务"
echo "  - service=$CAR_SERVICE_NAME gpu=$CAR_SERVICE_GPU_ID port=$CAR_SERVICE_PORT"
nohup env \
    CAR_SERVICE_NAME="$CAR_SERVICE_NAME" \
    CAR_SERVICE_PORT="$CAR_SERVICE_PORT" \
    CAR_SERVICE_GPU_ID="$CAR_SERVICE_GPU_ID" \
    CAR_DEFAULT_MODEL_PATH="$CAR_DEFAULT_MODEL_PATH" \
    uvicorn intent_service_single_gpu:app --host "$SERVICE_HOST" --port "$CAR_SERVICE_PORT" \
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
    uvicorn bos_gateway_single_gpu:app --host "$SERVICE_HOST" --port "$GATEWAY_PORT" \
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
