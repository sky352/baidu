#!/bin/bash
set -euo pipefail

CONDA_ENV="${CONDA_ENV:-vllm}"
WORK_DIR="${WORK_DIR:-/home/qianxiyu/project/intent_task}"
SERVICE_HOST="${SERVICE_HOST:-0.0.0.0}"
PORT_RANGE_START="${PORT_RANGE_START:-8000}"
PORT_RANGE_END="${PORT_RANGE_END:-8080}"
GATEWAY_PORT="${GATEWAY_PORT:-8003}"
CAR_SERVICE_INSTANCES="${CAR_SERVICE_INSTANCES:-4}"
CAR_SERVICE_GPU_ID="${CAR_SERVICE_GPU_ID:-auto}"
CAR_DEFAULT_MODEL_PATH="${CAR_DEFAULT_MODEL_PATH:-/ssd3/qianxiyu/Qwen3-30B-A3B-Instruct-2507}"
GATEWAY_SERVICE_NAME="${GATEWAY_SERVICE_NAME:-gateway-multi-auto-gpu}"

echo "=========================================="
echo "汽车多实例自动选卡服务启动"
echo "=========================================="
echo "WORK_DIR=$WORK_DIR"
echo "CONDA_ENV=$CONDA_ENV"
echo "PORT_RANGE=${PORT_RANGE_START}-${PORT_RANGE_END}"
echo "GATEWAY_PORT=$GATEWAY_PORT"
echo "CAR_SERVICE_INSTANCES=$CAR_SERVICE_INSTANCES"
echo "CAR_SERVICE_GPU_ID=$CAR_SERVICE_GPU_ID"
echo "CAR_DEFAULT_MODEL_PATH=$CAR_DEFAULT_MODEL_PATH"
echo "=========================================="

cd "$WORK_DIR"
mkdir -p logs

set +u
source ~/miniforge3/bin/activate "$CONDA_ENV"
set -u

if [ "$PORT_RANGE_END" -lt "$PORT_RANGE_START" ]; then
    echo "端口范围非法: ${PORT_RANGE_START}-${PORT_RANGE_END}"
    exit 1
fi

if [ "$CAR_SERVICE_INSTANCES" -le 0 ]; then
    echo "CAR_SERVICE_INSTANCES 必须大于 0"
    exit 1
fi

if [ "$GATEWAY_PORT" -lt "$PORT_RANGE_START" ] || [ "$GATEWAY_PORT" -gt "$PORT_RANGE_END" ]; then
    echo "GATEWAY_PORT=$GATEWAY_PORT 不在 ${PORT_RANGE_START}-${PORT_RANGE_END} 范围内"
    exit 1
fi

set +e
SELECTED_SERVICE_PORTS_RAW="$(
python - "$PORT_RANGE_START" "$PORT_RANGE_END" "$GATEWAY_PORT" "$CAR_SERVICE_INSTANCES" <<'PY'
import socket
import sys

start = int(sys.argv[1])
end = int(sys.argv[2])
gateway_port = int(sys.argv[3])
need = int(sys.argv[4])

def is_port_in_use(port: int) -> bool:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(0.2)
    try:
        return sock.connect_ex(("127.0.0.1", port)) == 0
    except OSError:
        return True
    finally:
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

picked = []
for port in range(start, end + 1):
    if port == gateway_port:
        continue
    if can_bind(port):
        picked.append(port)
        if len(picked) == need:
            print("\n".join(str(p) for p in picked))
            sys.exit(0)

sys.exit(1)
PY
)"
py_status=$?
set -e

SELECTED_SERVICE_PORTS=()
if [ -n "$SELECTED_SERVICE_PORTS_RAW" ]; then
    mapfile -t SELECTED_SERVICE_PORTS <<< "$SELECTED_SERVICE_PORTS_RAW"
fi

if [ "$py_status" -eq 2 ]; then
    echo "固定 gateway 端口 $GATEWAY_PORT 已被占用，请换一个 GATEWAY_PORT"
    exit 1
fi

if [ "$py_status" -ne 0 ] || [ "${#SELECTED_SERVICE_PORTS[@]}" -ne "$CAR_SERVICE_INSTANCES" ]; then
    echo "在 ${PORT_RANGE_START}-${PORT_RANGE_END} 内未找到足够的 car 服务端口"
    exit 1
fi

CAR_BACKENDS=()
CAR_PIDS=()

echo ""
echo "[1/2] 启动 car 多实例"
for idx in "${!SELECTED_SERVICE_PORTS[@]}"; do
    port="${SELECTED_SERVICE_PORTS[$idx]}"
    instance_no=$((idx + 1))
    if [ "$CAR_SERVICE_GPU_ID" = "auto" ]; then
        service_name="car-auto-${instance_no}"
    else
        service_name="car-gpu${CAR_SERVICE_GPU_ID}-${instance_no}"
    fi
    log_file="logs/${service_name}_port${port}.log"

    echo "  - service=$service_name gpu_selector=$CAR_SERVICE_GPU_ID port=$port"
    nohup env \
        CAR_SERVICE_NAME="$service_name" \
        CAR_SERVICE_PORT="$port" \
        CAR_SERVICE_GPU_ID="$CAR_SERVICE_GPU_ID" \
        CAR_DEFAULT_MODEL_PATH="$CAR_DEFAULT_MODEL_PATH" \
        uvicorn intent_service_single_gpu:app --host "$SERVICE_HOST" --port "$port" \
        > "$log_file" 2>&1 &

    pid=$!
    CAR_PIDS+=("$pid")
    CAR_BACKENDS+=("http://127.0.0.1:${port}")
    echo "    pid=$pid log=$log_file"
    sleep 1
done

CAR_BACKENDS_ENV="$(IFS=,; echo "${CAR_BACKENDS[*]}")"
GATEWAY_LOG="logs/gateway_multi_auto_gpu_port${GATEWAY_PORT}.log"

echo ""
echo "[2/2] 启动 gateway"
echo "  - gateway_port=$GATEWAY_PORT"
echo "  - car_backends=$CAR_BACKENDS_ENV"
nohup env \
    CAR_BACKENDS="$CAR_BACKENDS_ENV" \
    GATEWAY_SERVICE_NAME="$GATEWAY_SERVICE_NAME" \
    GATEWAY_PORT_HINT="$GATEWAY_PORT" \
    uvicorn bos_gateway_single_gpu:app --host "$SERVICE_HOST" --port "$GATEWAY_PORT" \
    > "$GATEWAY_LOG" 2>&1 &
GATEWAY_PID=$!
echo "    pid=$GATEWAY_PID log=$GATEWAY_LOG"

echo ""
echo "=========================================="
echo "健康检查"
echo "=========================================="
sleep 3

for idx in "${!SELECTED_SERVICE_PORTS[@]}"; do
    port="${SELECTED_SERVICE_PORTS[$idx]}"
    if curl -fsS "http://127.0.0.1:${port}/health" > /dev/null; then
        echo "car service ok: http://127.0.0.1:${port}"
    else
        echo "car service failed: http://127.0.0.1:${port}"
    fi
done

if curl -fsS "http://127.0.0.1:${GATEWAY_PORT}/health" > /dev/null; then
    echo "gateway ok: http://127.0.0.1:${GATEWAY_PORT}"
else
    echo "gateway failed: http://127.0.0.1:${GATEWAY_PORT}"
fi

echo ""
echo "=========================================="
echo "使用说明"
echo "=========================================="
echo "gateway:"
echo "  http://127.0.0.1:${GATEWAY_PORT}"
echo "car backends:"
for backend in "${CAR_BACKENDS[@]}"; do
    echo "  $backend"
done
echo ""
echo "查看日志:"
for idx in "${!SELECTED_SERVICE_PORTS[@]}"; do
    port="${SELECTED_SERVICE_PORTS[$idx]}"
    instance_no=$((idx + 1))
    if [ "$CAR_SERVICE_GPU_ID" = "auto" ]; then
        service_name="car-auto-${instance_no}"
    else
        service_name="car-gpu${CAR_SERVICE_GPU_ID}-${instance_no}"
    fi
    echo "  tail -f logs/${service_name}_port${port}.log"
done
echo "  tail -f $GATEWAY_LOG"
echo ""
echo "停止服务:"
echo "  kill ${CAR_PIDS[*]} $GATEWAY_PID"
echo "=========================================="
