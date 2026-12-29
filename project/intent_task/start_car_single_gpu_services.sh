#!/bin/bash
set -euo pipefail

CONDA_ENV="${CONDA_ENV:-vllm}"
WORK_DIR="${WORK_DIR:-/home/qianxiyu/project/intent_task}"
SERVICE_HOST="${SERVICE_HOST:-0.0.0.0}"
GATEWAY_PORT="${GATEWAY_PORT:-8002}"
CAR_SERVICE_BASE_PORT="${CAR_SERVICE_BASE_PORT:-8012}"
CAR_SERVICE_GPU_IDS="${CAR_SERVICE_GPU_IDS:-0,1,2,3}"
CAR_SERVICE_MAX_INSTANCES="${CAR_SERVICE_MAX_INSTANCES:-4}"
CAR_DEFAULT_MODEL_PATH="${CAR_DEFAULT_MODEL_PATH:-/ssd3/qianxiyu/Qwen3-30B-A3B-Instruct-2507}"

echo "=========================================="
echo "汽车意向单卡服务集群启动"
echo "=========================================="
echo "WORK_DIR=$WORK_DIR"
echo "CONDA_ENV=$CONDA_ENV"
echo "GATEWAY_PORT=$GATEWAY_PORT"
echo "CAR_SERVICE_BASE_PORT=$CAR_SERVICE_BASE_PORT"
echo "CAR_SERVICE_GPU_IDS=$CAR_SERVICE_GPU_IDS"
echo "CAR_DEFAULT_MODEL_PATH=$CAR_DEFAULT_MODEL_PATH"
echo "=========================================="

cd "$WORK_DIR"
mkdir -p logs

# conda 的 activate 脚本里会访问某些可能未定义的工具链变量；
# 当前脚本启用了 `set -u`，这里临时关闭，激活完成后再恢复。
set +u
source ~/miniforge3/bin/activate "$CONDA_ENV"
set -u

IFS=',' read -r -a RAW_GPU_IDS <<< "$CAR_SERVICE_GPU_IDS"
GPU_IDS=()
for raw_gpu in "${RAW_GPU_IDS[@]}"; do
    gpu="$(echo "$raw_gpu" | xargs)"
    if [ -n "$gpu" ]; then
        GPU_IDS+=("$gpu")
    fi
done

if [ "${#GPU_IDS[@]}" -eq 0 ]; then
    echo "未解析到可用 GPU，请检查 CAR_SERVICE_GPU_IDS"
    exit 1
fi

if [ "${#GPU_IDS[@]}" -gt "$CAR_SERVICE_MAX_INSTANCES" ]; then
    echo "实例数 ${#GPU_IDS[@]} 超过上限 $CAR_SERVICE_MAX_INSTANCES"
    exit 1
fi

CAR_BACKENDS=()
CAR_PIDS=()

echo ""
echo "[1/2] 启动单卡 car 服务实例"
for idx in "${!GPU_IDS[@]}"; do
    gpu="${GPU_IDS[$idx]}"
    port=$((CAR_SERVICE_BASE_PORT + idx))
    service_name="car-gpu${gpu}"
    log_file="logs/${service_name}_port${port}.log"

    echo "  - service=$service_name gpu=$gpu port=$port log=$log_file"
    nohup env \
        CAR_SERVICE_NAME="$service_name" \
        CAR_SERVICE_PORT="$port" \
        CAR_SERVICE_GPU_ID="$gpu" \
        CAR_DEFAULT_MODEL_PATH="$CAR_DEFAULT_MODEL_PATH" \
        uvicorn intent_service_single_gpu:app --host "$SERVICE_HOST" --port "$port" \
        > "$log_file" 2>&1 &

    pid=$!
    CAR_PIDS+=("$pid")
    CAR_BACKENDS+=("http://127.0.0.1:${port}")
    echo "    pid=$pid"
    sleep 1
done

CAR_BACKENDS_ENV="$(IFS=,; echo "${CAR_BACKENDS[*]}")"
GATEWAY_LOG="logs/gateway_round_robin.log"

echo ""
echo "[2/2] 启动 gateway"
echo "  - CAR_BACKENDS=$CAR_BACKENDS_ENV"
nohup env CAR_BACKENDS="$CAR_BACKENDS_ENV" \
    uvicorn bos_gateway:app --host "$SERVICE_HOST" --port "$GATEWAY_PORT" \
    > "$GATEWAY_LOG" 2>&1 &
GATEWAY_PID=$!
echo "    pid=$GATEWAY_PID"

echo ""
echo "=========================================="
echo "健康检查"
echo "=========================================="

sleep 2

for idx in "${!GPU_IDS[@]}"; do
    gpu="${GPU_IDS[$idx]}"
    port=$((CAR_SERVICE_BASE_PORT + idx))
    if curl -fsS "http://127.0.0.1:${port}/health" > /dev/null; then
        echo "car service ok: gpu=$gpu port=$port"
    else
        echo "car service failed: gpu=$gpu port=$port"
    fi
done

if curl -fsS "http://127.0.0.1:${GATEWAY_PORT}/health" > /dev/null; then
    echo "gateway ok: port=$GATEWAY_PORT"
else
    echo "gateway failed: port=$GATEWAY_PORT"
fi

echo ""
echo "=========================================="
echo "使用说明"
echo "=========================================="
echo "gateway:"
echo "  http://127.0.0.1:${GATEWAY_PORT}"
echo ""
echo "car backends:"
for backend in "${CAR_BACKENDS[@]}"; do
    echo "  $backend"
done
echo ""
echo "查看日志:"
for idx in "${!GPU_IDS[@]}"; do
    gpu="${GPU_IDS[$idx]}"
    port=$((CAR_SERVICE_BASE_PORT + idx))
    echo "  tail -f logs/car-gpu${gpu}_port${port}.log"
done
echo "  tail -f $GATEWAY_LOG"
echo ""
echo "停止服务:"
echo "  kill ${CAR_PIDS[*]} $GATEWAY_PID"
echo "=========================================="
