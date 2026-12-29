#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TASK_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

IMAGE="${IMAGE:-my_ml_project}"
CONTAINER_NAME="${CONTAINER_NAME:-rl-intent}"
MODEL_DIR_HOST="${MODEL_DIR_HOST:-/home/qianxiyu/Qwen3-30B-A3B-Instruct-2507}"
HF_CACHE_HOST="${HF_CACHE_HOST:-/home/qianxiyu/.cache/huggingface}"
VLLM_CACHE_HOST="${VLLM_CACHE_HOST:-/home/qianxiyu/.cache/vllm}"
RAW_DATA_PATH_IN_CONTAINER="${RAW_DATA_PATH_IN_CONTAINER:-/workspace/task_root/ys_dialog_filter_assist_0227_pos.json}"

TRAINER_GPUS="${TRAINER_GPUS:-0,1,2,3}"
ROLLOUT_GPUS="${ROLLOUT_GPUS:-2,3}"
EVAL_GPUS="${EVAL_GPUS:-2,3}"
ROLLOUT_BACKEND="${ROLLOUT_BACKEND:-transformers}"
VLLM_TP_SIZE="${VLLM_TP_SIZE:-2}"
VLLM_DISABLE_CUSTOM_ALL_REDUCE="${VLLM_DISABLE_CUSTOM_ALL_REDUCE:-1}"
VLLM_GPU_MEMORY_UTILIZATION="${VLLM_GPU_MEMORY_UTILIZATION:-0.85}"
VLLM_MAX_MODEL_LEN="${VLLM_MAX_MODEL_LEN:-1024}"
VLLM_ENFORCE_EAGER="${VLLM_ENFORCE_EAGER:-True}"
NUM_GENERATIONS="${NUM_GENERATIONS:-2}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-32}"
MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-128}"
PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

list_used_ports() {
    python3 - <<'PY'
used = set()
for f in ('/proc/net/tcp', '/proc/net/tcp6'):
    try:
        with open(f) as fh:
            next(fh, None)
            for line in fh:
                parts = line.split()
                if len(parts) < 4 or parts[3] != '0A':
                    continue
                used.add(int(parts[1].split(':')[-1], 16))
    except Exception:
        pass
print(" ".join(str(p) for p in sorted(used)))
PY
}

pick_port() {
    local preferred="$1"
    local avoid="${2:-}"
    local used_list="$3"

    if [ -n "$preferred" ] && ! grep -qw "$preferred" <<<"$used_list" && [ "$preferred" != "$avoid" ]; then
        echo "$preferred"
        return 0
    fi

    for port in $(seq 8000 9000); do
        if ! grep -qw "$port" <<<"$used_list" && [ "$port" != "$avoid" ]; then
            echo "$port"
            return 0
        fi
    done

    echo "No free port found in [8000, 9000]" >&2
    exit 1
}

USED_PORTS="$(list_used_ports)"
VLLM_PORT="${VLLM_PORT:-$(pick_port 8500 "" "$USED_PORTS")}"
MASTER_PORT="${MASTER_PORT:-$(pick_port 8601 "$VLLM_PORT" "$USED_PORTS")}"
VLLM_HOST="${VLLM_HOST:-127.0.0.1}"
VLLM_BASE_URL="${VLLM_BASE_URL:-http://${VLLM_HOST}:${VLLM_PORT}}"

echo "[docker] image=$IMAGE container_name=$CONTAINER_NAME"
echo "[docker] trainer_gpus=$TRAINER_GPUS rollout_gpus=$ROLLOUT_GPUS eval_gpus=$EVAL_GPUS rollout_backend=$ROLLOUT_BACKEND vllm_disable_custom_all_reduce=$VLLM_DISABLE_CUSTOM_ALL_REDUCE"
echo "[docker] vllm_port=$VLLM_PORT master_port=$MASTER_PORT"

docker run -it --rm \
  --name "$CONTAINER_NAME" \
  --gpus all \
  --network host \
  --ipc=host \
  --shm-size=32g \
  -v "$SCRIPT_DIR:/workspace/rl_intent" \
  -v "$TASK_ROOT:/workspace/task_root" \
  -v "$MODEL_DIR_HOST:/models/Qwen3-30B-A3B-Instruct-2507" \
  -v "$HF_CACHE_HOST:/root/.cache/huggingface" \
  -v "$VLLM_CACHE_HOST:/root/.cache/vllm" \
  -e PROJECT_DIR=/workspace/rl_intent \
  -e MODEL_DIR=/models/Qwen3-30B-A3B-Instruct-2507 \
  -e RAW_DATA_PATH="$RAW_DATA_PATH_IN_CONTAINER" \
  -e OUTPUT_DIR=/workspace/rl_intent/checkpoints \
  -e TRAINER_GPUS="$TRAINER_GPUS" \
  -e ROLLOUT_GPUS="$ROLLOUT_GPUS" \
  -e EVAL_GPUS="$EVAL_GPUS" \
  -e ROLLOUT_BACKEND="$ROLLOUT_BACKEND" \
  -e VLLM_HOST="$VLLM_HOST" \
  -e VLLM_PORT="$VLLM_PORT" \
  -e VLLM_BASE_URL="$VLLM_BASE_URL" \
  -e VLLM_TP_SIZE="$VLLM_TP_SIZE" \
  -e VLLM_DISABLE_CUSTOM_ALL_REDUCE="$VLLM_DISABLE_CUSTOM_ALL_REDUCE" \
  -e VLLM_GPU_MEMORY_UTILIZATION="$VLLM_GPU_MEMORY_UTILIZATION" \
  -e VLLM_MAX_MODEL_LEN="$VLLM_MAX_MODEL_LEN" \
  -e VLLM_ENFORCE_EAGER="$VLLM_ENFORCE_EAGER" \
  -e MASTER_PORT="$MASTER_PORT" \
  -e NUM_GENERATIONS="$NUM_GENERATIONS" \
  -e MAX_NEW_TOKENS="$MAX_NEW_TOKENS" \
  -e MAX_PROMPT_LENGTH="$MAX_PROMPT_LENGTH" \
  -e PYTORCH_CUDA_ALLOC_CONF="$PYTORCH_CUDA_ALLOC_CONF" \
  -e PYTHONPATH=/workspace/rl_intent \
  -w /workspace/rl_intent \
  --entrypoint /bin/bash \
  "$IMAGE" \
  -lc "bash run_pipeline.sh"
