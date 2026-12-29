#!/bin/bash
set -euo pipefail
VLLM_HOST="${VLLM_HOST:-127.0.0.1}"
VLLM_PORT="${VLLM_PORT:-8501}"
VLLM_BASE_URL="${VLLM_BASE_URL:-http://${VLLM_HOST}:${VLLM_PORT}}"
ROLLOUT_GPUS="${ROLLOUT_GPUS:-1,2,3,4}"
TRAINER_GPUS="${TRAINER_GPUS:-0}"
VLLM_TP_SIZE="${VLLM_TP_SIZE:-4}"
VLLM_GPU_MEMORY_UTILIZATION="${VLLM_GPU_MEMORY_UTILIZATION:-0.6}"
VLLM_MAX_MODEL_LEN="${VLLM_MAX_MODEL_LEN:-1024}"
VLLM_ENFORCE_EAGER="${VLLM_ENFORCE_EAGER:-True}"
LOG_DIR="/workspace/rl_intent/docker_logs"
SMOKE_OUTPUT_DIR="${SMOKE_OUTPUT_DIR:-/workspace/rl_intent/checkpoints_smoke_docker}"
mkdir -p "$LOG_DIR"

CUDA_VISIBLE_DEVICES=$ROLLOUT_GPUS trl vllm-serve --model "$MODEL_DIR" \
  --tensor-parallel-size "$VLLM_TP_SIZE" \
  --gpu-memory-utilization "$VLLM_GPU_MEMORY_UTILIZATION" \
  --max-model-len "$VLLM_MAX_MODEL_LEN" \
  --enforce-eager "$VLLM_ENFORCE_EAGER" \
  --trust-remote-code True \
  --host "$VLLM_HOST" \
  --port "$VLLM_PORT" \
  > "$LOG_DIR/vllm_smoke.log" 2>&1 &
VLLM_PID=$!
cleanup() { kill $VLLM_PID 2>/dev/null || true; }
trap cleanup EXIT

python - <<'PY'
import os
import pathlib
import time
import urllib.request

url = os.environ.get("VLLM_BASE_URL", "http://127.0.0.1:8501") + "/health"
log_path = pathlib.Path("/workspace/rl_intent/docker_logs/vllm_smoke.log")
for i in range(600):
    try:
        with urllib.request.urlopen(url, timeout=2) as r:
            if r.status == 200:
                print(f"vLLM ready: {url}")
                break
    except Exception:
        if i % 30 == 0 and log_path.exists():
            print("--- vLLM log tail ---")
            print("\n".join(log_path.read_text(errors="ignore").splitlines()[-20:]))
        time.sleep(2)
else:
    raise SystemExit(f"vLLM server did not become ready: {url}")
PY

CUDA_VISIBLE_DEVICES=$TRAINER_GPUS python /workspace/rl_intent/train_grpo.py \
  --model_path "$MODEL_DIR" \
  --train_data /workspace/rl_intent/train.json \
  --val_data /workspace/rl_intent/val.json \
  --output_dir "$SMOKE_OUTPUT_DIR" \
  --num_train_epochs 1 \
  --max_steps 1 \
  --per_device_train_batch_size 2 \
  --gradient_accumulation_steps 1 \
  --num_generations 2 \
  --learning_rate 1e-5 \
  --max_new_tokens 32 \
  --lora_r 16 \
  --lora_alpha 32 \
  --use_vllm \
  --vllm_mode server \
  --vllm_tensor_parallel_size "$VLLM_TP_SIZE" \
  --vllm_gpu_memory_utilization "$VLLM_GPU_MEMORY_UTILIZATION" \
  --vllm_max_model_length "$VLLM_MAX_MODEL_LEN" \
  --vllm_server_host "$VLLM_HOST" \
  --vllm_server_port "$VLLM_PORT" \
  --vllm_server_base_url "$VLLM_BASE_URL" \
  --torch_empty_cache_steps 1 \
  2>&1 | tee "$LOG_DIR/train_smoke.log"
