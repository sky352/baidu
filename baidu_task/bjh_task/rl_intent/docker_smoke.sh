#!/bin/bash
set -euo pipefail
export VLLM_HOST=127.0.0.1
export VLLM_PORT=18000
export VLLM_BASE_URL="http://${VLLM_HOST}:${VLLM_PORT}"
LOG_DIR="/workspace/rl_intent/docker_logs"
mkdir -p "$LOG_DIR"

CUDA_VISIBLE_DEVICES=1,2,3,4 trl vllm-serve --model "$MODEL_DIR" \
  --tensor-parallel-size 4 \
  --gpu-memory-utilization 0.6 \
  --max-model-len 1024 \
  --enforce-eager True \
  --trust-remote-code True \
  --host "$VLLM_HOST" \
  --port "$VLLM_PORT" \
  > "$LOG_DIR/vllm_smoke.log" 2>&1 &
VLLM_PID=$!
cleanup() { kill $VLLM_PID 2>/dev/null || true; }
trap cleanup EXIT

python - <<'PY'
import pathlib
import time
import urllib.request

url = "http://127.0.0.1:18000/health"
log_path = pathlib.Path("/workspace/rl_intent/docker_logs/vllm_smoke.log")
for i in range(1800):
    try:
        with urllib.request.urlopen(url, timeout=2) as r:
            if r.status == 200:
                print(f"vLLM ready: {url}")
                break
    except Exception:
        if i % 120 == 0 and log_path.exists():
            print("--- vLLM log tail ---")
            print("\n".join(log_path.read_text(errors="ignore").splitlines()[-20:]))
        time.sleep(2)
else:
    raise SystemExit("vLLM server did not become ready")
PY

CUDA_VISIBLE_DEVICES=0 python /workspace/rl_intent/train_grpo.py \
  --model_path "$MODEL_DIR" \
  --train_data /workspace/rl_intent/train.json \
  --val_data /workspace/rl_intent/val.json \
  --output_dir /workspace/rl_intent/checkpoints_smoke_docker \
  --num_train_epochs 1 \
  --max_steps 1 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 1 \
  --num_generations 1 \
  --learning_rate 1e-5 \
  --max_new_tokens 32 \
  --lora_r 16 \
  --lora_alpha 32 \
  --use_vllm \
  --vllm_mode server \
  --vllm_tensor_parallel_size 4 \
  --vllm_gpu_memory_utilization 0.6 \
  --vllm_max_model_length 1024 \
  --vllm_server_host "$VLLM_HOST" \
  --vllm_server_port "$VLLM_PORT" \
  --vllm_server_base_url "$VLLM_BASE_URL" \
  --torch_empty_cache_steps 1 \
  2>&1 | tee "$LOG_DIR/train_smoke.log"
