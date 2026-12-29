#!/bin/bash
# 完整执行流程
set -euo pipefail
BASE_MODEL="${MODEL_DIR:-/home/qianxiyu/Qwen3-30B-A3B-Instruct-2507}"
TASK_DIR="${PROJECT_DIR:-/home/qianxiyu/task/call_analyse_task/rl_intent}"
CKPT_DIR="${OUTPUT_DIR:-$TASK_DIR/checkpoints}"
MERGED_DIR="${MERGED_DIR:-$CKPT_DIR/final_merged}"
TRAINER_GPUS="${TRAINER_GPUS:-0,1}"
ROLLOUT_GPUS="${ROLLOUT_GPUS:-2,3,4,5}"
EVAL_GPUS="${EVAL_GPUS:-2,3}"
VLLM_HOST="${VLLM_HOST:-127.0.0.1}"
VLLM_PORT="${VLLM_PORT:-8500}"
VLLM_BASE_URL="${VLLM_BASE_URL:-http://${VLLM_HOST}:${VLLM_PORT}}"
VLLM_GPU_MEMORY_UTILIZATION="${VLLM_GPU_MEMORY_UTILIZATION:-0.8}"
VLLM_MAX_MODEL_LEN="${VLLM_MAX_MODEL_LEN:-1024}"
VLLM_ENFORCE_EAGER="${VLLM_ENFORCE_EAGER:-True}"
IFS=, read -ra TRAINER_GPU_ARR <<< "$TRAINER_GPUS"
TRAINER_NPROC="${TRAINER_NPROC:-${#TRAINER_GPU_ARR[@]}}"
IFS=, read -ra ROLLOUT_GPU_ARR <<< "$ROLLOUT_GPUS"
VLLM_TP_SIZE="${VLLM_TP_SIZE:-${#ROLLOUT_GPU_ARR[@]}}"
EVAL_TP_SIZE="${EVAL_TP_SIZE:-2}"

echo "===== Step 1: 准备数据 ====="
python3 $TASK_DIR/data_prepare.py

echo "===== Step 2: 评估基础模型（baseline）====="
CUDA_VISIBLE_DEVICES=$EVAL_GPUS python3 $TASK_DIR/evaluate.py \
    --model_path $BASE_MODEL \
    --val_data $TASK_DIR/val.json \
    --output $TASK_DIR/eval_base.json \
    --tp_size ${EVAL_TP_SIZE}

echo "===== Step 3: GRPO 强化学习训练 ====="
mkdir -p $TASK_DIR/docker_logs
CUDA_VISIBLE_DEVICES=$ROLLOUT_GPUS trl vllm-serve --model $BASE_MODEL \
    --tensor-parallel-size $VLLM_TP_SIZE \
    --gpu-memory-utilization $VLLM_GPU_MEMORY_UTILIZATION \
    --max-model-len $VLLM_MAX_MODEL_LEN \
    --enforce-eager $VLLM_ENFORCE_EAGER \
    --trust-remote-code True \
    --host $VLLM_HOST \
    --port $VLLM_PORT > $TASK_DIR/docker_logs/vllm_pipeline.log 2>&1 &
VLLM_PID=$!
cleanup() {
    kill $VLLM_PID 2>/dev/null || true
}
trap cleanup EXIT

python3 - <<PY
import pathlib
import time
import urllib.request

url = "${VLLM_BASE_URL}/health"
log_path = pathlib.Path("${TASK_DIR}/docker_logs/vllm_pipeline.log")
for i in range(300):
    try:
        with urllib.request.urlopen(url, timeout=2) as response:
            if response.status == 200:
                print(f"vLLM server is ready: {url}")
                break
    except Exception:
        if i % 30 == 0 and log_path.exists():
            print("--- vLLM pipeline log tail ---")
            print("\n".join(log_path.read_text(errors="ignore").splitlines()[-20:]))
        time.sleep(2)
else:
    raise SystemExit(f"vLLM server did not become ready: {url}")
PY

CUDA_VISIBLE_DEVICES=$TRAINER_GPUS accelerate launch --num_processes $TRAINER_NPROC \
    $TASK_DIR/train_grpo.py \
    --model_path $BASE_MODEL \
    --train_data $TASK_DIR/train.json \
    --val_data $TASK_DIR/val.json \
    --output_dir $CKPT_DIR \
    --num_train_epochs 3 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 4 \
    --num_generations 2 \
    --use_4bit \
    --learning_rate 1e-5 \
    --lora_r 16 \
    --lora_alpha 32 \
    --use_vllm \
    --vllm_mode server \
    --vllm_tensor_parallel_size $VLLM_TP_SIZE \
    --vllm_gpu_memory_utilization $VLLM_GPU_MEMORY_UTILIZATION \
    --vllm_max_model_length $VLLM_MAX_MODEL_LEN \
    --vllm_server_host $VLLM_HOST \
    --vllm_server_port $VLLM_PORT \
    --vllm_server_base_url $VLLM_BASE_URL \
    --torch_empty_cache_steps 1

kill $VLLM_PID
trap - EXIT

echo "===== Step 4: 合并 LoRA 权重 ====="
LATEST_CKPT=$(python3 - <<PY
from pathlib import Path
ckpts = sorted(Path("$CKPT_DIR").glob("checkpoint-*"), key=lambda p: p.name)
print(ckpts[-1] if ckpts else "")
PY
)
if [ -z "$LATEST_CKPT" ]; then
    echo "No checkpoint found in $CKPT_DIR" >&2
    exit 1
fi
echo "Using checkpoint: $LATEST_CKPT"
python3 $TASK_DIR/merge_lora.py \
    --base_model $BASE_MODEL \
    --lora_path $LATEST_CKPT \
    --output $MERGED_DIR

echo "===== Step 5: 评估 RL 微调后模型 ====="
CUDA_VISIBLE_DEVICES=$EVAL_GPUS python $TASK_DIR/evaluate.py \
    --model_path $MERGED_DIR \
    --val_data $TASK_DIR/val.json \
    --output $TASK_DIR/eval_rl.json \
    --tp_size ${EVAL_TP_SIZE}

echo "===== 对比结果 ====="
python3 -c "
import json
with open('$TASK_DIR/eval_base.json') as f:
    base = json.load(f)['metrics']
with open('$TASK_DIR/eval_rl.json') as f:
    rl = json.load(f)['metrics']

print('指标\t\t基础模型\tRL微调后')
for key in ['感兴趣', '愿意加微信']:
    for m in ['precision', 'recall', 'f1']:
        print(f'{key}-{m}\t{base[key][m]:.4f}\t\t{rl[key][m]:.4f}')
"

echo "===== 完成 ====="
