#!/bin/bash
# 完整执行流程

set -euo pipefail
BASE_MODEL="${MODEL_DIR:-/home/qianxiyu/Qwen3-30B-A3B-Instruct-2507}"
TASK_DIR="${PROJECT_DIR:-/home/qianxiyu/task/call_analyse_task/rl_intent}"
CKPT_DIR="${OUTPUT_DIR:-$TASK_DIR/checkpoints}"
MERGED_DIR="${MERGED_DIR:-$CKPT_DIR/final_merged}"
TRAINER_GPUS="${TRAINER_GPUS:-0}"
ROLLOUT_GPUS="${ROLLOUT_GPUS:-1,2,3,4}"
EVAL_GPUS="${EVAL_GPUS:-2,3}"
VLLM_HOST="${VLLM_HOST:-127.0.0.1}"
VLLM_PORT="${VLLM_PORT:-8000}"
VLLM_BASE_URL="${VLLM_BASE_URL:-http://${VLLM_HOST}:${VLLM_PORT}}"
VLLM_TP_SIZE="${VLLM_TP_SIZE:-4}"
VLLM_GPU_MEMORY_UTILIZATION="${VLLM_GPU_MEMORY_UTILIZATION:-0.8}"
VLLM_MAX_MODEL_LEN="${VLLM_MAX_MODEL_LEN:-1024}"
VLLM_ENFORCE_EAGER="${VLLM_ENFORCE_EAGER:-True}"

echo "===== Step 1: 准备数据 ====="
python3 $TASK_DIR/data_prepare.py

echo "===== Step 2: 评估基础模型（baseline）====="
CUDA_VISIBLE_DEVICES=$EVAL_GPUS python3 $TASK_DIR/evaluate.py \
    --model_path $BASE_MODEL \
    --val_data $TASK_DIR/val.json \
    --output $TASK_DIR/eval_base.json \
    --tp_size 2

echo "===== Step 3: GRPO 强化学习训练 ====="

# 递归杀死指定 PID 的所有子孙进程
kill_tree() {
    local pid=$1
    for child in $(ps -o pid= --ppid "$pid" 2>/dev/null); do
        kill_tree "$child"
    done
    kill -9 "$pid" 2>/dev/null || true
}

# 只杀占用目标端口的进程（不影响机器上其他 vLLM 服务）
kill_port() {
    local port=$1
    python3 - "$port" <<'PYEOF'
import sys, os, signal, re

port = int(sys.argv[1])
pids = set()

# 从 /proc/net/tcp 和 /proc/net/tcp6 查找占用端口的进程
hex_port = format(port, '04X')
for f in ['/proc/net/tcp', '/proc/net/tcp6']:
    try:
        for line in open(f):
            parts = line.split()
            if len(parts) < 10:
                continue
            local = parts[1]
            inode = parts[9]
            if local.split(':')[-1] == hex_port and parts[3] == '0A':  # 0A = LISTEN
                pids.add(inode)
    except Exception:
        pass

# inode -> pid
inode_pids = {}
import glob
for fd in glob.glob('/proc/*/fd/*'):
    try:
        link = os.readlink(fd)
        if link.startswith('socket:['):
            inode = link[8:-1]
            pid = int(fd.split('/')[2])
            inode_pids[inode] = pid
    except Exception:
        pass

for inode in pids:
    pid = inode_pids.get(inode)
    if pid:
        print(f"[cleanup] 杀死占用端口 {port} 的进程 pid={pid}")
        try:
            os.kill(pid, signal.SIGKILL)
        except Exception as e:
            print(f"[cleanup] kill pid={pid} 失败: {e}")
PYEOF
}

# 检查端口是否空闲
port_free() {
    local port=$1
    python3 - "$port" <<'PYEOF'
import sys
port = int(sys.argv[1])
hex_port = format(port, '04X')
for f in ['/proc/net/tcp', '/proc/net/tcp6']:
    try:
        for line in open(f):
            parts = line.split()
            if len(parts) >= 10 and parts[1].split(':')[-1] == hex_port and parts[3] == '0A':
                sys.exit(1)
    except Exception:
        pass
sys.exit(0)
PYEOF
}

# 清理上次残留：只针对端口 ${VLLM_PORT}
kill_port "${VLLM_PORT}"

# 等端口真正空闲（最多等 60 秒）
echo "[cleanup] 等待端口 ${VLLM_PORT} 释放..."
for i in $(seq 1 20); do
    if port_free "${VLLM_PORT}"; then
        echo "[cleanup] 端口 ${VLLM_PORT} 已空闲"
        break
    fi
    echo "[cleanup] 端口仍被占用，等待 ($i/20)..."
    sleep 3
done

# trainer 与 vLLM rollout 使用不同 GPU 组
# 用 env -u 清除 VLLM_PORT/VLLM_HOST 环境变量，防止 Process-1 子进程继承后重复绑同一端口
CUDA_VISIBLE_DEVICES=$ROLLOUT_GPUS env -u VLLM_PORT -u VLLM_HOST -u VLLM_BASE_URL \
trl vllm-serve --model $BASE_MODEL \
    --tensor-parallel-size $VLLM_TP_SIZE \
    --gpu-memory-utilization $VLLM_GPU_MEMORY_UTILIZATION \
    --max-model-len $VLLM_MAX_MODEL_LEN \
    --enforce-eager $VLLM_ENFORCE_EAGER \
    --trust-remote-code True \
    --host $VLLM_HOST \
    --port $VLLM_PORT &
VLLM_PID=$!
# EXIT 时只杀本次启动的 vLLM 进程树
trap 'kill_tree "$VLLM_PID"; kill_port "${VLLM_PORT}"' EXIT

python3 - <<PY
import time
import urllib.request

url = "${VLLM_BASE_URL}/health"
for _ in range(120):
    try:
        with urllib.request.urlopen(url, timeout=2) as response:
            if response.status == 200:
                print(f"vLLM server is ready: {url}")
                break
    except Exception:
        time.sleep(2)
else:
    raise SystemExit(f"vLLM server did not become ready: {url}")
PY

CUDA_VISIBLE_DEVICES=$TRAINER_GPUS python3 $TASK_DIR/train_grpo.py \
    --model_path $BASE_MODEL \
    --train_data $TASK_DIR/train.json \
    --val_data $TASK_DIR/val.json \
    --output_dir $CKPT_DIR \
    --num_train_epochs 3 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 4 \
    --num_generations 2 \
    --learning_rate 1e-5 \
    --lora_r 16 \
    --lora_alpha 32 \
    --use_vllm \
    --vllm_mode server \
    --vllm_tensor_parallel_size $VLLM_TP_SIZE \
    --vllm_gpu_memory_utilization $VLLM_GPU_MEMORY_UTILIZATION \
    --vllm_server_host $VLLM_HOST \
    --vllm_server_port $VLLM_PORT \
    --vllm_server_base_url $VLLM_BASE_URL \
    --torch_empty_cache_steps 1

kill_tree "$VLLM_PID"; kill_port "${VLLM_PORT}"
trap - EXIT

echo "===== Step 4: 合并 LoRA 权重 ====="
# 找最新的 checkpoint
LATEST_CKPT=$(ls -d $CKPT_DIR/checkpoint-* >/dev/null | sort -V | tail -1)
echo "Using checkpoint: $LATEST_CKPT"
python3 $TASK_DIR/merge_lora.py \
    --base_model $BASE_MODEL \
    --lora_path $LATEST_CKPT \
    --output $MERGED_DIR

echo "===== Step 5: 评估 RL 微调后模型 ====="
CUDA_VISIBLE_DEVICES=$EVAL_GPUS python3 $TASK_DIR/evaluate.py \
    --model_path $MERGED_DIR \
    --val_data $TASK_DIR/val.json \
    --output $TASK_DIR/eval_rl.json \
    --tp_size 2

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
