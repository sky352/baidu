#!/bin/bash
# 完整执行流程

set -euo pipefail
BASE_MODEL="${MODEL_DIR:-/home/qianxiyu/Qwen3-30B-A3B-Instruct-2507}"
TASK_DIR="${PROJECT_DIR:-/home/qianxiyu/task/call_analyse_task/rl_intent}"
CKPT_DIR="${OUTPUT_DIR:-$TASK_DIR/checkpoints}"
MERGED_DIR="${MERGED_DIR:-$CKPT_DIR/final_merged}"
TRAINER_GPUS="${TRAINER_GPUS:-0,1,2,3}"      # 训练默认使用 4 卡
ROLLOUT_GPUS="${ROLLOUT_GPUS:-2,3}"          # 仅 server 模式下的独立 rollout 使用
EVAL_GPUS="${EVAL_GPUS:-2,3}"                # 评估使用 2,3
EVAL_GPU_MEMORY_UTILIZATION="${EVAL_GPU_MEMORY_UTILIZATION:-0.85}"
ROLLOUT_BACKEND="${ROLLOUT_BACKEND:-transformers}"  # transformers | colocate | server
VLLM_HOST="${VLLM_HOST:-127.0.0.1}"
VLLM_PORT="${VLLM_PORT:-8000}"
VLLM_BASE_URL="${VLLM_BASE_URL:-http://${VLLM_HOST}:${VLLM_PORT}}"
VLLM_TP_SIZE="${VLLM_TP_SIZE:-2}"
VLLM_DISABLE_CUSTOM_ALL_REDUCE="${VLLM_DISABLE_CUSTOM_ALL_REDUCE:-1}"
COLOCATE_VLLM_TP_SIZE="${COLOCATE_VLLM_TP_SIZE:-1}"
# 从 TRAINER_GPUS 自动计算训练卡数（逗号分隔）
TRAINER_N_GPUS=$(echo "$TRAINER_GPUS" | tr ',' '\n' | wc -l)
VLLM_GPU_MEMORY_UTILIZATION="${VLLM_GPU_MEMORY_UTILIZATION:-0.85}"
VLLM_MAX_MODEL_LEN="${VLLM_MAX_MODEL_LEN:-1024}"
VLLM_ENFORCE_EAGER="${VLLM_ENFORCE_EAGER:-True}"
TORCHRUN_LOG_DIR="${TORCHRUN_LOG_DIR:-$CKPT_DIR/torchrun_logs}"
MASTER_PORT="${MASTER_PORT:-}"
NUM_GENERATIONS="${NUM_GENERATIONS:-4}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-128}"
MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-512}"
PROGRESS_LOG_EVERY="${PROGRESS_LOG_EVERY:-5}"           # Progress Estimator 每 N 步打印报告
EARLY_STOP_PATIENCE="${EARLY_STOP_PATIENCE:-0}"         # reward 连续无提升容忍步数，0=不早停
PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

mkdir -p "$CKPT_DIR" "$TORCHRUN_LOG_DIR"

echo "[config] trainer_gpus=$TRAINER_GPUS trainer_n_gpus=$TRAINER_N_GPUS eval_gpus=$EVAL_GPUS rollout_backend=$ROLLOUT_BACKEND vllm_disable_custom_all_reduce=$VLLM_DISABLE_CUSTOM_ALL_REDUCE num_generations=$NUM_GENERATIONS max_new_tokens=$MAX_NEW_TOKENS max_prompt_length=$MAX_PROMPT_LENGTH progress_log_every=$PROGRESS_LOG_EVERY early_stop_patience=$EARLY_STOP_PATIENCE"

echo "===== Step 1: 准备数据 ====="
python3 $TASK_DIR/data_prepare.py

echo "===== Step 2: 评估基础模型（baseline）====="
CUDA_VISIBLE_DEVICES=$EVAL_GPUS python3 $TASK_DIR/evaluate.py \
    --model_path $BASE_MODEL \
    --val_data $TASK_DIR/val.json \
    --output $TASK_DIR/eval_base.json \
    --tp_size 2 \
    --gpu_memory_utilization $EVAL_GPU_MEMORY_UTILIZATION

echo "===== Step 3: GRPO 强化学习训练 ====="

case "$ROLLOUT_BACKEND" in
    transformers|colocate|server) ;;
    *)
        echo "Unsupported ROLLOUT_BACKEND=$ROLLOUT_BACKEND, expected transformers|colocate|server"
        exit 1
        ;;
esac

if [ "$ROLLOUT_BACKEND" = "server" ] && [ "$ROLLOUT_GPUS" = "$TRAINER_GPUS" ]; then
    echo "ROLLOUT_BACKEND=server requires ROLLOUT_GPUS to differ from TRAINER_GPUS; current=$ROLLOUT_GPUS"
    exit 1
fi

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

# 为 torchrun 选择一个空闲 master port，避免 29500 被其他任务占用
pick_master_port() {
    if [ -n "$MASTER_PORT" ]; then
        echo "$MASTER_PORT"
        return 0
    fi

    python3 - <<'PYEOF'
used = set()
for f in ('/proc/net/tcp', '/proc/net/tcp6'):
    try:
        with open(f) as fh:
            next(fh, None)
            for line in fh:
                parts = line.split()
                if len(parts) < 4:
                    continue
                local_addr = parts[1]
                state = parts[3]
                if state != '0A':  # LISTEN
                    continue
                used.add(int(local_addr.split(':')[-1], 16))
    except Exception:
        pass

for port in range(29500, 29600):
    if port not in used:
        print(port)
        break
else:
    raise SystemExit("No free master port found in [29500, 29599]")
PYEOF
}

if [ "$ROLLOUT_BACKEND" = "server" ]; then
    echo "[patch] applying local patch to trl vllm-serve"
    python3 "$TASK_DIR/patch_trl_vllm_serve.py"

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
    VLLM_LOG="/tmp/vllm_server_${VLLM_PORT}.log"
    > "$VLLM_LOG"   # 清空上次日志

    VLLM_SERVER_CMD=(
        trl vllm-serve --model "$BASE_MODEL"
        --tensor-parallel-size "$VLLM_TP_SIZE"
        --gpu-memory-utilization "$VLLM_GPU_MEMORY_UTILIZATION"
        --max-model-len "$VLLM_MAX_MODEL_LEN"
        --enforce-eager "$VLLM_ENFORCE_EAGER"
        --trust-remote-code True
        --host "$VLLM_HOST"
        --port "$VLLM_PORT"
    )

    CUDA_VISIBLE_DEVICES=$ROLLOUT_GPUS env -u VLLM_PORT -u VLLM_HOST -u VLLM_BASE_URL \
    "${VLLM_SERVER_CMD[@]}" >> "$VLLM_LOG" 2>&1 &
    VLLM_PID=$!

    # 单独起一个 tail 进程过滤高频日志后打印到终端
    # /update_named_param/ 和 /reset_prefix_cache/ 每个只显示前 2 次
    python3 -u - "$VLLM_LOG" <<'PYEOF' &
import sys, re, time

log_path = sys.argv[1]
counts = {}
# 等文件出现
while not __import__('os').path.exists(log_path):
    time.sleep(0.2)

with open(log_path, 'r', errors='replace') as f:
    while True:
        line = f.readline()
        if not line:
            time.sleep(0.1)
            continue
        m = re.search(r'"(?:POST|GET) (/\S+)', line)
        if m:
            endpoint = m.group(1).split('?')[0]
            noisy = ('/update_named_param/', '/reset_prefix_cache/')
            if any(endpoint.startswith(n) for n in noisy):
                counts[endpoint] = counts.get(endpoint, 0) + 1
                if counts[endpoint] > 2:
                    continue
        sys.stdout.write(line)
        sys.stdout.flush()
PYEOF
    LOG_TAIL_PID=$!

    # EXIT 时只杀本次启动的 vLLM 进程树和 tail 进程
    trap 'kill_tree "$VLLM_PID"; kill "$LOG_TAIL_PID" 2>/dev/null; kill_port "${VLLM_PORT}"' EXIT

    # 健康检查：30B 模型加载较慢，最多等 300 秒
    python3 - <<PY
import time
import urllib.request

url = "${VLLM_BASE_URL}/health"
for i in range(150):
    try:
        with urllib.request.urlopen(url, timeout=3) as response:
            if response.status == 200:
                print(f"vLLM server is ready: {url}")
                break
    except Exception:
        if i % 15 == 0:
            print(f"[health] 等待 vLLM server 就绪... ({i*2}s / 300s)")
        time.sleep(2)
else:
    raise SystemExit(f"vLLM server did not become ready: {url}")
PY
fi

echo "[torchrun] worker logs dir: $TORCHRUN_LOG_DIR"
MASTER_PORT="$(pick_master_port)"
echo "[torchrun] master port: $MASTER_PORT"
TRAIN_CMD=(
    torchrun
    --nproc_per_node=$TRAINER_N_GPUS
    --master_port=$MASTER_PORT
    --log-dir "$TORCHRUN_LOG_DIR"
    --redirects 3
    --tee 3
    --local-ranks-filter=0
    $TASK_DIR/train_grpo.py
    --model_path $BASE_MODEL
    --train_data $TASK_DIR/train.json
    --val_data $TASK_DIR/val.json
    --output_dir $CKPT_DIR
    --num_train_epochs 5
    --per_device_train_batch_size 1
    --gradient_accumulation_steps 4
    --num_generations $NUM_GENERATIONS
    --learning_rate 5e-6
    --max_new_tokens $MAX_NEW_TOKENS
    --lora_r 16
    --lora_alpha 32
    --fsdp "shard_grad_op auto_wrap"
    --fsdp_config $TASK_DIR/fsdp_config.json
    --torch_empty_cache_steps 1
    --max_prompt_length $MAX_PROMPT_LENGTH
    --progress_log_every $PROGRESS_LOG_EVERY
    --early_stop_patience $EARLY_STOP_PATIENCE
)

if [ "$ROLLOUT_BACKEND" = "server" ]; then
    TRAIN_CMD+=(
        --use_vllm
        --vllm_mode server
        --vllm_tensor_parallel_size $VLLM_TP_SIZE
        --vllm_gpu_memory_utilization $VLLM_GPU_MEMORY_UTILIZATION
        --vllm_server_host $VLLM_HOST
        --vllm_server_port $VLLM_PORT
        --vllm_server_base_url $VLLM_BASE_URL
    )
elif [ "$ROLLOUT_BACKEND" = "colocate" ]; then
    TRAIN_CMD+=(
        --use_vllm
        --vllm_mode colocate
        --vllm_tensor_parallel_size $COLOCATE_VLLM_TP_SIZE
        --vllm_gpu_memory_utilization $VLLM_GPU_MEMORY_UTILIZATION
        --vllm_max_model_length $VLLM_MAX_MODEL_LEN
    )
fi

echo "[rollout] backend: $ROLLOUT_BACKEND"
CUDA_VISIBLE_DEVICES=$TRAINER_GPUS PYTORCH_CUDA_ALLOC_CONF=$PYTORCH_CUDA_ALLOC_CONF "${TRAIN_CMD[@]}"

if [ "$ROLLOUT_BACKEND" = "server" ]; then
    kill_tree "$VLLM_PID"; kill_port "${VLLM_PORT}"
    trap - EXIT
fi

echo "===== Step 4: 合并 LoRA 权重 ====="
# 找最新的 checkpoint
LATEST_CKPT=$(find "$CKPT_DIR" -maxdepth 1 -type d -name 'checkpoint-*' | sort -V | tail -1)
if [ -z "$LATEST_CKPT" ] && [ -d "$CKPT_DIR/final" ]; then
    LATEST_CKPT="$CKPT_DIR/final"
fi
if [ -z "$LATEST_CKPT" ]; then
    echo "No checkpoint or final adapter found under $CKPT_DIR"
    exit 1
fi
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
    --tp_size 2 \
    --gpu_memory_utilization $EVAL_GPU_MEMORY_UTILIZATION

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
