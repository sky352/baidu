#!/bin/bash
# 重启统一意图后端（汽车 car_v1 与家装 jiazhuang_v1 共用 services.home_service）
#
# 用法:
#   ./restart_backend.sh 5 18191          # 8090 网关对应的后端, GPU5
#   ./restart_backend.sh 4 8092           # 8091 网关对应的后端, GPU4
#   ./restart_backend.sh 5 18191 --force  # 有任务在跑也强制重启
#
# 必须显式传全参数启动，不能继承旧进程环境变量：实测只能读到个别变量，
# 漏掉 HOME_LLM_MAX_MODEL_LEN 会退回默认 4096/0.75，长 query 直接失败。
set -uo pipefail

GPU_ID="${1:-}"
PORT="${2:-}"
FORCE="${3:-}"
if [ -z "$GPU_ID" ] || [ -z "$PORT" ]; then
    echo "用法: $0 <GPU_ID> <PORT> [--force]"
    echo "  例: $0 5 18191   |   $0 4 8092"
    exit 1
fi

PROJECT_ROOT="${PROJECT_ROOT:-/ssd3/qianxiyu/project/intent_task}"
DEPLOY_ROOT="$PROJECT_ROOT/deploy"
PYTHON_BIN="${PYTHON_BIN:-/ssd3/qianxiyu/miniforge3/envs/vllm/bin/python}"
TAG="gpu${GPU_ID}"
SERVICE_NAME="unified-${TAG}"
RUNTIME_ROOT="$PROJECT_ROOT/runtime_prod_${TAG}"
LOG_FILE="$PROJECT_ROOT/logs/unified_${TAG}_${PORT}.log"
LOG_CONFIG="services/home_uvicorn_log_config.json"

MODEL_PATH="${HOME_MODEL_PATH:-/ssd3/qianxiyu/Qwen3-30B-A3B-Instruct-2507}"
MAX_MODEL_LEN="${HOME_LLM_MAX_MODEL_LEN:-8192}"
GPU_MEM_UTIL="${HOME_LLM_GPU_MEMORY_UTILIZATION:-0.85}"
MAX_NUM_SEQS="${HOME_LLM_MAX_NUM_SEQS:-16}"
BOS_IN_BUCKET="${HOME_BOS_INPUT_BUCKET:-customer-insight-dev}"
BOS_OUT_BUCKET="${HOME_BOS_OUTPUT_BUCKET:-acg-algo-public}"
BOS_HOST_DEF="${HOME_BOS_INPUT_HOST:-bj.bcebos.com}"
CRED_REF_PORT="${CRED_REF_PORT:-8096}"
WAIT_SECS="${WAIT_SECS:-200}"

# 用监听端口反查 pid，而不是 pgrep 匹配命令行：
# 本脚本自身的命令行也含有端口号，pgrep + kill 会把脚本自己杀掉（踩过，退出码 137）。
listener_pid() {
    sudo ss -ltnp 2>/dev/null | awk -v p=":$1\$" '$4 ~ p {print $0}' \
        | grep -oE 'pid=[0-9]+' | head -1 | cut -d= -f2
}

read_proc_env() {
    sudo tr '\0' '\n' < "/proc/$1/environ" 2>/dev/null | grep "^$2=" | cut -d= -f2-
}

gpu_mem_used() {
    nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits \
        | awk -F', ' -v g="$GPU_ID" '$1==g {print $2}'
}

health_field() {
    curl -sS -m 8 "http://127.0.0.1:${PORT}/health" 2>/dev/null \
        | "$PYTHON_BIN" -c "import sys,json;d=json.load(sys.stdin);print($1)" 2>/dev/null
}

# ---------- 1) BOS 凭证 ----------
# 输入桶和输出桶用的是两套不同的 AK/SK，漏掉输出那套会在上传结果时 Access Denied，
# 而推理看起来完全正常（踩过）。脚本不硬编码密钥，优先取环境变量，否则从同族
# 存活服务（默认 8096）的 /proc/<pid>/environ 继承。
if [ -z "${HOME_BOS_INPUT_AK:-}" ] || [ -z "${HOME_BOS_OUTPUT_AK:-}" ]; then
    REF_PID=$(listener_pid "$CRED_REF_PORT")
    if [ -z "$REF_PID" ]; then
        echo "[凭证] 失败：环境变量未提供，且参考服务 ${CRED_REF_PORT} 未运行"
        echo "       请先 export HOME_BOS_INPUT_AK/SK 与 HOME_BOS_OUTPUT_AK/SK"
        exit 1
    fi
    HOME_BOS_INPUT_AK=$(read_proc_env "$REF_PID" HOME_BOS_INPUT_AK)
    HOME_BOS_INPUT_SK=$(read_proc_env "$REF_PID" HOME_BOS_INPUT_SK)
    HOME_BOS_OUTPUT_AK=$(read_proc_env "$REF_PID" HOME_BOS_OUTPUT_AK)
    HOME_BOS_OUTPUT_SK=$(read_proc_env "$REF_PID" HOME_BOS_OUTPUT_SK)
    echo "[凭证] 从端口 ${CRED_REF_PORT} (pid=$REF_PID) 继承"
else
    echo "[凭证] 使用当前环境变量"
fi
if [ -z "${HOME_BOS_OUTPUT_AK:-}" ] || [ -z "${HOME_BOS_OUTPUT_SK:-}" ] \
   || [ -z "${HOME_BOS_INPUT_AK:-}" ] || [ -z "${HOME_BOS_INPUT_SK:-}" ]; then
    echo "[凭证] 失败：输入/输出 AK/SK 不完整，已中止"
    exit 1
fi
echo "[凭证] 输入AK=${HOME_BOS_INPUT_AK:0:9}*** 输出AK=${HOME_BOS_OUTPUT_AK:0:9}***"

# ---------- 2) 停止旧进程 ----------
OLD_PID=$(listener_pid "$PORT")
if [ -n "$OLD_PID" ]; then
    ACTIVE=$(health_field "d['active_tasks']")
    echo "[停止] 端口 ${PORT} 当前 pid=${OLD_PID}, active_tasks=${ACTIVE:-未知}"
    if [ "${ACTIVE:-0}" != "0" ] && [ "$FORCE" != "--force" ]; then
        echo "[停止] 有任务在跑，已放弃。确认要打断请加 --force"
        exit 2
    fi
    # vLLM 的 EngineCore 是子进程，只杀父进程它会继续占着约 70GiB 显存，
    # 导致新进程启动时 Engine core initialization failed（踩过）。
    KIDS=$(pgrep -P "$OLD_PID" 2>/dev/null | tr '\n' ' ')
    echo "[停止] 一并结束子进程: ${KIDS:-无}"
    sudo kill -9 "$OLD_PID" $KIDS 2>/dev/null || kill -9 "$OLD_PID" $KIDS 2>/dev/null
else
    echo "[停止] 端口 ${PORT} 当前无监听进程"
fi

for i in $(seq 1 20); do
    sleep 2
    [ -z "$(listener_pid "$PORT")" ] && [ "$(gpu_mem_used)" -lt 2000 ] && break
done
echo "[停止] 端口释放=$([ -z "$(listener_pid "$PORT")" ] && echo 是 || echo 否) | GPU${GPU_ID} 已用=$(gpu_mem_used) MiB"

# ---------- 3) 启动 ----------
cd "$DEPLOY_ROOT" || exit 1
echo "[启动] ${SERVICE_NAME} port=${PORT} gpu=${GPU_ID} max_model_len=${MAX_MODEL_LEN} util=${GPU_MEM_UTIL}"
setsid env CUDA_VISIBLE_DEVICES="$GPU_ID" \
    HOME_SERVICE_NAME="$SERVICE_NAME" \
    HOME_SERVICE_PORT="$PORT" \
    HOME_SERVICE_GPU_ID="$GPU_ID" \
    HOME_MODEL_PATH="$MODEL_PATH" \
    HOME_RUNTIME_ROOT="$RUNTIME_ROOT" \
    HOME_LLM_CACHE_ENABLED=1 \
    HOME_LLM_CACHE_DB_PATH="$RUNTIME_ROOT/cache.db" \
    HOME_LLM_CACHE_DB_DIR="$RUNTIME_ROOT" \
    HOME_LLM_MAX_MODEL_LEN="$MAX_MODEL_LEN" \
    HOME_LLM_GPU_MEMORY_UTILIZATION="$GPU_MEM_UTIL" \
    HOME_LLM_MAX_NUM_SEQS="$MAX_NUM_SEQS" \
    HOME_BOS_INPUT_AK="$HOME_BOS_INPUT_AK" \
    HOME_BOS_INPUT_SK="$HOME_BOS_INPUT_SK" \
    HOME_BOS_INPUT_HOST="$BOS_HOST_DEF" \
    HOME_BOS_INPUT_BUCKET="$BOS_IN_BUCKET" \
    HOME_BOS_OUTPUT_AK="$HOME_BOS_OUTPUT_AK" \
    HOME_BOS_OUTPUT_SK="$HOME_BOS_OUTPUT_SK" \
    HOME_BOS_OUTPUT_HOST="$BOS_HOST_DEF" \
    HOME_BOS_OUTPUT_BUCKET="$BOS_OUT_BUCKET" \
    BOS_AK="$HOME_BOS_OUTPUT_AK" \
    BOS_SK="$HOME_BOS_OUTPUT_SK" \
    BOS_HOST="$BOS_HOST_DEF" \
    bosAK="$HOME_BOS_INPUT_AK" \
    bosSK="$HOME_BOS_INPUT_SK" \
    "$PYTHON_BIN" -m uvicorn services.home_service:app \
    --host 0.0.0.0 --port "$PORT" --log-config "$LOG_CONFIG" \
    >> "$LOG_FILE" 2>&1 < /dev/null &
NEW_PID=$!
echo "[启动] pid=${NEW_PID} 日志=${LOG_FILE}"

# ---------- 4) 等待模型加载并校验 ----------
echo "[等待] 30B 模型加载约需 100-120 秒..."
for i in $(seq 1 "$((WAIT_SECS / 5))"); do
    sleep 5
    [ "$(health_field "d['resident_model']['model_loaded']")" = "True" ] && break
done

LOADED=$(health_field "d['resident_model']['model_loaded']")
GOT_LEN=$(health_field "d['resident_model']['model_config']['max_model_len']")
GOT_UTIL=$(health_field "d['resident_model']['model_config']['gpu_memory_utilization']")
echo "----------------------------------------"
echo "端口      : ${PORT} (pid=$(listener_pid "$PORT"))"
echo "模型加载  : ${LOADED:-失败}"
echo "max_model_len: ${GOT_LEN:-?}  (期望 ${MAX_MODEL_LEN})"
echo "gpu_util  : ${GOT_UTIL:-?}  (期望 ${GPU_MEM_UTIL})"
echo "GPU${GPU_ID} 显存 : $(gpu_mem_used) MiB"
echo "----------------------------------------"

if [ "$LOADED" != "True" ]; then
    echo "[失败] 模型未加载完成，请查看日志尾部："
    tail -20 "$LOG_FILE" | grep -vE "^Processed prompts"
    exit 1
fi
if [ "$GOT_LEN" != "$MAX_MODEL_LEN" ]; then
    echo "[警告] max_model_len 与期望不一致，可能漏传环境变量"
    exit 1
fi
echo "[完成] ${SERVICE_NAME} 已就绪"

