#!/bin/bash
# 一键启动意图服务（汽车 car_v1 + 家装 jiazhuang_v1 共用后端）
#
# 用法:
#   sh start.sh            # 有任务在跑的服务会跳过并中止，避免打断
#   sh start.sh --force    # 有任务在跑也强制重启
#
# 每条链路 = 1 个 GPU 后端(内部端口) + 1 个网关(外部端口)，按链路滚动重启：
#   停后端 -> 起后端 -> 校验 -> 停网关 -> 起网关 -> 校验 -> 下一条链路
# 任一步校验失败立即退出，后面的链路保持原样不动。

# sh 在本机是 bash 的 POSIX 模式，部分语法不可用，统一切回 bash 执行
if [ -z "${BASH_VERSION:-}" ] || shopt -oq posix 2>/dev/null; then
    exec bash "$0" "$@"
fi
set -uo pipefail

# ====================== 配置区：扩缩容只改这里 ======================
# 每行一条链路: "GPU号 后端端口(内部) 网关端口(外部)"
# 加 GPU 就加一行；只用单卡就只留一行。
SERVICES=(
    "5 18191 8090"
    "4 8092  8091"
)

PROJECT_ROOT="/ssd3/qianxiyu/project/intent_task"
PYTHON_BIN="/ssd3/qianxiyu/miniforge3/envs/vllm/bin/python"
MODEL_PATH="/ssd3/qianxiyu/Qwen3-30B-A3B-Instruct-2507"

# 模型参数：必须显式传，代码默认是 4096/0.75，超长 query 会直接失败
MAX_MODEL_LEN=8192
GPU_MEM_UTIL=0.85
MAX_NUM_SEQS=16

BOS_HOST="bj.bcebos.com"
BOS_IN_BUCKET="customer-insight-dev"
BOS_OUT_BUCKET="acg-algo-public"
# BOS 凭证来源：未 export 时从这个端口上的同族服务继承（脚本里不写密钥）
CRED_REF_PORT=8096

BACKEND_WAIT_SECS=240   # 30B 模型加载约 100-120 秒
GATEWAY_WAIT_SECS=30
# ==================================================================

FORCE="${1:-}"
DEPLOY_ROOT="$PROJECT_ROOT/deploy"
LOG_DIR="$PROJECT_ROOT/logs"

log() { echo "[$(date '+%H:%M:%S')] $*"; }
die() { log "[失败] $*"; exit 1; }

# 按监听端口反查 pid。不用 pgrep 匹配命令行：脚本自己的命令行里也带端口号，
# pgrep + kill 会把脚本自己杀掉（踩过，退出码 137）。
listener_pid() {
    sudo ss -ltnp 2>/dev/null | awk -v p=":$1\$" '$4 ~ p' \
        | grep -oE 'pid=[0-9]+' | head -1 | cut -d= -f2
}

read_proc_env() {
    sudo tr '\0' '\n' < "/proc/$1/environ" 2>/dev/null | grep "^$2=" | cut -d= -f2-
}

gpu_mem_used() {
    nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits \
        | awk -F', ' -v g="$1" '$1==g {print $2}'
}

# health_json <端口> <python表达式，d 为 /health 返回的 dict>
health_json() {
    curl -sS -m 8 "http://127.0.0.1:$1/health" 2>/dev/null \
        | "$PYTHON_BIN" -c "import sys,json;d=json.load(sys.stdin);print($2)" 2>/dev/null
}

# stop_port <端口> <是否检查任务:1/0>
# 连同子进程一起杀：vLLM 的 EngineCore 是子进程，只杀父进程会继续占着约 70GiB 显存，
# 新进程启动时报 Engine core initialization failed（踩过）。
stop_port() {
    local port=$1 check_active=$2 pid kids active
    pid=$(listener_pid "$port")
    if [ -z "$pid" ]; then
        log "端口 $port 无运行中的服务"
        return 0
    fi
    if [ "$check_active" = "1" ]; then
        active=$(health_json "$port" "d['active_tasks']")
        if [ "${active:-0}" != "0" ] && [ "$FORCE" != "--force" ]; then
            die "端口 $port 有 ${active} 个任务在跑，未重启。确认可打断请执行: sh start.sh --force"
        fi
    fi
    kids=$(pgrep -P "$pid" 2>/dev/null | tr '\n' ' ')
    log "停止端口 $port: pid=$pid 子进程=${kids:-无}"
    kill "$pid" $kids 2>/dev/null || sudo kill "$pid" $kids 2>/dev/null
    for _ in $(seq 1 10); do
        sleep 1
        [ -z "$(listener_pid "$port")" ] && break
    done
    if [ -n "$(listener_pid "$port")" ]; then
        kill -9 "$pid" $kids 2>/dev/null || sudo kill -9 "$pid" $kids 2>/dev/null
        sleep 2
    fi
    [ -z "$(listener_pid "$port")" ] || die "端口 $port 无法释放"
}

# 输入桶和输出桶是两套不同的 AK/SK，漏掉输出那套会在上传结果时 Access Denied（踩过）
resolve_bos_creds() {
    if [ -z "${HOME_BOS_INPUT_AK:-}" ] || [ -z "${HOME_BOS_OUTPUT_AK:-}" ]; then
        local ref
        ref=$(listener_pid "$CRED_REF_PORT")
        [ -n "$ref" ] || die "未 export BOS 凭证，且参考服务 $CRED_REF_PORT 未运行。请先 export HOME_BOS_INPUT_AK/SK HOME_BOS_OUTPUT_AK/SK"
        HOME_BOS_INPUT_AK=$(read_proc_env "$ref" HOME_BOS_INPUT_AK)
        HOME_BOS_INPUT_SK=$(read_proc_env "$ref" HOME_BOS_INPUT_SK)
        HOME_BOS_OUTPUT_AK=$(read_proc_env "$ref" HOME_BOS_OUTPUT_AK)
        HOME_BOS_OUTPUT_SK=$(read_proc_env "$ref" HOME_BOS_OUTPUT_SK)
        log "BOS 凭证从端口 $CRED_REF_PORT (pid=$ref) 继承"
    else
        log "BOS 凭证使用当前环境变量"
    fi
    if [ -z "${HOME_BOS_INPUT_AK:-}" ] || [ -z "${HOME_BOS_INPUT_SK:-}" ] \
       || [ -z "${HOME_BOS_OUTPUT_AK:-}" ] || [ -z "${HOME_BOS_OUTPUT_SK:-}" ]; then
        die "BOS 输入/输出凭证不完整"
    fi
    log "输入AK=${HOME_BOS_INPUT_AK:0:9}*** 输出AK=${HOME_BOS_OUTPUT_AK:0:9}***"
}

start_backend() {
    local gpu=$1 port=$2 tag="gpu$1" used
    local runtime="$PROJECT_ROOT/runtime_prod_${tag}"
    local logf="$LOG_DIR/unified_${tag}_${port}.log"

    stop_port "$port" 1
    for _ in $(seq 1 15); do
        used=$(gpu_mem_used "$gpu")
        [ "${used:-0}" -lt 2000 ] && break
        sleep 2
    done
    [ "${used:-0}" -lt 2000 ] || die "GPU$gpu 显存未释放(${used}MiB)，可能有残留进程: nvidia-smi 查看"

    log "启动后端 unified-$tag: GPU$gpu 端口$port (日志 $logf)"
    mkdir -p "$runtime" "$LOG_DIR"
    cd "$DEPLOY_ROOT" || die "目录不存在 $DEPLOY_ROOT"
    setsid env CUDA_VISIBLE_DEVICES="$gpu" \
        HOME_SERVICE_NAME="unified-$tag" HOME_SERVICE_PORT="$port" HOME_SERVICE_GPU_ID="$gpu" \
        HOME_MODEL_PATH="$MODEL_PATH" HOME_RUNTIME_ROOT="$runtime" \
        HOME_LLM_CACHE_ENABLED=1 HOME_LLM_CACHE_DB_PATH="$runtime/cache.db" HOME_LLM_CACHE_DB_DIR="$runtime" \
        HOME_LLM_MAX_MODEL_LEN="$MAX_MODEL_LEN" HOME_LLM_GPU_MEMORY_UTILIZATION="$GPU_MEM_UTIL" \
        HOME_LLM_MAX_NUM_SEQS="$MAX_NUM_SEQS" \
        HOME_BOS_INPUT_AK="$HOME_BOS_INPUT_AK" HOME_BOS_INPUT_SK="$HOME_BOS_INPUT_SK" \
        HOME_BOS_INPUT_HOST="$BOS_HOST" HOME_BOS_INPUT_BUCKET="$BOS_IN_BUCKET" \
        HOME_BOS_OUTPUT_AK="$HOME_BOS_OUTPUT_AK" HOME_BOS_OUTPUT_SK="$HOME_BOS_OUTPUT_SK" \
        HOME_BOS_OUTPUT_HOST="$BOS_HOST" HOME_BOS_OUTPUT_BUCKET="$BOS_OUT_BUCKET" \
        BOS_AK="$HOME_BOS_OUTPUT_AK" BOS_SK="$HOME_BOS_OUTPUT_SK" BOS_HOST="$BOS_HOST" \
        bosAK="$HOME_BOS_INPUT_AK" bosSK="$HOME_BOS_INPUT_SK" \
        "$PYTHON_BIN" -m uvicorn services.home_service:app \
        --host 0.0.0.0 --port "$port" --log-config services/home_uvicorn_log_config.json \
        >> "$logf" 2>&1 < /dev/null &

    log "等待模型加载(最长 ${BACKEND_WAIT_SECS}s)..."
    local loaded="" got_len=""
    for _ in $(seq 1 $((BACKEND_WAIT_SECS / 5))); do
        sleep 5
        loaded=$(health_json "$port" "d['resident_model']['model_loaded']")
        [ "$loaded" = "True" ] && break
    done
    got_len=$(health_json "$port" "d['resident_model']['model_config']['max_model_len']")
    if [ "$loaded" != "True" ]; then
        tail -20 "$logf" | grep -vE "^Processed prompts"
        die "后端 $port 模型未加载成功，见上方日志"
    fi
    [ "$got_len" = "$MAX_MODEL_LEN" ] || die "后端 $port max_model_len=$got_len，期望 $MAX_MODEL_LEN"
    log "[OK] 后端 $port 就绪 | max_model_len=$got_len | GPU$gpu 显存 $(gpu_mem_used "$gpu")MiB"
}

start_gateway() {
    local gpu=$1 backend=$2 port=$3
    local backend_url="http://127.0.0.1:${backend}"
    local logf="$LOG_DIR/gateway_shared_gpu${gpu}_port${port}.log"

    # 网关只转发，任务状态在网关内存里；重启会让在途任务的 task_id 查不到
    stop_port "$port" 0
    log "启动网关 gateway-resident-gpu$gpu: 端口$port -> $backend_url (日志 $logf)"
    cd "$PROJECT_ROOT" || die "目录不存在 $PROJECT_ROOT"
    setsid env CAR_BACKENDS="$backend_url" \
        SHARED_INTENT_BACKEND_ENABLED=1 SHARED_INTENT_BACKEND="$backend_url" \
        GATEWAY_SERVICE_NAME="gateway-resident-gpu$gpu" GATEWAY_PORT_HINT="$port" \
        "$PYTHON_BIN" -m uvicorn bos_gateway_single_gpu:app \
        --host 0.0.0.0 --port "$port" \
        >> "$logf" 2>&1 < /dev/null &

    local car=""
    for _ in $(seq 1 "$GATEWAY_WAIT_SECS"); do
        sleep 1
        car=$(health_json "$port" "','.join(d['backends']['car'])")
        [ -n "$car" ] && break
    done
    [ -n "$car" ] || { tail -10 "$logf"; die "网关 $port 未启动成功，见上方日志"; }
    [ "$car" = "$backend_url" ] || die "网关 $port 路由到 $car，期望 $backend_url"
    log "[OK] 网关 $port 就绪 | car -> $car"
}

# ============================ 主流程 ============================
# 配置自检：GPU 号与端口不能重复
ALL_GPUS=(); ALL_PORTS=()
for svc in "${SERVICES[@]}"; do
    read -r g b w <<< "$svc"
    [ -n "$g" ] && [ -n "$b" ] && [ -n "$w" ] || die "配置行格式错误: \"$svc\"，应为 \"GPU 后端端口 网关端口\""
    ALL_GPUS+=("$g"); ALL_PORTS+=("$b" "$w")
done
[ "$(printf '%s\n' "${ALL_GPUS[@]}" | sort | uniq -d)" = "" ] || die "SERVICES 中 GPU 号重复"
[ "$(printf '%s\n' "${ALL_PORTS[@]}" | sort | uniq -d)" = "" ] || die "SERVICES 中端口重复"

sudo -v || die "需要 sudo 权限（查端口归属与读取凭证）"
resolve_bos_creds

TOTAL=${#SERVICES[@]}; IDX=0
for svc in "${SERVICES[@]}"; do
    IDX=$((IDX + 1))
    read -r g b w <<< "$svc"
    echo
    log "========== 链路 $IDX/$TOTAL: GPU$g | 后端 $b | 网关 $w =========="
    start_backend "$g" "$b"
    start_gateway "$g" "$b" "$w"
done

echo
log "========== 全部完成 =========="
for svc in "${SERVICES[@]}"; do
    read -r g b w <<< "$svc"
    log "网关 $w -> 后端 $b (GPU$g) | 显存 $(gpu_mem_used "$g")MiB"
done
