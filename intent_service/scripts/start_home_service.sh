#!/bin/bash
# 只启动独立后端；不停止、不替换任何已有服务。
if [ -z "${BASH_VERSION:-}" ] || shopt -oq posix 2>/dev/null; then
    exec bash "$0" "$@"
fi
set -euo pipefail
if [ "$#" -ne 2 ]; then
    echo "用法: HOME_MODEL_PATH=/模型目录 bash scripts/start_home_service.sh GPU号 后端端口" >&2
    exit 1
fi
GPU=$1
PORT=$2
[[ "$GPU" =~ ^[0-9]+$ ]] || { echo 'GPU号必须是非负整数' >&2; exit 1; }
[[ "$PORT" =~ ^[0-9]{1,5}$ ]] && ((10#$PORT >= 1 && 10#$PORT <= 65535)) \
    || { echo '端口必须是1～65535的整数' >&2; exit 1; }
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
WORK_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
DEPLOY_ENV_FILE="${DEPLOY_ENV_FILE:-$WORK_DIR/deploy.env}"
if [ -f "$DEPLOY_ENV_FILE" ]; then
    set -a
    # shellcheck disable=SC1090
    . "$DEPLOY_ENV_FILE"
    set +a
fi
PYTHON_BIN="${PYTHON_BIN:-$WORK_DIR/python_env/bin/python}"
PYTHON_ENV_DIR="${PYTHON_ENV_DIR:-$WORK_DIR/python_env}"
if [ -x "$PYTHON_ENV_DIR/bin/conda-unpack" ] && [ ! -f "$PYTHON_ENV_DIR/.conda_unpacked" ]; then
    "$PYTHON_ENV_DIR/bin/conda-unpack"
    touch "$PYTHON_ENV_DIR/.conda_unpacked"
fi
HOME_MODEL_PATH="${HOME_MODEL_PATH:-${CAR_DEFAULT_MODEL_PATH:-}}"
HOME_BOS_INPUT_AK="${HOME_BOS_INPUT_AK:-${BOS_INPUT_AK:-}}"
HOME_BOS_INPUT_SK="${HOME_BOS_INPUT_SK:-${BOS_INPUT_SK:-}}"
HOME_BOS_OUTPUT_AK="${HOME_BOS_OUTPUT_AK:-${BOS_OUTPUT_AK:-}}"
HOME_BOS_OUTPUT_SK="${HOME_BOS_OUTPUT_SK:-${BOS_OUTPUT_SK:-}}"
: "${HOME_MODEL_PATH:?请设置 HOME_MODEL_PATH 指向模型目录}"
: "${HOME_BOS_INPUT_AK:?请设置输入BOS AK}"
: "${HOME_BOS_INPUT_SK:?请设置输入BOS SK}"
: "${HOME_BOS_OUTPUT_AK:?请设置输出BOS AK}"
: "${HOME_BOS_OUTPUT_SK:?请设置输出BOS SK}"
[ -d "$HOME_MODEL_PATH" ] || { echo '模型目录不存在' >&2; exit 1; }
# bind 探测只作预检查，最终占用情况以 uvicorn 启动结果为准。
"$PYTHON_BIN" - "$PORT" <<'PY'
import socket, sys
with socket.socket() as sock:
    try:
        sock.bind(('0.0.0.0', int(sys.argv[1])))
    except OSError as exc:
        sys.exit(f'端口不可用，未启动服务: {exc}')
PY
export CUDA_VISIBLE_DEVICES="$GPU"
export HOME_MODEL_PATH HOME_BOS_INPUT_AK HOME_BOS_INPUT_SK HOME_BOS_OUTPUT_AK HOME_BOS_OUTPUT_SK
export HOME_SERVICE_NAME="home-backend-gpu${GPU}" HOME_SERVICE_PORT="$PORT" HOME_SERVICE_GPU_ID="$GPU"
export HOME_RUNTIME_ROOT="${HOME_RUNTIME_ROOT:-$WORK_DIR/runtime/home_gpu${GPU}_port${PORT}}"
export HOME_LLM_MAX_MODEL_LEN="${HOME_LLM_MAX_MODEL_LEN:-8192}"
export HOME_LLM_GPU_MEMORY_UTILIZATION="${HOME_LLM_GPU_MEMORY_UTILIZATION:-0.85}"
export HOME_LLM_MAX_NUM_SEQS="${HOME_LLM_MAX_NUM_SEQS:-16}"
export HOME_LLM_TP_SIZE=1
export HOME_LLM_CACHE_ENABLED="${HOME_LLM_CACHE_ENABLED:-1}"
export HOME_LLM_CACHE_DB_PATH="${HOME_LLM_CACHE_DB_PATH:-$HOME_RUNTIME_ROOT/cache.db}"
export HOME_LLM_CACHE_DB_DIR="${HOME_LLM_CACHE_DB_DIR:-$HOME_RUNTIME_ROOT}"
export HOME_BOS_INPUT_HOST="${HOME_BOS_INPUT_HOST:-${BOS_INPUT_HOST:-bj.bcebos.com}}"
export HOME_BOS_INPUT_BUCKET="${HOME_BOS_INPUT_BUCKET:-${BOS_IN_BUCKETS:-}}"
HOME_BOS_INPUT_BUCKET="${HOME_BOS_INPUT_BUCKET%%,*}"
export HOME_BOS_INPUT_BUCKET
export HOME_BOS_OUTPUT_HOST="${HOME_BOS_OUTPUT_HOST:-${BOS_OUTPUT_HOST:-bj.bcebos.com}}"
export HOME_BOS_OUTPUT_BUCKET="${HOME_BOS_OUTPUT_BUCKET:-${BOS_OUT_BUCKET:-}}"
: "${HOME_BOS_INPUT_BUCKET:?请设置输入 BOS bucket}"
: "${HOME_BOS_OUTPUT_BUCKET:?请设置输出 BOS bucket}"
mkdir -p "$HOME_RUNTIME_ROOT"
cd "$WORK_DIR"
echo "启动独立后端: GPU=$GPU PORT=$PORT（前台运行；不启动网关）"
exec "$PYTHON_BIN" -m uvicorn app.services.home.api:app \
    --host "${BACKEND_HOST:-127.0.0.1}" --port "$PORT" \
    --log-config deploy/home-uvicorn-log-config.json
