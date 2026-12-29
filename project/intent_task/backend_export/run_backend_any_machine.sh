#!/bin/bash
# 在另一台 Linux + NVIDIA GPU 机器上准备并启动一个独立后端。
# 本脚本只管理 backend_export 自己的虚拟环境和进程，不停止其他服务。
if [ -z "${BASH_VERSION:-}" ] || shopt -oq posix 2>/dev/null; then
    exec bash "$0" "$@"
fi
set -euo pipefail

usage() {
    cat >&2 <<'EOF'
用法:
  HOME_MODEL_PATH=/path/to/model \
  HOME_BOS_INPUT_AK=... HOME_BOS_INPUT_SK=... \
  HOME_BOS_OUTPUT_AK=... HOME_BOS_OUTPUT_SK=... \
  ./run_backend_any_machine.sh <GPU号> <端口>

常用环境变量:
  PYTHON_BOOTSTRAP=python3.12   创建虚拟环境时使用的 Python
  VENV_DIR=.venv                虚拟环境目录
  INSTALL_DEPS=1               是否安装 requirements.txt
  BACKEND_HOST=127.0.0.1       后端监听地址
  HOME_RUNTIME_ROOT=...        运行数据和 SQLite 缓存目录
  PIP_INDEX_URL=...            可选的 Python 包索引地址
EOF
    exit 2
}

[ "$#" -eq 2 ] || usage
GPU=$1
PORT=$2
[[ "$GPU" =~ ^[0-9]+$ ]] || { echo "GPU号必须是非负整数" >&2; exit 1; }
[[ "$PORT" =~ ^[0-9]{1,5}$ ]] && ((10#$PORT >= 1 && 10#$PORT <= 65535)) \
    || { echo "端口必须是1～65535的整数" >&2; exit 1; }

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${VENV_DIR:-$ROOT/.venv}"
BOOTSTRAP_PYTHON="${PYTHON_BOOTSTRAP:-python3.12}"
INSTALL_DEPS="${INSTALL_DEPS:-1}"

: "${HOME_MODEL_PATH:?请设置 HOME_MODEL_PATH 指向模型目录}"
: "${HOME_BOS_INPUT_AK:?请设置输入 BOS AK}"
: "${HOME_BOS_INPUT_SK:?请设置输入 BOS SK}"
: "${HOME_BOS_OUTPUT_AK:?请设置输出 BOS AK}"
: "${HOME_BOS_OUTPUT_SK:?请设置输出 BOS SK}"
[ -d "$HOME_MODEL_PATH" ] || {
    echo "模型目录不存在: $HOME_MODEL_PATH" >&2
    exit 1
}

if [ ! -x "$VENV_DIR/bin/python" ]; then
    command -v "$BOOTSTRAP_PYTHON" >/dev/null 2>&1 || {
        echo "找不到 $BOOTSTRAP_PYTHON，请先安装 Python 3.12" >&2
        exit 1
    }
    "$BOOTSTRAP_PYTHON" -m venv "$VENV_DIR"
fi
PYTHON_BIN="${PYTHON_BIN:-$VENV_DIR/bin/python}"
[ -x "$PYTHON_BIN" ] || {
    echo "Python 不可执行: $PYTHON_BIN" >&2
    exit 1
}

if [ "$INSTALL_DEPS" = "1" ]; then
    "$PYTHON_BIN" -m pip install --upgrade pip
    "$PYTHON_BIN" -m pip install -r "$ROOT/requirements.txt"
fi

command -v nvidia-smi >/dev/null 2>&1 || {
    echo "找不到 nvidia-smi，请先安装匹配的 NVIDIA 驱动和 CUDA 运行环境" >&2
    exit 1
}
nvidia-smi -L >/dev/null || {
    echo "NVIDIA GPU 不可用" >&2
    exit 1
}
"$PYTHON_BIN" - "$GPU" "$PORT" <<'PY'
import socket
import sys

try:
    import torch
except Exception as exc:
    raise SystemExit(f"无法导入 PyTorch: {exc}")

gpu = int(sys.argv[1])
port = int(sys.argv[2])
if not torch.cuda.is_available():
    raise SystemExit("PyTorch 无法使用 CUDA")
if gpu >= torch.cuda.device_count():
    raise SystemExit(
        f"GPU {gpu} 不存在，当前可见 GPU 数量为 {torch.cuda.device_count()}"
    )
with socket.socket() as sock:
    try:
        sock.bind(("0.0.0.0", port))
    except OSError as exc:
        raise SystemExit(f"端口 {port} 不可用: {exc}")
print(f"PyTorch={torch.__version__}")
print(f"CUDA={torch.version.cuda}")
print(f"GPU={gpu}: {torch.cuda.get_device_name(gpu)}")
PY

export CUDA_VISIBLE_DEVICES="$GPU"
export HOME_SERVICE_NAME="${HOME_SERVICE_NAME:-portable-backend-gpu${GPU}}"
export HOME_SERVICE_PORT="$PORT"
export HOME_SERVICE_GPU_ID="$GPU"
export HOME_RUNTIME_ROOT="${HOME_RUNTIME_ROOT:-$ROOT/runtime_gpu${GPU}_port${PORT}}"
export HOME_LLM_MAX_MODEL_LEN="${HOME_LLM_MAX_MODEL_LEN:-8192}"
export HOME_LLM_GPU_MEMORY_UTILIZATION="${HOME_LLM_GPU_MEMORY_UTILIZATION:-0.85}"
export HOME_LLM_MAX_NUM_SEQS="${HOME_LLM_MAX_NUM_SEQS:-16}"
export HOME_LLM_TP_SIZE="${HOME_LLM_TP_SIZE:-1}"
export HOME_LLM_CACHE_ENABLED="${HOME_LLM_CACHE_ENABLED:-1}"
export HOME_LLM_CACHE_DB_PATH="${HOME_LLM_CACHE_DB_PATH:-$HOME_RUNTIME_ROOT/cache.db}"
export HOME_LLM_CACHE_DB_DIR="${HOME_LLM_CACHE_DB_DIR:-$HOME_RUNTIME_ROOT}"
export HOME_BOS_INPUT_HOST="${HOME_BOS_INPUT_HOST:-bj.bcebos.com}"
export HOME_BOS_INPUT_BUCKET="${HOME_BOS_INPUT_BUCKET:-customer-insight-dev}"
export HOME_BOS_OUTPUT_HOST="${HOME_BOS_OUTPUT_HOST:-bj.bcebos.com}"
export HOME_BOS_OUTPUT_BUCKET="${HOME_BOS_OUTPUT_BUCKET:-acg-algo-public}"
mkdir -p "$HOME_RUNTIME_ROOT"

cd "$ROOT/deploy"
echo "后端环境检查通过，启动 GPU$GPU、端口 $PORT"
echo "模型: $HOME_MODEL_PATH"
echo "运行目录: $HOME_RUNTIME_ROOT"
exec "$PYTHON_BIN" -m uvicorn services.home_service:app \
    --host "${BACKEND_HOST:-127.0.0.1}" \
    --port "$PORT" \
    --log-config services/home_uvicorn_log_config.json
