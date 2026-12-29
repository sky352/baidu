#!/usr/bin/env bash
# Support invocation as: bash scripts/start_shared_gateway.sh PORT BACKEND_URL
if [ -z "${BASH_VERSION:-}" ]; then
    exec bash "$0" "$@"
fi
set -euo pipefail

die() {
    printf '%s\n' "$1" >&2
    exit 2
}

[[ $# -eq 2 ]] || die '用法: bash scripts/start_shared_gateway.sh 网关端口 后端URL'
PORT=$1
BACKEND_URL=$2
[[ $PORT =~ ^[0-9]{1,5}$ ]] || die '网关端口必须为 1-65535 的整数'
PORT=$((10#$PORT))
(( PORT >= 1 && PORT <= 65535 )) || die '网关端口必须为 1-65535 的整数'

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
WORK_DIR=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd -P)
DEPLOY_ENV_FILE=${DEPLOY_ENV_FILE:-$WORK_DIR/deploy.env}
if [ -f "$DEPLOY_ENV_FILE" ]; then
    set -a
    # shellcheck disable=SC1090
    . "$DEPLOY_ENV_FILE"
    set +a
fi
PYTHON_BIN=${PYTHON_BIN:-$WORK_DIR/python_env/bin/python}
PYTHON_ENV_DIR=${PYTHON_ENV_DIR:-$WORK_DIR/python_env}
if [ -x "$PYTHON_ENV_DIR/bin/conda-unpack" ] && [ ! -f "$PYTHON_ENV_DIR/.conda_unpacked" ]; then
    "$PYTHON_ENV_DIR/bin/conda-unpack"
    touch "$PYTHON_ENV_DIR/.conda_unpacked"
fi
command -v "$PYTHON_BIN" >/dev/null 2>&1 || die 'PYTHON_BIN 指定的 Python 不可用'
"$PYTHON_BIN" - "$BACKEND_URL" <<'PY'
import sys
from urllib.parse import urlsplit

try:
    raw = sys.argv[1]
    url = urlsplit(raw)
    if (
        any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in raw)
        or any(c in raw for c in (",", "\\", "?", "#"))
        or url.scheme not in {"http", "https"}
        or not url.hostname
        or url.username is not None
        or url.password is not None
        or url.netloc.endswith(":")
        or (url.port is not None and not 1 <= url.port <= 65535)
    ):
        raise ValueError
except ValueError:
    sys.exit("后端URL必须是合法的 HTTP(S) 地址，端口为 1-65535，且不含认证信息、查询或片段")
PY

while [[ $BACKEND_URL == */ ]]; do
    BACKEND_URL=${BACKEND_URL%/}
done
export SHARED_INTENT_BACKEND_ENABLED=1
export SHARED_INTENT_BACKEND="$BACKEND_URL"
export CAR_BACKENDS="$BACKEND_URL"
export BOS_INPUT_AK="${BOS_INPUT_AK:-${HOME_BOS_INPUT_AK:-}}"
export BOS_INPUT_SK="${BOS_INPUT_SK:-${HOME_BOS_INPUT_SK:-}}"
export BOS_INPUT_HOST="${BOS_INPUT_HOST:-${HOME_BOS_INPUT_HOST:-bj.bcebos.com}}"
export BOS_OUTPUT_AK="${BOS_OUTPUT_AK:-${HOME_BOS_OUTPUT_AK:-}}"
export BOS_OUTPUT_SK="${BOS_OUTPUT_SK:-${HOME_BOS_OUTPUT_SK:-}}"
export BOS_OUTPUT_HOST="${BOS_OUTPUT_HOST:-${HOME_BOS_OUTPUT_HOST:-bj.bcebos.com}}"
export BOS_IN_BUCKETS="${BOS_IN_BUCKETS:-${HOME_BOS_INPUT_BUCKET:-}}"
export BOS_OUT_BUCKET="${BOS_OUT_BUCKET:-${HOME_BOS_OUTPUT_BUCKET:-}}"
[[ -n ${BOS_INPUT_AK//[[:space:]]/} ]] || die '请设置 BOS_INPUT_AK 或 HOME_BOS_INPUT_AK'
[[ -n ${BOS_INPUT_SK//[[:space:]]/} ]] || die '请设置 BOS_INPUT_SK 或 HOME_BOS_INPUT_SK'
[[ -n ${BOS_OUTPUT_AK//[[:space:]]/} ]] || die '请设置 BOS_OUTPUT_AK 或 HOME_BOS_OUTPUT_AK'
[[ -n ${BOS_OUTPUT_SK//[[:space:]]/} ]] || die '请设置 BOS_OUTPUT_SK 或 HOME_BOS_OUTPUT_SK'
[[ -n ${BOS_OUT_BUCKET//[[:space:]]/} ]] || die '请设置 BOS_OUT_BUCKET 或 HOME_BOS_OUTPUT_BUCKET'

export SHARED_DIR="$WORK_DIR/runtime/shared"
export LOCAL_OUTPUT_ROOT="$WORK_DIR/runtime/output"
mkdir -p -- "$SHARED_DIR" "$LOCAL_OUTPUT_ROOT"
export GATEWAY_PORT_HINT="$PORT"
GATEWAY_HOST=${GATEWAY_HOST:-127.0.0.1}

exec "$PYTHON_BIN" -m uvicorn app.gateway.shared:app \
    --app-dir "$WORK_DIR" --host "$GATEWAY_HOST" --port "$PORT"
