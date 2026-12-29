#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK_DIR="${WORK_DIR:-$(cd "$SCRIPT_DIR/.." && pwd)}"
DEPLOY_ENV_FILE="${DEPLOY_ENV_FILE:-$WORK_DIR/deploy.env}"

if [ ! -f "$DEPLOY_ENV_FILE" ]; then
    echo "Missing deployment configuration: $DEPLOY_ENV_FILE" >&2
    echo "Copy deploy.env.example to deploy.env and fill it with target-machine values." >&2
    exit 1
fi

set -a
# shellcheck disable=SC1090
. "$DEPLOY_ENV_FILE"
set +a

PYTHON_ENV_DIR="${PYTHON_ENV_DIR:-$WORK_DIR/python_env}"
PYTHON_BIN="${PYTHON_BIN:-$PYTHON_ENV_DIR/bin/python}"
CAR_SERVICE_GPU_ID="${CAR_SERVICE_GPU_ID:-}"
CAR_DEFAULT_MODEL_PATH="${CAR_DEFAULT_MODEL_PATH:-}"
SHARED_DIR="${SHARED_DIR:-$WORK_DIR/runtime/tmp}"
LOCAL_OUTPUT_ROOT="${LOCAL_OUTPUT_ROOT:-$WORK_DIR/runtime/output}"
CAR_INTENT_CACHE_PATH="${CAR_INTENT_CACHE_PATH:-$WORK_DIR/runtime/cache/query_cache.pkl}"

fail() { echo "[FAIL] $*" >&2; exit 1; }
ok() { echo "[ OK ] $*"; }

if [ -x "$PYTHON_ENV_DIR/bin/conda-unpack" ] && [ ! -f "$PYTHON_ENV_DIR/.conda_unpacked" ]; then
    "$PYTHON_ENV_DIR/bin/conda-unpack" || fail "conda-unpack failed for $PYTHON_ENV_DIR"
    touch "$PYTHON_ENV_DIR/.conda_unpacked"
    ok "relocated packaged Conda environment"
fi

[ -x "$PYTHON_BIN" ] || fail "Python executable is unavailable: $PYTHON_BIN"
ok "python: $PYTHON_BIN"

command -v nvidia-smi >/dev/null 2>&1 || fail "nvidia-smi is unavailable; install a compatible NVIDIA driver"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || fail "NVIDIA driver/GPU query failed"
ok "NVIDIA driver and GPU are available"

[ -n "$CAR_SERVICE_GPU_ID" ] && [ "$CAR_SERVICE_GPU_ID" != "auto" ] || fail "CAR_SERVICE_GPU_ID must be one fixed GPU for resident deployment"
[ -d "$CAR_DEFAULT_MODEL_PATH" ] || fail "Model directory is missing: $CAR_DEFAULT_MODEL_PATH"
[ -f "$CAR_DEFAULT_MODEL_PATH/config.json" ] || fail "Model config.json is missing: $CAR_DEFAULT_MODEL_PATH/config.json"
ok "model: $CAR_DEFAULT_MODEL_PATH"

for dir in "$SHARED_DIR" "$LOCAL_OUTPUT_ROOT" "$(dirname "$CAR_INTENT_CACHE_PATH")"; do
    mkdir -p "$dir"
    [ -w "$dir" ] || fail "Directory is not writable: $dir"
done
ok "runtime directories are writable"

for key in BOS_INPUT_AK BOS_INPUT_SK BOS_OUTPUT_AK BOS_OUTPUT_SK BOS_OUT_BUCKET; do
    value="${!key:-}"
    [ -n "$value" ] && [[ "$value" != '<'*'>' ]] || fail "$key is not configured"
done
ok "required BOS configuration is present"

"$PYTHON_BIN" - <<'PY'
import importlib
import sys
required = (
    "torch", "vllm", "transformers", "fastapi", "uvicorn", "httpx",
    "numpy", "pandas", "pyarrow", "requests", "baidubce", "json_repair", "loguru",
)
missing = []
for name in required:
    try:
        module = importlib.import_module(name)
        print(f"[ OK ] python package {name}={getattr(module, '__version__', 'installed')}")
    except Exception as exc:
        missing.append(f"{name}: {exc}")
if missing:
    print("[FAIL] missing or broken Python packages:\n" + "\n".join(missing), file=sys.stderr)
    raise SystemExit(1)
import torch
if not torch.cuda.is_available():
    print("[FAIL] torch cannot access CUDA", file=sys.stderr)
    raise SystemExit(1)
print(f"[ OK ] torch CUDA={torch.version.cuda}, devices={torch.cuda.device_count()}")
PY

echo "Preflight passed. Start the service with: bash scripts/start_car_resident_gpu_service.sh"
