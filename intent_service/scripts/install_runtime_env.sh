#!/bin/bash
# Create a local Python runtime and install the dependencies needed by this
# service. This is intended for a Linux NVIDIA GPU machine with network access.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK_DIR="${WORK_DIR:-$(cd "$SCRIPT_DIR/.." && pwd)}"
PYTHON_BOOTSTRAP="${PYTHON_BOOTSTRAP:-python3}"
PYTHON_ENV_DIR="${PYTHON_ENV_DIR:-$WORK_DIR/python_env}"
REQUIREMENTS_FILE="${REQUIREMENTS_FILE:-$WORK_DIR/requirements.txt}"

[ -f "$REQUIREMENTS_FILE" ] || {
    echo "Requirements file not found: $REQUIREMENTS_FILE" >&2
    exit 1
}

command -v "$PYTHON_BOOTSTRAP" >/dev/null 2>&1 || {
    echo "Python bootstrap executable not found: $PYTHON_BOOTSTRAP" >&2
    exit 1
}

"$PYTHON_BOOTSTRAP" - <<'PY'
import sys
if sys.version_info < (3, 10):
    raise SystemExit("Python 3.10 or newer is required")
PY

if [ ! -x "$PYTHON_ENV_DIR/bin/python" ]; then
    "$PYTHON_BOOTSTRAP" -m venv "$PYTHON_ENV_DIR"
fi

PYTHON_BIN="$PYTHON_ENV_DIR/bin/python"
"$PYTHON_BIN" -m pip install --upgrade pip
"$PYTHON_BIN" -m pip install -r "$REQUIREMENTS_FILE"

"$PYTHON_BIN" - <<'PY'
import fastapi
import torch
import transformers
import vllm
from baidubce.services.bos.bos_client import BosClient
from json_repair import repair_json
import loguru

print(f"vLLM={vllm.__version__}")
print(f"PyTorch={torch.__version__}")
print(f"PyTorch CUDA build={torch.version.cuda}")
print(f"CUDA available={torch.cuda.is_available()}")
PY

"$PYTHON_BIN" -m pip freeze > "$WORK_DIR/requirements.lock.txt"
echo "Runtime installed: $PYTHON_ENV_DIR"
echo "Locked dependencies: $WORK_DIR/requirements.lock.txt"
echo "Next: bash scripts/preflight.sh"
