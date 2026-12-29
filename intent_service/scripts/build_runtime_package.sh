#!/bin/bash
# Build a release artifact that contains the verified vLLM/PyTorch runtime.
# Supply either PYTHON_ENV_SOURCE (an extracted environment directory) or
# RUNTIME_ENV_ARCHIVE (a tar archive whose root contains bin/python).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SERVICE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_DIR="$(cd "$SERVICE_DIR/.." && pwd)"
BUILD_PROFILE="${1:-runtime}"
TEMP_RUNTIME_DIR=""

cleanup() {
    if [ -n "$TEMP_RUNTIME_DIR" ] && [ -d "$TEMP_RUNTIME_DIR" ]; then
        rm -rf -- "$TEMP_RUNTIME_DIR"
    fi
}
trap cleanup EXIT

if [ -n "${PYTHON_ENV_SOURCE:-}" ]; then
    RUNTIME_SOURCE="$PYTHON_ENV_SOURCE"
elif [ -n "${RUNTIME_ENV_ARCHIVE:-}" ]; then
    [ -f "$RUNTIME_ENV_ARCHIVE" ] || {
        echo "Runtime environment archive not found: $RUNTIME_ENV_ARCHIVE" >&2
        exit 1
    }
    TEMP_RUNTIME_DIR="$(mktemp -d "${TMPDIR:-/tmp}/car-intent-runtime.XXXXXX")"
    tar -xf "$RUNTIME_ENV_ARCHIVE" -C "$TEMP_RUNTIME_DIR"
    RUNTIME_SOURCE="$TEMP_RUNTIME_DIR"
else
    echo "Set PYTHON_ENV_SOURCE or RUNTIME_ENV_ARCHIVE to a verified Linux vLLM environment." >&2
    exit 1
fi

[ -x "$RUNTIME_SOURCE/bin/python" ] || {
    echo "Runtime environment does not contain executable bin/python: $RUNTIME_SOURCE" >&2
    exit 1
}

"$RUNTIME_SOURCE/bin/python" - <<'PY'
import torch
import vllm

print(f"Packaging vLLM={vllm.__version__}")
print(f"Packaging PyTorch={torch.__version__}, CUDA={torch.version.cuda}")
PY

cd "$REPO_DIR"
PYTHON_ENV_SOURCE="$RUNTIME_SOURCE" \
PACKAGE_PYTHON_ENV=1 \
sh intent_service/build.sh "$BUILD_PROFILE"
