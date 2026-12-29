#!/bin/sh
set -eu

MODULE_NAME="${AGILE_MODULE_NAME:-car_intent_service}"
OUTPUT_DIR="output"
PACKAGE_DIR="$OUTPUT_DIR/$MODULE_NAME"
PROFILE="${1:-dev}"
PYTHON_ENV_SOURCE="${PYTHON_ENV_SOURCE:-${CONDA_PREFIX:-$HOME/miniforge3/envs/vllm}}"
PACKAGE_PYTHON_ENV="${PACKAGE_PYTHON_ENV:-1}"

rm -rf "$OUTPUT_DIR"
mkdir -p "$PACKAGE_DIR"

cp -rf app "$PACKAGE_DIR/"
cp -rf scripts "$PACKAGE_DIR/"
cp -f car_intent_client.py "$PACKAGE_DIR/"
cp -f README.md "$PACKAGE_DIR/"

if [ "$PACKAGE_PYTHON_ENV" = "1" ]; then
    if [ ! -d "$PYTHON_ENV_SOURCE" ]; then
        printf '%s\n' "Python env source not found: $PYTHON_ENV_SOURCE"
        printf '%s\n' "Set PYTHON_ENV_SOURCE=/path/to/python/env or PACKAGE_PYTHON_ENV=0 to skip."
        exit 1
    fi
    mkdir -p "$PACKAGE_DIR/python_env"
    if command -v conda-pack >/dev/null 2>&1; then
        conda-pack -p "$PYTHON_ENV_SOURCE" -o "$PACKAGE_DIR/python_env.tar.gz" --force
        tar -xzf "$PACKAGE_DIR/python_env.tar.gz" -C "$PACKAGE_DIR/python_env"
        rm -f "$PACKAGE_DIR/python_env.tar.gz"
    else
        printf '%s\n' "conda-pack not found, fallback to direct environment copy."
        tar \
            --exclude='__pycache__' \
            --exclude='*.pyc' \
            --exclude='*.pyo' \
            --exclude='conda-meta/*.json' \
            --exclude='pkgs' \
            -C "$PYTHON_ENV_SOURCE" -cf - . | tar -C "$PACKAGE_DIR/python_env" -xf -
    fi
fi

mkdir -p "$PACKAGE_DIR/runtime/logs" \
         "$PACKAGE_DIR/runtime/output" \
         "$PACKAGE_DIR/runtime/tmp"

find "$PACKAGE_DIR" -type d -name '__pycache__' -prune -exec rm -rf {} +
find "$PACKAGE_DIR" -type f \( -name '*.pyc' -o -name '*.pyo' \) -delete

chmod +x "$PACKAGE_DIR/scripts/"*.sh 2>/dev/null || true

printf '%s\n' "Build profile: $PROFILE"
printf '%s\n' "Module: $MODULE_NAME"
printf '%s\n' "Package directory: $PACKAGE_DIR"
printf '%s\n' "Finish"
