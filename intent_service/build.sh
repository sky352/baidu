#!/bin/sh
set -eu

# CI invokes this script from the repository root, while the files to package
# (app/, scripts/, README.md, etc.) live beside this script.  Always build
# relative to the script directory so local and CI invocations behave alike.
BUILD_ROOT=$(pwd)
SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$SCRIPT_DIR"

MODULE_NAME="${AGILE_MODULE_NAME:-intent_service}"
# iCode uploads artifacts from the directory where it launches this script.
# Keep the package at that root even though source files are read from here.
OUTPUT_DIR="${BUILD_OUTPUT_DIR:-$BUILD_ROOT/output}"
PACKAGE_DIR="$OUTPUT_DIR/$MODULE_NAME"
PROFILE="${1:-dev}"
PYTHON_ENV_SOURCE="${PYTHON_ENV_SOURCE:-${CONDA_PREFIX:-$HOME/miniforge3/envs/vllm}}"
PACKAGE_PYTHON_ENV="${PACKAGE_PYTHON_ENV:-1}"
ALLOW_UNSAFE_ENV_COPY="${ALLOW_UNSAFE_ENV_COPY:-0}"
CONDA_PACK_BIN="${CONDA_PACK_BIN:-}"

if [ -z "$CONDA_PACK_BIN" ]; then
    if command -v conda-pack >/dev/null 2>&1; then
        CONDA_PACK_BIN=$(command -v conda-pack)
    elif [ -x "$PYTHON_ENV_SOURCE/bin/conda-pack" ]; then
        CONDA_PACK_BIN="$PYTHON_ENV_SOURCE/bin/conda-pack"
    fi
fi

if [ "$PACKAGE_PYTHON_ENV" = "1" ]; then
    if [ ! -d "$PYTHON_ENV_SOURCE" ]; then
        printf '%s\n' "Python env source not found: $PYTHON_ENV_SOURCE"
        printf '%s\n' "Set PYTHON_ENV_SOURCE=/path/to/python/env or PACKAGE_PYTHON_ENV=0 to skip."
        exit 1
    fi
    if [ ! -x "$CONDA_PACK_BIN" ] && [ "$ALLOW_UNSAFE_ENV_COPY" != "1" ]; then
        printf '%s\n' "conda-pack is required for a portable runtime package."
        printf '%s\n' "Install conda-pack in the build environment, or set PACKAGE_PYTHON_ENV=0 for a code-only package."
        printf '%s\n' "For diagnostic use only, ALLOW_UNSAFE_ENV_COPY=1 permits a non-portable direct copy."
        exit 1
    fi
fi

rm -rf "$OUTPUT_DIR"
mkdir -p "$PACKAGE_DIR"

cp -rf app "$PACKAGE_DIR/"
cp -rf scripts "$PACKAGE_DIR/"
if [ -d docs ]; then
    cp -rf docs "$PACKAGE_DIR/"
fi
if [ -d deploy ]; then
    cp -rf deploy "$PACKAGE_DIR/"
fi
cp -f car_intent_client.py "$PACKAGE_DIR/"
cp -f README.md "$PACKAGE_DIR/"
cp -f DEPLOYMENT.md "$PACKAGE_DIR/"
cp -f deploy.env.example "$PACKAGE_DIR/"
cp -f requirements.txt "$PACKAGE_DIR/"
if [ -f requirements.lock.txt ]; then
    cp -f requirements.lock.txt "$PACKAGE_DIR/"
fi

if [ "$PACKAGE_PYTHON_ENV" = "1" ]; then
    mkdir -p "$PACKAGE_DIR/python_env"
    if [ -x "$CONDA_PACK_BIN" ]; then
        "$CONDA_PACK_BIN" -p "$PYTHON_ENV_SOURCE" -o "$PACKAGE_DIR/python_env.tar.gz" --force
        tar -xzf "$PACKAGE_DIR/python_env.tar.gz" -C "$PACKAGE_DIR/python_env"
        rm -f "$PACKAGE_DIR/python_env.tar.gz"
    elif [ "$ALLOW_UNSAFE_ENV_COPY" = "1" ]; then
        printf '%s\n' "WARNING: conda-pack not found; copying the environment because ALLOW_UNSAFE_ENV_COPY=1."
        printf '%s\n' "The resulting environment may contain absolute paths and is not guaranteed to work on another machine."
        tar \
            --exclude='__pycache__' \
            --exclude='*.pyc' \
            --exclude='*.pyo' \
            --exclude='conda-meta/*.json' \
            --exclude='pkgs' \
            -C "$PYTHON_ENV_SOURCE" -cf - . | tar -C "$PACKAGE_DIR/python_env" -xf -
    else
        # The preflight above only permits this branch with an explicit opt-in.
        exit 1
    fi
fi

# Record the exact Python packages used for this build.  `pip list` keeps
# name==version for conda-installed packages, unlike `pip freeze` file:// URLs.
if [ -x "$PYTHON_ENV_SOURCE/bin/python" ]; then
    "$PYTHON_ENV_SOURCE/bin/python" -m pip list --format=freeze \
        > "$PACKAGE_DIR/requirements.lock.txt" 2>/dev/null || true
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
