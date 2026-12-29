#!/bin/bash
set -euo pipefail
umask 0002

DEPLOY_ROOT="${DEPLOY_ROOT:-/ssd3/qianxiyu/project/intent_task/deploy}"
SERVICE_HOST="${SERVICE_HOST:-127.0.0.1}"
HOME_SERVICE_GPU_ID="${HOME_SERVICE_GPU_ID:-6}"
HOME_SERVICE_PORT="${HOME_SERVICE_PORT:-8094}"
PYTHON_BIN="${PYTHON_BIN:-/ssd3/qianxiyu/miniforge3/envs/vllm/bin/python}"
HOME_MODEL_PATH="${HOME_MODEL_PATH:-/ssd3/qianxiyu/Qwen3-30B-A3B-Instruct-2507}"
HOME_RUNTIME_ROOT="${HOME_RUNTIME_ROOT:-$DEPLOY_ROOT/services/runtime}"
HOME_LLM_CACHE_ENABLED="${HOME_LLM_CACHE_ENABLED:-1}"
HOME_LLM_CACHE_DB_PATH="${HOME_LLM_CACHE_DB_PATH:-$HOME_RUNTIME_ROOT/home_llm_query_cache.db}"
HOME_LLM_CACHE_DB_DIR="${HOME_LLM_CACHE_DB_DIR:-$HOME_RUNTIME_ROOT}"
HOME_PROMPT_ROOT="${HOME_PROMPT_ROOT:-$DEPLOY_ROOT/prompts}"
HOME_LOG_CONFIG="${HOME_LOG_CONFIG:-$DEPLOY_ROOT/services/home_uvicorn_log_config.json}"
LOG_DIR="$DEPLOY_ROOT/log"

mkdir -p "$LOG_DIR" "$HOME_RUNTIME_ROOT"
cd "$DEPLOY_ROOT"

HOME_SERVICE_NAME="home-backend-gpu${HOME_SERVICE_GPU_ID}"
HOME_LOG="$LOG_DIR/${HOME_SERVICE_NAME}_port${HOME_SERVICE_PORT}.log"
HOME_PID_FILE="$LOG_DIR/${HOME_SERVICE_NAME}_port${HOME_SERVICE_PORT}.pid"

{
    echo "$(date '+%Y-%m-%d %H:%M:%S') =========================================="
    echo "$(date '+%Y-%m-%d %H:%M:%S') Home backend service startup"
    echo "$(date '+%Y-%m-%d %H:%M:%S') =========================================="
    echo "$(date '+%Y-%m-%d %H:%M:%S') service=home-intent-backend"
    echo "$(date '+%Y-%m-%d %H:%M:%S') DEPLOY_ROOT=$DEPLOY_ROOT"
    echo "$(date '+%Y-%m-%d %H:%M:%S') SERVICE_HOST=$SERVICE_HOST"
    echo "$(date '+%Y-%m-%d %H:%M:%S') HOME_SERVICE_GPU_ID=$HOME_SERVICE_GPU_ID"
    echo "$(date '+%Y-%m-%d %H:%M:%S') HOME_SERVICE_PORT=$HOME_SERVICE_PORT"
    echo "$(date '+%Y-%m-%d %H:%M:%S') HOME_MODEL_PATH=$HOME_MODEL_PATH"
    echo "$(date '+%Y-%m-%d %H:%M:%S') HOME_RUNTIME_ROOT=$HOME_RUNTIME_ROOT"
    echo "$(date '+%Y-%m-%d %H:%M:%S') HOME_LLM_CACHE_ENABLED=$HOME_LLM_CACHE_ENABLED"
    echo "$(date '+%Y-%m-%d %H:%M:%S') HOME_LLM_CACHE_DB_PATH=$HOME_LLM_CACHE_DB_PATH"
    echo "$(date '+%Y-%m-%d %H:%M:%S') HOME_LLM_CACHE_DB_DIR=$HOME_LLM_CACHE_DB_DIR"
    echo "$(date '+%Y-%m-%d %H:%M:%S') HOME_PROMPT_ROOT=$HOME_PROMPT_ROOT"
    echo "$(date '+%Y-%m-%d %H:%M:%S') HOME_LOG_CONFIG=$HOME_LOG_CONFIG"
    echo "$(date '+%Y-%m-%d %H:%M:%S') log=$HOME_LOG"
    echo "$(date '+%Y-%m-%d %H:%M:%S') =========================================="
} >> "$HOME_LOG" 2>&1

setsid nohup env \
    CUDA_VISIBLE_DEVICES="$HOME_SERVICE_GPU_ID" \
    HOME_SERVICE_NAME="$HOME_SERVICE_NAME" \
    HOME_SERVICE_PORT="$HOME_SERVICE_PORT" \
    HOME_SERVICE_GPU_ID="$HOME_SERVICE_GPU_ID" \
    HOME_MODEL_PATH="$HOME_MODEL_PATH" \
    HOME_RUNTIME_ROOT="$HOME_RUNTIME_ROOT" \
    HOME_LLM_CACHE_ENABLED="$HOME_LLM_CACHE_ENABLED" \
    HOME_LLM_CACHE_DB_PATH="$HOME_LLM_CACHE_DB_PATH" \
    HOME_LLM_CACHE_DB_DIR="$HOME_LLM_CACHE_DB_DIR" \
    HOME_PROMPT_ROOT="$HOME_PROMPT_ROOT" \
    CC="/ssd3/qianxiyu/miniforge3/envs/vllm/bin/gcc" \
    CXX="/ssd3/qianxiyu/miniforge3/envs/vllm/bin/g++" \
    PATH="/ssd3/qianxiyu/miniforge3/envs/vllm/bin:$PATH" \
    "$PYTHON_BIN" -m uvicorn services.home_service:app --host "$SERVICE_HOST" --port "$HOME_SERVICE_PORT" --log-config "$HOME_LOG_CONFIG" \
    >> "$HOME_LOG" 2>&1 < /dev/null &
HOME_PID=$!
echo "$HOME_PID" > "$HOME_PID_FILE"

chown qianxiyu:DOORGOD "$HOME_LOG" "$HOME_PID_FILE" 2>/dev/null || true
chmod ug+rw "$HOME_LOG" "$HOME_PID_FILE" 2>/dev/null || true

echo "pid=$HOME_PID"
echo "pid_file=$HOME_PID_FILE"
echo "log=$HOME_LOG"
echo "health: curl -sS http://127.0.0.1:${HOME_SERVICE_PORT}/health"
echo "stop: kill $HOME_PID"
echo "=========================================="
