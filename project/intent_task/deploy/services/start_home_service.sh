#!/bin/bash
set -euo pipefail
umask 0002

DEPLOY_ROOT="${DEPLOY_ROOT:-/ssd3/qianxiyu/project/intent_task/deploy}"
SERVICE_HOST="${SERVICE_HOST:-0.0.0.0}"
HOME_SERVICE_GPU_ID="${HOME_SERVICE_GPU_ID:-6}"
HOME_SERVICE_PORT="${HOME_SERVICE_PORT:-8093}"
PYTHON_BIN="${PYTHON_BIN:-/ssd3/qianxiyu/miniforge3/envs/vllm/bin/python}"
HOME_MODEL_PATH="${HOME_MODEL_PATH:-/ssd3/qianxiyu/Qwen3-30B-A3B-Instruct-2507}"
HOME_RUNTIME_ROOT="${HOME_RUNTIME_ROOT:-$DEPLOY_ROOT/services/runtime}"
HOME_LLM_CACHE_ENABLED="${HOME_LLM_CACHE_ENABLED:-1}"
HOME_LLM_CACHE_DB_PATH="${HOME_LLM_CACHE_DB_PATH:-$HOME_RUNTIME_ROOT/car_llm_query_cache.db}"
HOME_BOS_OUTPUT_BUCKET="${HOME_BOS_OUTPUT_BUCKET:-${BOS_OUT_BUCKET:-acg-algo-public}}"
HOME_LOG_CONFIG="${HOME_LOG_CONFIG:-$DEPLOY_ROOT/services/home_uvicorn_log_config.json}"
LOG_DIR="$DEPLOY_ROOT/log"

mkdir -p "$LOG_DIR"
cd "$DEPLOY_ROOT"

HOME_SERVICE_NAME="home-resident-gpu${HOME_SERVICE_GPU_ID}"
HOME_LOG="$LOG_DIR/${HOME_SERVICE_NAME}_port${HOME_SERVICE_PORT}.log"
HOME_PID_FILE="$LOG_DIR/${HOME_SERVICE_NAME}_port${HOME_SERVICE_PORT}.pid"

{
    echo "$(date '+%Y-%m-%d %H:%M:%S') =========================================="
    echo "$(date '+%Y-%m-%d %H:%M:%S') Resident home intent service startup"
    echo "$(date '+%Y-%m-%d %H:%M:%S') =========================================="
    echo "$(date '+%Y-%m-%d %H:%M:%S') service=home-intent-deploy"
    echo "$(date '+%Y-%m-%d %H:%M:%S') DEPLOY_ROOT=$DEPLOY_ROOT"
    echo "$(date '+%Y-%m-%d %H:%M:%S') SERVICE_HOST=$SERVICE_HOST"
    echo "$(date '+%Y-%m-%d %H:%M:%S') HOME_SERVICE_GPU_ID=$HOME_SERVICE_GPU_ID"
    echo "$(date '+%Y-%m-%d %H:%M:%S') HOME_SERVICE_PORT=$HOME_SERVICE_PORT"
    echo "$(date '+%Y-%m-%d %H:%M:%S') PYTHON_BIN=$PYTHON_BIN"
    echo "$(date '+%Y-%m-%d %H:%M:%S') HOME_MODEL_PATH=$HOME_MODEL_PATH"
    echo "$(date '+%Y-%m-%d %H:%M:%S') HOME_RUNTIME_ROOT=$HOME_RUNTIME_ROOT"
    echo "$(date '+%Y-%m-%d %H:%M:%S') HOME_LLM_CACHE_ENABLED=$HOME_LLM_CACHE_ENABLED"
    echo "$(date '+%Y-%m-%d %H:%M:%S') HOME_LLM_CACHE_DB_PATH=$HOME_LLM_CACHE_DB_PATH"
    echo "$(date '+%Y-%m-%d %H:%M:%S') HOME_LOG_CONFIG=$HOME_LOG_CONFIG"
    echo "$(date '+%Y-%m-%d %H:%M:%S') HOME_BOS_HOST=${HOME_BOS_HOST:-${bosHost:-${BOS_HOST:-bj.bcebos.com}}}"
    echo "$(date '+%Y-%m-%d %H:%M:%S') HOME_BOS_BUCKET=${HOME_BOS_BUCKET:-${bosBucket:-${BOS_BUCKET:-customer-insight-dev}}}"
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
    HOME_BOS_OUTPUT_BUCKET="$HOME_BOS_OUTPUT_BUCKET" \
    CC="/ssd3/qianxiyu/miniforge3/envs/vllm/bin/gcc" \
    CXX="/ssd3/qianxiyu/miniforge3/envs/vllm/bin/g++" \
    PATH="/ssd3/qianxiyu/miniforge3/envs/vllm/bin:$PATH" \
    "$PYTHON_BIN" -m uvicorn services.home_service:app --host "$SERVICE_HOST" --port "$HOME_SERVICE_PORT" --log-config "$HOME_LOG_CONFIG" \
    >> "$HOME_LOG" 2>&1 < /dev/null &
HOME_PID=$!
echo "$HOME_PID" > "$HOME_PID_FILE"

echo "pid=$HOME_PID"
echo "pid_file=$HOME_PID_FILE"
echo "log=$HOME_LOG"
echo "health: curl -sS http://127.0.0.1:${HOME_SERVICE_PORT}/health"
echo "stop: kill $HOME_PID"
echo "=========================================="
