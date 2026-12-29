#!/bin/bash
set -euo pipefail
umask 0002

DEPLOY_ROOT="${DEPLOY_ROOT:-/ssd3/qianxiyu/project/intent_task/deploy}"
SERVICE_HOST="${SERVICE_HOST:-127.0.0.1}"
HOME_SERVICE_GPU_ID="${HOME_SERVICE_GPU_ID:-6}"
HOME_SERVICE_PORT="${HOME_SERVICE_PORT:-8096}"
PYTHON_BIN="${PYTHON_BIN:-/ssd3/qianxiyu/miniforge3/envs/vllm/bin/python}"
HOME_MODEL_PATH="${HOME_MODEL_PATH:-/ssd3/qianxiyu/Qwen3-30B-A3B-Instruct-2507}"
HOME_RUNTIME_ROOT="${HOME_RUNTIME_ROOT:-/ssd3/qianxiyu/project/intent_task/runtime_shared}"
HOME_PROMPT_ROOT="${HOME_PROMPT_ROOT:-$DEPLOY_ROOT/prompts}"
HOME_LLM_CACHE_ENABLED="${HOME_LLM_CACHE_ENABLED:-1}"
HOME_LLM_CACHE_DB_PATH="${HOME_LLM_CACHE_DB_PATH:-$HOME_RUNTIME_ROOT/home_llm_query_cache.db}"
HOME_LLM_CACHE_DB_DIR="${HOME_LLM_CACHE_DB_DIR:-$HOME_RUNTIME_ROOT}"
HOME_LOG_CONFIG="${HOME_LOG_CONFIG:-$DEPLOY_ROOT/services/home_uvicorn_log_config.json}"
HOME_LOG="${HOME_LOG:-$DEPLOY_ROOT/../shared_intent_backend_8096.log}"
HOME_PID_FILE="${HOME_PID_FILE:-$DEPLOY_ROOT/log/shared-intent-gpu6_port8096.pid}"

INPUT_AK="${HOME_BOS_INPUT_AK:-${HOME_BOS_AK:-${bosAK:-}}}"
INPUT_SK="${HOME_BOS_INPUT_SK:-${HOME_BOS_SK:-${bosSK:-}}}"
INPUT_HOST="${HOME_BOS_INPUT_HOST:-${HOME_BOS_HOST:-${BOS_HOST:-bj.bcebos.com}}}"
INPUT_BUCKET="${HOME_BOS_INPUT_BUCKET:-${HOME_BOS_BUCKET:-customer-insight-dev}}"
OUTPUT_AK="${HOME_BOS_OUTPUT_AK:-${BOS_AK:-${bosAK:-}}}"
OUTPUT_SK="${HOME_BOS_OUTPUT_SK:-${BOS_SK:-${bosSK:-}}}"
OUTPUT_HOST="${HOME_BOS_OUTPUT_HOST:-${BOS_HOST:-bj.bcebos.com}}"
OUTPUT_BUCKET="${HOME_BOS_OUTPUT_BUCKET:-${BOS_OUT_BUCKET:-acg-algo-public}}"

if [ -z "$INPUT_AK" ] || [ -z "$INPUT_SK" ] || [ -z "$OUTPUT_AK" ] || [ -z "$OUTPUT_SK" ]; then
    echo "BOS credentials are required:"
    echo "  HOME_BOS_INPUT_AK/HOME_BOS_INPUT_SK"
    echo "  HOME_BOS_OUTPUT_AK/HOME_BOS_OUTPUT_SK"
    exit 1
fi

mkdir -p "$DEPLOY_ROOT/log" "$HOME_RUNTIME_ROOT"
cd "$DEPLOY_ROOT"
HOME_SERVICE_NAME="${HOME_SERVICE_NAME:-shared-intent-gpu${HOME_SERVICE_GPU_ID}}"

{
    echo "$(date '+%Y-%m-%d %H:%M:%S') Shared intent resident service startup"
    echo "$(date '+%Y-%m-%d %H:%M:%S') gpu=$HOME_SERVICE_GPU_ID port=$HOME_SERVICE_PORT"
    echo "$(date '+%Y-%m-%d %H:%M:%S') model=$HOME_MODEL_PATH"
    echo "$(date '+%Y-%m-%d %H:%M:%S') input_bos=$INPUT_HOST/$INPUT_BUCKET"
    echo "$(date '+%Y-%m-%d %H:%M:%S') output_bos=$OUTPUT_HOST/$OUTPUT_BUCKET"
    echo "$(date '+%Y-%m-%d %H:%M:%S') log=$HOME_LOG"
} >> "$HOME_LOG" 2>&1

setsid nohup env \
    CUDA_VISIBLE_DEVICES="$HOME_SERVICE_GPU_ID" \
    HOME_SERVICE_NAME="$HOME_SERVICE_NAME" \
    HOME_SERVICE_PORT="$HOME_SERVICE_PORT" \
    HOME_SERVICE_GPU_ID="$HOME_SERVICE_GPU_ID" \
    HOME_MODEL_PATH="$HOME_MODEL_PATH" \
    HOME_RUNTIME_ROOT="$HOME_RUNTIME_ROOT" \
    HOME_PROMPT_ROOT="$HOME_PROMPT_ROOT" \
    HOME_LLM_CACHE_ENABLED="$HOME_LLM_CACHE_ENABLED" \
    HOME_LLM_CACHE_DB_PATH="$HOME_LLM_CACHE_DB_PATH" \
    HOME_LLM_CACHE_DB_DIR="$HOME_LLM_CACHE_DB_DIR" \
    HOME_BOS_INPUT_AK="$INPUT_AK" \
    HOME_BOS_INPUT_SK="$INPUT_SK" \
    HOME_BOS_INPUT_HOST="$INPUT_HOST" \
    HOME_BOS_INPUT_BUCKET="$INPUT_BUCKET" \
    HOME_BOS_OUTPUT_AK="$OUTPUT_AK" \
    HOME_BOS_OUTPUT_SK="$OUTPUT_SK" \
    HOME_BOS_OUTPUT_HOST="$OUTPUT_HOST" \
    HOME_BOS_OUTPUT_BUCKET="$OUTPUT_BUCKET" \
    "$PYTHON_BIN" -m uvicorn services.home_service:app \
    --host "$SERVICE_HOST" --port "$HOME_SERVICE_PORT" \
    --log-config "$HOME_LOG_CONFIG" \
    >> "$HOME_LOG" 2>&1 < /dev/null &
HOME_PID=$!
echo "$HOME_PID" > "$HOME_PID_FILE"
echo "pid=$HOME_PID"
echo "pid_file=$HOME_PID_FILE"
echo "log=$HOME_LOG"
echo "health: curl -sS http://127.0.0.1:${HOME_SERVICE_PORT}/health"
