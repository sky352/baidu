#!/bin/bash
set -euo pipefail
umask 0002

DEPLOY_ROOT="${DEPLOY_ROOT:-/ssd3/qianxiyu/project/intent_task/deploy}"
SERVICE_HOST="${SERVICE_HOST:-0.0.0.0}"
HOME_GATEWAY_PORT="${HOME_GATEWAY_PORT:-8093}"
HOME_BACKENDS="${HOME_BACKENDS:-http://127.0.0.1:8094}"
PYTHON_BIN="${PYTHON_BIN:-/ssd3/qianxiyu/miniforge3/envs/vllm/bin/python}"
HOME_LOG_CONFIG="${HOME_LOG_CONFIG:-$DEPLOY_ROOT/services/home_uvicorn_log_config.json}"
LOG_DIR="$DEPLOY_ROOT/log"

mkdir -p "$LOG_DIR"
cd "$DEPLOY_ROOT"

HOME_GATEWAY_NAME="home-gateway"
HOME_LOG="$LOG_DIR/${HOME_GATEWAY_NAME}_port${HOME_GATEWAY_PORT}.log"
HOME_PID_FILE="$LOG_DIR/${HOME_GATEWAY_NAME}_port${HOME_GATEWAY_PORT}.pid"

{
    echo "$(date '+%Y-%m-%d %H:%M:%S') =========================================="
    echo "$(date '+%Y-%m-%d %H:%M:%S') Home gateway startup"
    echo "$(date '+%Y-%m-%d %H:%M:%S') =========================================="
    echo "$(date '+%Y-%m-%d %H:%M:%S') service=home-intent-gateway"
    echo "$(date '+%Y-%m-%d %H:%M:%S') DEPLOY_ROOT=$DEPLOY_ROOT"
    echo "$(date '+%Y-%m-%d %H:%M:%S') SERVICE_HOST=$SERVICE_HOST"
    echo "$(date '+%Y-%m-%d %H:%M:%S') HOME_GATEWAY_PORT=$HOME_GATEWAY_PORT"
    echo "$(date '+%Y-%m-%d %H:%M:%S') HOME_BACKENDS=$HOME_BACKENDS"
    echo "$(date '+%Y-%m-%d %H:%M:%S') HOME_LOG_CONFIG=$HOME_LOG_CONFIG"
    echo "$(date '+%Y-%m-%d %H:%M:%S') log=$HOME_LOG"
    echo "$(date '+%Y-%m-%d %H:%M:%S') =========================================="
} >> "$HOME_LOG" 2>&1

setsid nohup env \
    HOME_GATEWAY_PORT="$HOME_GATEWAY_PORT" \
    HOME_BACKENDS="$HOME_BACKENDS" \
    PATH="/ssd3/qianxiyu/miniforge3/envs/vllm/bin:$PATH" \
    "$PYTHON_BIN" -m uvicorn services.home_gateway:app --host "$SERVICE_HOST" --port "$HOME_GATEWAY_PORT" --log-config "$HOME_LOG_CONFIG" \
    >> "$HOME_LOG" 2>&1 < /dev/null &
HOME_PID=$!
echo "$HOME_PID" > "$HOME_PID_FILE"

chown qianxiyu:DOORGOD "$HOME_LOG" "$HOME_PID_FILE" 2>/dev/null || true
chmod ug+rw "$HOME_LOG" "$HOME_PID_FILE" 2>/dev/null || true

echo "pid=$HOME_PID"
echo "pid_file=$HOME_PID_FILE"
echo "log=$HOME_LOG"
echo "health: curl -sS http://127.0.0.1:${HOME_GATEWAY_PORT}/health"
echo "stop: kill $HOME_PID"
echo "=========================================="
