#!/bin/bash
set -euo pipefail

GATEWAY_URL="${GATEWAY_URL:-http://127.0.0.1:8091}"
SMOKE_INPUT_URL="${SMOKE_INPUT_URL:-}"
SMOKE_TIMEOUT_SECONDS="${SMOKE_TIMEOUT_SECONDS:-1800}"

command -v curl >/dev/null 2>&1 || { echo "curl is required" >&2; exit 1; }
curl -fsS "$GATEWAY_URL/health" >/dev/null
echo "[ OK ] gateway healthy: $GATEWAY_URL"

if [ -z "$SMOKE_INPUT_URL" ]; then
    echo "Health-only smoke test passed. Set SMOKE_INPUT_URL to run one real inference."
    exit 0
fi

task_id="$(curl -fsS -X POST "$GATEWAY_URL/async_submit" -H 'Content-Type: application/json' \
    -d "{\"industry\":\"car\",\"input_url\":\"$SMOKE_INPUT_URL\"}" \
    | "${PYTHON_BIN:-python3}" -c 'import json,sys; print(json.load(sys.stdin)["task_id"])')"
echo "Submitted smoke task: $task_id"

deadline=$(( $(date +%s) + SMOKE_TIMEOUT_SECONDS ))
while [ "$(date +%s)" -lt "$deadline" ]; do
    response="$(curl -fsS "$GATEWAY_URL/get/$task_id")"
    status="$(printf '%s' "$response" | "${PYTHON_BIN:-python3}" -c 'import json,sys; print(json.load(sys.stdin)["status"])')"
    case "$status" in
        done) echo "[ OK ] inference smoke test passed"; exit 0 ;;
        failed|canceled) echo "$response" >&2; exit 1 ;;
    esac
    sleep 5
done

echo "Smoke task timed out after ${SMOKE_TIMEOUT_SECONDS}s: $task_id" >&2
exit 1
