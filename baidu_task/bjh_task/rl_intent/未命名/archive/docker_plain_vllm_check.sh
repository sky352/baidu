#!/bin/bash
set -euo pipefail
export VLLM_HOST=127.0.0.1
export VLLM_PORT=8505
LOG_DIR="/workspace/rl_intent/docker_logs"
mkdir -p "$LOG_DIR"
CUDA_VISIBLE_DEVICES=0,1,2,3 vllm serve "$MODEL_DIR" \
  --tensor-parallel-size 4 \
  --gpu-memory-utilization 0.6 \
  --max-model-len 1024 \
  --enforce-eager \
  --trust-remote-code \
  --host "$VLLM_HOST" \
  --port "$VLLM_PORT" \
  > "$LOG_DIR/vllm_plain.log" 2>&1 &
VLLM_PID=$!
cleanup() { kill $VLLM_PID 2>/dev/null || true; }
trap cleanup EXIT
python3 - <<'PY'
import pathlib
import time
import urllib.request
url = "http://127.0.0.1:8505/health"
log = pathlib.Path('/workspace/rl_intent/docker_logs/vllm_plain.log')
for i in range(240):
    try:
        with urllib.request.urlopen(url, timeout=2) as r:
            print(r.status)
            raise SystemExit(0 if r.status == 200 else 1)
    except Exception:
        if i % 20 == 0 and log.exists():
            print('---tail---')
            print('\n'.join(log.read_text(errors='ignore').splitlines()[-30:]))
        time.sleep(2)
raise SystemExit(2)
PY
