#!/bin/bash
set -euo pipefail
export VLLM_HOST=127.0.0.1
export VLLM_PORT=18001
export VLLM_USE_V1=0
CUDA_VISIBLE_DEVICES=1,2,3,4 trl vllm-serve --model "$MODEL_DIR" \
  --tensor-parallel-size 4 \
  --gpu-memory-utilization 0.6 \
  --max-model-len 1024 \
  --enforce-eager True \
  --trust-remote-code True \
  --host "$VLLM_HOST" \
  --port "$VLLM_PORT" \
  > /workspace/rl_intent/docker_logs/vllm_v0.log 2>&1 &
VLLM_PID=$!
cleanup() { kill $VLLM_PID 2>/dev/null || true; }
trap cleanup EXIT
python - <<'PY'
import pathlib
import time
import urllib.request
url = "http://127.0.0.1:18001/health"
log = pathlib.Path('/workspace/rl_intent/docker_logs/vllm_v0.log')
for i in range(900):
    try:
        with urllib.request.urlopen(url, timeout=2) as r:
            print(r.status)
            raise SystemExit(0 if r.status == 200 else 1)
    except Exception:
        if i % 120 == 0 and log.exists():
            print('---tail---')
            print('\n'.join(log.read_text(errors='ignore').splitlines()[-30:]))
        time.sleep(2)
raise SystemExit(2)
PY
