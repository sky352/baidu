#!/bin/bash
set -euo pipefail
LOG_DIR="/workspace/rl_intent/docker_logs"
mkdir -p "$LOG_DIR"
python3 -m pip install --no-cache-dir -i https://pypi.org/simple "vllm==0.10.2" "trl==0.24.0" >"$LOG_DIR/pip_trl_vllm_v0.log" 2>&1
python3 - <<'PY'
import trl, vllm
print('trl', trl.__version__)
print('vllm', vllm.__version__)
PY
export VLLM_HOST=127.0.0.1
export VLLM_PORT=8504
export VLLM_USE_V1=0
CUDA_VISIBLE_DEVICES=1,2,3,4 trl vllm-serve --model "$MODEL_DIR" \
  --tensor-parallel-size 4 \
  --gpu-memory-utilization 0.6 \
  --max-model-len 1024 \
  --enforce-eager True \
  --trust-remote-code True \
  --host "$VLLM_HOST" \
  --port "$VLLM_PORT" \
  > "$LOG_DIR/vllm_trl_v0_compat.log" 2>&1 &
VLLM_PID=$!
cleanup() { kill $VLLM_PID 2>/dev/null || true; }
trap cleanup EXIT
python3 - <<'PY'
import pathlib
import time
import urllib.request
url = "http://127.0.0.1:8504/health"
log = pathlib.Path('/workspace/rl_intent/docker_logs/vllm_trl_v0_compat.log')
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
