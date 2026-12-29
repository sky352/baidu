#!/bin/bash
set -eu
export CAR_SERVICE_GPU_ID=0 CUDA_VISIBLE_DEVICES=0 CAR_SERVICE_NAME=car-resident-gpu0
export CAR_DEFAULT_MODEL_PATH=/models CAR_SERVICE_PORT=8090 GATEWAY_PORT_HINT=8091
export SHARED_DIR=/data/input LOCAL_OUTPUT_ROOT=/data/output CAR_INTENT_CACHE_PATH=/data/cache/query_cache.pkl
export CAR_BACKENDS=http://127.0.0.1:8090
mkdir -p /data/{logs,tmp,input,output,cache}
export DEPLOY_ENV_FILE=$(mktemp)
bash scripts/preflight.sh
python -m uvicorn app.services.car.resident_gpu:app --host 127.0.0.1 --port 8090 &
backend=$!
python -m uvicorn app.gateway.single_gpu:app --host 0.0.0.0 --port 8091 &
gateway=$!
stop() {
    kill -TERM "$gateway" "$backend" 2>/dev/null || true
    wait "$gateway" "$backend" 2>/dev/null || true
}
trap 'stop; exit 0' TERM INT
wait -n "$backend" "$gateway" || true
stop
exit 1
