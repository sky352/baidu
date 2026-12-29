curl -sS http://127.0.0.1:8090/health


cd /ssd3/qianxiyu/project/intent_task

# 0. 确认汽车后端 18191 存活（不存活就先起后端，不要只重启网关）
curl -sS http://127.0.0.1:18191/health

# 1. 停掉旧的 8090 网关（按端口精确匹配，避免误杀 18191 后端和 8091 网关）
pkill -f "bos_gateway_single_gpu:app.*--port 8091"

# 2. 按最新日志的实际配置重启 8090 共享网关，汽车后端指向 18191
setsid nohup env \
  CAR_BACKENDS="http://127.0.0.1:18191" \
  SHARED_INTENT_BACKEND_ENABLED=1 \
  SHARED_INTENT_BACKEND="http://127.0.0.1:8096" \
  GATEWAY_SERVICE_NAME="gateway-shared-gpu5" \
  GATEWAY_PORT_HINT="8091" \
  /ssd3/qianxiyu/miniforge3/envs/vllm/bin/python -m uvicorn bos_gateway_single_gpu:app \
  --host 0.0.0.0 --port 8091 \
  >> logs/gateway_shared_gpu5_port8091.log 2>&1 < /dev/null &

# 3. 健康检查，确认 car 后端是 18191
curl -sS http://127.0.0.1:8091/health


exit




cd /home/qianxiyu/project/intent_task

# 1. 分别停掉两个网关（按端口精确匹配，避免误杀 8096 后端）
pkill -f "bos_gateway_single_gpu:app.*--port 8090"
pkill -f "bos_gateway_single_gpu:app.*--port 8091"

# 2. 重新拉起 8090 共享网关（已有脚本）
nohup bash start_gateway_8090_shared_intent.sh \
  > logs/gateway_shared_port8090.log 2>&1 &

# 3. 重新拉起 8091 共享网关（镜像 8090 脚本，仅改端口与服务名）
WORK_DIR=/ssd3/qianxiyu/project/intent_task
setsid nohup env \
  CAR_BACKENDS="http://127.0.0.1:18191" \
  SHARED_INTENT_BACKEND_ENABLED=1 \
  SHARED_INTENT_BACKEND="http://127.0.0.1:8096" \
  GATEWAY_SERVICE_NAME="gateway-shared-gpu4" \
  GATEWAY_PORT_HINT="8091" \
  /home/qianxiyu/miniforge3/envs/vllm/bin/python3 -m uvicorn bos_gateway_single_gpu:app \
  --host 0.0.0.0 --port 8091 \
  >> logs/gateway_shared_gpu4_port8091.log 2>&1 < /dev/null &

# 4. 健康检查
curl -sS http://127.0.0.1:8090/health
curl -sS http://127.0.0.1:8091/health
