#!/bin/bash
# 汽车购买意向分析服务 - 启动脚本

# 配置
CONDA_ENV="vllm"
WORK_DIR="/home/qianxiyu/project/intent_task"

# 服务端口（8001-8800范围）
CAR_SERVICE_PORT=8012
GATEWAY_PORT=8002

echo "=========================================="
echo "汽车购买意向分析服务"
echo "=========================================="

cd $WORK_DIR

# 激活环境
source ~/miniforge3/bin/activate $CONDA_ENV

# 启动汽车推理服务 (后台)
echo "[1/2] 启动汽车推理服务 (端口: $CAR_SERVICE_PORT)"
nohup uvicorn intent_service:app --host 0.0.0.0 --port $CAR_SERVICE_PORT > logs/car_service.log 2>&1 &
CAR_PID=$!
echo "  PID: $CAR_PID"

sleep 2

# 启动网关服务 (后台)
echo "[2/2] 启动网关服务 (端口: $GATEWAY_PORT)"
nohup uvicorn bos_gateway:app --host 0.0.0.0 --port $GATEWAY_PORT > logs/gateway.log 2>&1 &
GATEWAY_PID=$!
echo "  PID: $GATEWAY_PID"

sleep 2

# 检查服务状态
echo ""
echo "=========================================="
echo "服务状态检查"
echo "=========================================="

# 检查汽车服务
if curl -s "http://127.0.0.1:$CAR_SERVICE_PORT/health" > /dev/null; then
    echo "✅ 汽车服务: http://127.0.0.1:$CAR_SERVICE_PORT"
else
    echo "❌ 汽车服务启动失败"
fi

# 检查网关
if curl -s "http://127.0.0.1:$GATEWAY_PORT/health" > /dev/null; then
    echo "✅ 网关服务: http://127.0.0.1:$GATEWAY_PORT"
else
    echo "❌ 网关服务启动失败"
fi

echo ""
echo "=========================================="
echo "使用方法"
echo "=========================================="
echo "客户端调用:"
echo "  python car_intent_client.py \\"
echo "    --input 'https://bj.bcebos.com/acg-algo/user/xxx/input.json' \\"
echo "    --user tangxin \\"
echo "    --project car \\"
echo "    --async"
echo ""
echo "查看日志:"
echo "  tail -f logs/car_service.log"
echo "  tail -f logs/gateway.log"
echo ""
echo "停止服务:"
echo "  kill $CAR_PID $GATEWAY_PID"
echo "=========================================="