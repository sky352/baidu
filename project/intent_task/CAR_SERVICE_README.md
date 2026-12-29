# 汽车购买意向分析服务

基于大语言模型的用户购买意向分析服务，支持 BOS 输入输出。

## 架构

```
[客户端] --BOS链接--> [Gateway:7001] --本地路径--> [Car Service:6886] --> 推理 --> 结果上传BOS
```

## 服务启动

### 1. 启动所有服务

```bash
cd /home/qianxiyu/project/intent_task
bash start_car_service.sh
```

### 2. 手动启动（调试用）

```bash
# 激活环境
source ~/miniforge3/bin/activate vllm
cd /home/qianxiyu/project/intent_task

# 终端1: 启动汽车推理服务
uvicorn intent_service:app --host 0.0.0.0 --port 6886

# 终端2: 启动网关服务
uvicorn bos_gateway:app --host 0.0.0.0 --port 7001
```

### 3. 检查服务状态

```bash
curl http://127.0.0.1:6886/health
curl http://127.0.0.1:7001/health
```

## 客户端使用

### 基本用法

```bash
python car_intent_client.py \
    --input "https://bj.bcebos.com/acg-algo/user/xxx/input.json" \
    --user tangxin \
    --project car \
    --async
```

### 多文件处理

```bash
python car_intent_client.py \
    --input "https://bj.bcebos.com/acg-algo/file1.json" \
           "https://bj.bcebos.com/acg-algo/file2.json" \
    --user tangxin \
    --project car \
    --async
```

### 参数说明

| 参数 | 必填 | 默认值 | 说明 |
|------|------|--------|------|
| `--input` | ✅ | - | 输入 BOS 链接（支持多个） |
| `--user` | ❌ | tangxin | 用户名（用于输出路径） |
| `--project` | ❌ | car | 项目名（用于输出路径） |
| `--model` | ❌ | Qwen3-30B | 模型路径 |
| `--batch-size` | ❌ | 512 | 批处理大小 |
| `--tp-size` | ❌ | 2 | GPU 并行数 |
| `--async` | ❌ | False | 异步模式（推荐） |
| `--gateway` | ❌ | http://127.0.0.1:7001 | Gateway 服务地址 |

## 输入输出格式

### 输入格式（支持两种）

**格式1: 品牌分组**
```json
{
  "比亚迪": [
    {"mobile": 13428404140, "query": "比亚迪电池寿命多长", "day": 1},
    {"mobile": 18259855920, "query": "新能源汽车比亚迪", "day": 1}
  ],
  "蔚来": [
    {"mobile": 12345678901, "query": "蔚来ES6价格", "day": 1}
  ]
}
```

**格式2: 打平列表**
```json
[
  {"mobile": 13428404140, "query": "比亚迪电池寿命多长", "brand": "比亚迪", "day": 1},
  {"mobile": 18259855920, "query": "新能源汽车比亚迪", "brand": "比亚迪", "day": 1}
]
```

### 输出格式

```json
[
  {
    "mobile": 13428404140,
    "query": "比亚迪电池寿命多长",
    "brand": "比亚迪",
    "day": 1,
    "result": {
      "购买意向": "高购买意向",
      "判断理由": "关注电池寿命参数"
    }
  }
]
```

## 购买意向分类

| 分类 | 说明 |
|------|------|
| 已购车 | 明确体现车辆已在使用中 |
| 高购买意向 | 关注价格、对比、参数配置等 |
| 低购买意向 | 泛品牌认知，无购车信号 |

## API 接口

### Gateway 接口

| 接口 | 方法 | 说明 |
|------|------|------|
| `/health` | GET | 健康检查 |
| `/async_submit` | POST | 异步提交任务 |
| `/get/{task_id}` | GET | 查询任务状态 |
| `/stream/{task_id}` | GET | 订阅任务进度（SSE） |
| `/proxy` | POST | 同步请求 |
| `/proxy_stream` | POST | 流式请求 |

### 汽车服务接口

| 接口 | 方法 | 说明 |
|------|------|------|
| `/health` | GET | 健康检查 |
| `/car/infer_file` | POST | 文件推理（同步） |
| `/car/infer_file_stream` | POST | 文件推理（流式） |

## 示例

### 使用 curl 直接调用

```bash
# 异步提交
curl -X POST http://127.0.0.1:7001/async_submit \
  -H "Content-Type: application/json" \
  -d '{
    "industry": "car",
    "endpoint": "/car/infer_file_stream",
    "input_bos_keys": ["user/xxx/input.json"],
    "model_params": {
      "model": "/ssd3/qianxiyu/Qwen3-30B-A3B-Instruct-2507",
      "batch_size": 512,
      "tp_size": 2
    },
    "output_config": {
      "user": "tangxin",
      "project": "car"
    }
  }'

# 查询状态
curl http://127.0.0.1:7001/get/{task_id}
```

## 日志

```bash
# 汽车服务日志
tail -f logs/car_service.log

# 网关日志
tail -f logs/gateway.log
```

## 故障排查

### 1. 服务无响应
```bash
# 检查进程
ps aux | grep uvicorn

# 重启服务
pkill -f "uvicorn.*intent_service"
pkill -f "uvicorn.*bos_gateway"
bash start_car_service.sh
```

### 2. GPU 占用
```bash
# 查看 GPU 状态
nvidia-smi

# 清理 GPU 进程
python gpu_cleanup.py
```

### 3. BOS 下载失败
- 检查 BOS_AK/BOS_SK 是否正确
- 检查 bucket 权限
- 检查文件路径是否存在