# 汽车购买意向分析服务

基于大模型的汽车购买意向分析服务，支持从本地文件、HTTP URL 或 BOS 读取汽车 query 数据，完成购买意向识别，并将结果写入本地或上传到 BOS。

## 目录结构

```text
├── app/
│   ├── common/                       # 公共路径和 BOS 工具
│   ├── gateway/single_gpu.py         # Gateway 入口
│   └── services/car/
│       ├── single_gpu.py             # 单卡自动选择后端
│       ├── resident_gpu.py           # 单卡常驻后端
│       ├── core.py                   # 单卡自动选择模式推理核心
│       └── car_intent_core.py        # 单卡常驻模式推理核心
├── scripts/
│   ├── start_car_single_gpu_free_ports.sh      # 启动单卡自动选择gpu服务
│   ├── start_car_resident_gpu_service.sh       # 启动单卡常驻服务
│   ├── select_free_port.py                     # 为自动选择模式挑选空闲端口
│   ├── gpu_cleanup.py                          # 清理 GPU/残留进程
│   └── test_stream_cleanup.py                  # 流式接口清理测试脚本
├── car_intent_client.py              # 客户端调用脚本
├── build.sh                          # 打包脚本
└── ci.yml                            # CI 构建配置
```

## 服务链路

```text
客户端 / 调度系统 / curl
        |
        v
app/gateway/single_gpu.py
        |
        +--> app/services/car/single_gpu.py:<auto port>
        |        |
        |        +--> app/services/car/core.py 子进程推理
        |
        +--> app/services/car/resident_gpu.py:8090
                 |
                 +--> 启动时加载模型并常驻 GPU
```

当前保留两种启动方式：
- 单卡自动选择：适合临时启动，自动选择空闲后端端口。
- 单卡常驻：适合固定 GPU、固定端口的长期服务。

## 打包部署

部署包会包含代码和服务运行所需的 Python 环境，部署机器不需要提前准备 Python/conda 环境。构建时指定当前可用的服务环境路径：

```bash
PYTHON_ENV_SOURCE=/path/to/python/env sh build.sh
```

打包产物位于：

```text
output/car_intent_service/
```

部署时将整个目录发布到目标机器。两个启动脚本默认使用包内解释器：

```text
python_env/bin/python
```

如需使用机器上的其他解释器，可通过 `PYTHON_BIN` 覆盖。

## 启动服务

单卡自动选择模式：

```bash
GATEWAY_PORT=8079 bash scripts/start_car_single_gpu_free_ports.sh
```

单卡常驻模式：

```bash
CAR_SERVICE_GPU_ID=4 \
CAR_SERVICE_PORT=8090 \
GATEWAY_PORT=8091 \
bash scripts/start_car_resident_gpu_service.sh
```

只启动常驻后端、不启动 Gateway：

```bash
START_GATEWAY=0 CAR_SERVICE_GPU_ID=4 bash scripts/start_car_resident_gpu_service.sh
```

## 调用方式

健康检查：

```bash
curl -fsS http://127.0.0.1:<gateway_port>/health
curl -fsS http://127.0.0.1:<car_backend_port>/health
```

提交任务：

```bash
GATEWAY_URL=http://<gateway-host>:<gateway-port> \
python car_intent_client.py \
  --mode url \
  --input https://example.com/path/to/input.json
```

查询任务：

```bash
curl http://<gateway-host>:<gateway-port>/get/{task_id}
curl -N http://<gateway-host>:<gateway-port>/stream/{task_id}
```

## 输入输出

支持 `.json` 和 `.csv` 输入。JSON 支持品牌分组或打平列表两种格式：

```json
{
  "比亚迪": [
    {"mobile": "13800000000", "query": "比亚迪汉多少钱", "day": 1}
  ]
}
```

```json
[
  {"mobile": "13800000000", "query": "比亚迪汉多少钱", "brand": "比亚迪", "day": 1}
]
```

输出文件写入：

```text
runtime/output/{user}/{project}/result/
```

BOS 默认输出路径：

```text
https://bj.bcebos.com/acg-algo-public/intent_dataset/{task_id}/result.json
https://bj.bcebos.com/acg-algo-public/intent_dataset/{task_id}/output_1.json
https://bj.bcebos.com/acg-algo-public/intent_dataset/{task_id}/meta.json
```

## 常用配置

| 环境变量 | 说明 |
|---|---|
| `PYTHON_ENV_SOURCE` | 构建时使用的 Python 环境目录 |
| `PYTHON_BIN` | 运行时指定 Python 解释器，默认 `python_env/bin/python` |
| `GATEWAY_PORT` | Gateway 端口，自动选择模式默认 `8003`，常驻模式默认 `8091` |
| `CAR_SERVICE_PORT` | Car 后端端口，常驻模式默认 `8090` |
| `CAR_SERVICE_GPU_ID` | GPU 选择方式，自动选择模式默认 `auto`，常驻模式建议指定固定 GPU |
| `CAR_DEFAULT_MODEL_PATH` | 本地模型目录 |
| `BOS_AK` / `BOS_SK` | BOS 访问密钥 |
| `BOS_HOST` | BOS endpoint，默认 `bj.bcebos.com` |
| `BOS_IN_BUCKETS` | 输入 BOS bucket，多个用逗号分隔 |
| `BOS_OUT_BUCKET` | 输出 BOS bucket |
| `BOS_OUT_PREFIX` | 输出 BOS 前缀 |

## 日志

日志写入 `runtime/logs/`。输出结果写入 `runtime/output/`。
