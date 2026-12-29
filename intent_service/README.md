# 统一意图分析服务

统一承载汽车与家装意图分析。服务通过 Gateway 接收异步任务，读取 JSON/CSV/BOS 输入，调用单卡推理后返回结果文件地址。

## 使用前必读

- 新机器部署、运行环境打包、模型和 NVIDIA 驱动要求，请先阅读 [DEPLOYMENT.md](DEPLOYMENT.md)。
- Git 仓库中的源码不能直接复制到任意机器启动；完整运行还需要兼容的 Linux GPU 机器、Python/vLLM 运行环境、模型目录和 `deploy.env`。
- `deploy.env` 包含访问凭证，不得提交到 Git；模型权重和 NVIDIA 驱动也不包含在源码包中。

## 目录结构

```text
intent_service/
├── app/
│   ├── core/
│   │   ├── car/                           # 汽车推理核心与 CLI
│   │   └── home/                          # 家装/共享模型推理核心
│   ├── utils/                              # 路径、BOS、缓存公共工具
│   ├── pipelines/
│   │   └── home.py                        # 家装数据处理和发布流水线
│   ├── gateway/
│   │   ├── single_gpu.py                  # 汽车网关
│   │   └── shared.py                      # 汽车/家装共享网关
│   └── services/
│       ├── home/api.py                    # 家装异步任务 API
│       └── car/
│           ├── single_gpu.py              # 自动选 GPU 的后端服务
│           └── resident_gpu.py            # 固定 GPU、模型常驻的后端服务
├── scripts/
│   ├── start_car_single_gpu_free_ports.sh # 启动自动模式：后端 + Gateway
│   ├── start_car_resident_gpu_service.sh  # 启动常驻模式：后端 + Gateway
│   ├── start_home_service.sh              # 启动汽车/家装共享后端
│   ├── start_shared_gateway.sh            # 启动共享网关
│   ├── preflight.sh                       # 部署前环境检查
│   ├── smoke_test.sh                      # 健康检查与端到端冒烟测试
│   ├── init_deploy_env.sh                 # 从环境变量安全生成 deploy.env
│   ├── install_runtime_env.sh             # 创建并安装 Python 运行环境
│   ├── build_runtime_package.sh           # 生成包含 Python 环境的完整包
│   ├── select_free_port.py                # 为自动模式挑选后端端口
│   └── gpu_cleanup.py                     # 清理残留推理进程
├── tests/
│   └── test_stream_cleanup.py             # 流式任务清理测试
├── deploy/                                # systemd 服务模板
├── deploy.env.example                     # 非敏感部署配置模板
├── requirements.txt                       # 从零安装运行环境的依赖清单
├── car_intent_client.py                   # 异步提交、轮询任务的示例客户端
├── build.sh                               # 打包代码与 Python 运行环境
├── DEPLOYMENT.md                          # 新机器迁移部署与验收手册
├── README.md
└── runtime/                               # 运行时生成，不属于源码
    ├── logs/                              # Gateway 与后端日志
    ├── output/                            # 本地输出结果
    └── tmp/                               # 临时文件、GPU 租约等
```

关键调用关系：汽车网关将任务转发到 `services/car/single_gpu.py` 或 `services/car/resident_gpu.py`，两种后端分别调用 `core/car/cli.py` 和 `core/car/resident.py`。共享网关将汽车、家装任务转发到 `services/home/api.py`，再由 `pipelines/home.py` 和 `core/home/inference.py` 处理。家装使用说明见 [docs/HOME_SERVICE.md](docs/HOME_SERVICE.md)。

## 启动

先在服务根目录执行。默认使用部署包内的 `python_env/bin/python`；开发环境可用 `PYTHON_BIN` 指向已有解释器。启动脚本会自动读取服务根目录下的 `deploy.env`，也可用 `DEPLOY_ENV_FILE` 指向其他位置。

### 常驻单卡（推荐）

```bash
CAR_SERVICE_GPU_ID=4 \
CAR_SERVICE_PORT=8090 \
GATEWAY_PORT=8091 \
bash scripts/start_car_resident_gpu_service.sh
```

模型会在后端启动时加载完成。健康检查：

```bash
curl -fsS http://127.0.0.1:8091/health
curl -fsS http://127.0.0.1:8090/health
```

若只需后端，设置 `START_GATEWAY=0`。

### 自动选择单卡

```bash
GATEWAY_PORT=8003 bash scripts/start_car_single_gpu_free_ports.sh
```

脚本会从 `8000–8080` 中选择后端端口，并在 `runtime/logs/` 写入日志。

### 汽车/家装共享服务

```bash
bash scripts/start_home_service.sh 0 8000
bash scripts/start_shared_gateway.sh 8001 http://127.0.0.1:8000
```

共享服务默认复用 `deploy.env` 中的模型路径及输入、输出 BOS 配置，也可通过 `HOME_MODEL_PATH`、`HOME_BOS_INPUT_*`、`HOME_BOS_OUTPUT_*` 单独覆盖。完整示例见家装使用说明。

## 调用

推荐使用客户端脚本。`GATEWAY_URL` 必须指向已启动的 Gateway。

```bash
GATEWAY_URL=http://127.0.0.1:8091 \
python car_intent_client.py \
  --mode url \
  --input https://example.com/input.json
```

也可以直接调用异步接口：

```bash
curl -X POST http://127.0.0.1:8091/async_submit \
  -H 'Content-Type: application/json' \
  -d '{"industry":"car","input_url":"https://example.com/input.json"}'

curl http://127.0.0.1:8091/get/<task_id>
curl -N http://127.0.0.1:8091/stream/<task_id>
```

输入可以是 HTTP(S) URL、BOS 对象或服务机器可访问的本地文件路径；支持 `.json` 和 `.csv`。客户端脚本提供 URL 与 BOS 两种模式：

```bash
GATEWAY_URL=http://127.0.0.1:8091 \
python car_intent_client.py --mode bos \
  --input bos://<bucket>/<key> \
  --bucket <bucket> --key <key>
```

## 输入与输出

JSON 支持品牌分组和打平列表。每条数据至少应包含 `brand`、`query`、`day`；`mobile` 可选但建议提供。

```json
[
  {
    "mobile": "13800000000",
    "brand": "比亚迪",
    "query": "比亚迪汉多少钱",
    "day": 20260727
  }
]
```

输出会为每条 query 增加类似以下的结果：

```json
{"购买意向":"高购买意向","判断理由":"…"}
```

默认会上传结果和元数据到 BOS；任务完成后，`GET /get/<task_id>` 返回 `output_bos_urls` 与 `meta_bos_url`。本地运行文件位于 `runtime/output/`，日志位于 `runtime/logs/`。

## 常用配置

| 环境变量 | 说明 |
| --- | --- |
| `PYTHON_BIN` | 运行时 Python；默认 `python_env/bin/python` |
| `CAR_SERVICE_GPU_ID` | 自动模式为 `auto`；常驻模式必须指定单张 GPU |
| `CAR_DEFAULT_MODEL_PATH` | 本地模型目录 |
| `GATEWAY_PORT` / `CAR_SERVICE_PORT` | Gateway / 常驻后端端口 |
| `BOS_INPUT_AK` / `BOS_INPUT_SK` | 输入 BOS 专用访问凭证 |
| `BOS_OUTPUT_AK` / `BOS_OUTPUT_SK` | 输出 BOS 专用访问凭证；不会回退到输入凭证 |
| `BOS_INPUT_HOST` / `BOS_OUTPUT_HOST` | 输入、输出 BOS endpoint |
| `BOS_IN_BUCKETS` | 默认输入 bucket，多个以逗号分隔 |
| `BOS_OUT_BUCKET` / `BOS_OUT_PREFIX` | 默认输出位置 |
| `CAR_INTENT_CACHE_ENABLED` | 是否复用相同 query 的历史推理结果，默认启用 |
| `CAR_INTENT_CACHE_PATH` | 查询缓存文件路径 |

## 首次部署快速入口

以下流程只作为快速入口；机器要求、运行环境制作、模型传输、systemd 配置和故障处理以 [DEPLOYMENT.md](DEPLOYMENT.md) 为准。部署包不包含模型或凭证，目标机必须是兼容的 Linux/x86_64 NVIDIA GPU 机器。

```bash
# 在兼容的 Linux 构建机上制作完整运行包；构建环境需要 conda-pack。
PYTHON_ENV_SOURCE=/path/to/verified-vllm-env \
bash scripts/build_runtime_package.sh runtime

# 将 output/intent_service 和模型分别传到目标机，然后生成私密配置。
cd /opt/intent-service
export CAR_DEFAULT_MODEL_PATH=/data/models/your-model
export BOS_INPUT_AK=... BOS_INPUT_SK=... BOS_IN_BUCKETS=...
export BOS_OUTPUT_AK=... BOS_OUTPUT_SK=... BOS_OUT_BUCKET=...
bash scripts/init_deploy_env.sh

bash scripts/preflight.sh
bash scripts/start_car_resident_gpu_service.sh
bash scripts/smoke_test.sh                       # 仅 health
SMOKE_INPUT_URL=https://.../small-input.json bash scripts/smoke_test.sh
```

构建会在包内生成 `requirements.lock.txt`，记录来源 Python 环境的精确依赖版本，用于目标机排障和重建。不要手工编造与 CUDA 不匹配的 PyTorch/vLLM 版本，也不要将 macOS/Windows 环境直接复制到 Linux。

### CI 完整运行包

仓库根目录 `ci.yml` 保留默认的 `publish` 代码包，并增加了非默认的 `runtime` profile。运行 `runtime` 前，CI 必须通过挂载目录或内部制品下载提供以下二者之一：

```bash
# 已解压、验证过的 Linux vLLM 环境
PYTHON_ENV_SOURCE=/path/to/verified/python_env

# 或根目录包含 bin/python 的环境压缩包
RUNTIME_ENV_ARCHIVE=/path/to/verified/python_env.tar.gz
```

`runtime` profile 会校验环境可以导入 vLLM/PyTorch，再使用 `conda-pack` 生成包含 `python_env/` 与 `requirements.lock.txt` 的发布产物。该环境应来自与目标机兼容的 Linux/x86_64 系统；CI 构建环境还必须能执行 `conda-pack`。CI 普通节点不具备 GPU，因此模型加载和端到端冒烟测试仍应在 GPU 发布机上执行。

### 没有现成 Python 环境时

在目标 Linux GPU 机器上可创建本地运行环境。该机器需要已安装 NVIDIA 驱动、可访问 pip 软件源，并且 `nvidia-smi` 可正常运行：

```bash
cd /opt/intent-service
PYTHON_BOOTSTRAP=python3.10 bash scripts/install_runtime_env.sh
# 按上面的快速入口导出模型和 BOS 配置，然后生成 deploy.env。
bash scripts/init_deploy_env.sh
bash scripts/preflight.sh
```

该方式会根据 `requirements.txt` 安装当前可用依赖，并生成 `requirements.lock.txt`。第一次确认能加载模型、完成冒烟测试后，应保留该 lock 文件或使用 `python_env/` 整体打包，避免后续安装到不同版本的 vLLM/PyTorch。

### systemd（推荐生产环境）

将包放到 `/opt/intent-service`，创建运行用户 `car-intent`，并将填写好的配置放到 `/etc/intent-service/deploy.env`（由 `car-intent` 用户持有、权限 `600`）。复制 `deploy/` 中两个 service 文件到 `/etc/systemd/system/`，再执行：

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now car-intent-backend car-intent-gateway
curl -fsS http://127.0.0.1:8091/health
```

模板默认仅监听 `127.0.0.1`。如需远程访问，请通过带鉴权的反向代理暴露 Gateway，不要直接将服务端口暴露到公网。
