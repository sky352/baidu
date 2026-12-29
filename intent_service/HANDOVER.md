# intent_service 交接文档

> 更新时间：2026-12-30
> 源码路径：`/home/qianxiyu/intent_service`（`/home/qianxiyu` 是 `/ssd3/qianxiyu` 的软链，两者是同一份目录）

## 1. 项目概览

统一意图分析服务（原「汽车意图分析」与「家装意图分析」合并），对外提供**异步任务**能力：提交任务 → 轮询结果 → 从 BOS 取结果文件。

- 技术栈：FastAPI + Uvicorn + vLLM（单卡推理）+ baidubce BOS SDK
- 模型：`Qwen3-30B-A3B-Instruct-2507`（单卡 80GB，默认 `bfloat16`）
- 两种部署形态：**常驻单卡**（推荐，模型常驻后端）和 **自动选卡**（按显存挑空闲 GPU）
- 支持两个业务场景：`car`（汽车，`prompt_id=car_v1`）和 `jiazhuang`（家装，`prompt_id=jiazhuang_v1`），家装与汽车共用同一套服务，通过共享网关按 `prompt_id` 路由

**当前状态一句话**：源码完整（`app/` + 脚本 + 文档 + 测试齐全），单测 28 项全部通过；但源码目录**不含** `deploy.env`、模型权重、`python_env/`，且 `dist/` 下的两个发布包早于当前源码，交付前需按第 6 节重新打包。

## 2. 交接物清单

| 路径 | 说明 | 状态 |
| --- | --- | --- |
| `/home/qianxiyu/intent_service/` | **当前最新源码**（最后修改 2026-12-17 15:38） | 使用这一份 |
| `/home/qianxiyu/intent_service_backup_20261217/` | 12-16 20:58 的旧备份 | 历史备份，可归档 |
| `/home/qianxiyu/intent_service_release/intent_service/` | 11-26 的旧发布目录，内含可用的 `python_env/`（见第 8 节版本） | 可作为依赖环境复用 |
| `/home/qianxiyu/intent_service_release/intent_service_runtime.tar.gz` | 11-26 的旧运行包（5.7GB） | 旧版本，仅供参考 |
| `/home/qianxiyu/intent_service/dist/intent-service-offline.tar` | **离线全量包**（67GB）：docker 镜像 + `Qwen3-30B-A3B-Instruct-2507` 模型 | 2026-12-16 21:02 构建，sha256 校验通过 |
| `/home/qianxiyu/intent_service/dist/intent-service-external-model.tar` | **不含模型的部署包**（6.3GB）：docker 镜像 + 启动脚本 | 2026-12-16 21:10 构建，sha256 校验通过 |
| `/home/qianxiyu/intent_service/dist/intent-docker/` | external-model 包的解包目录（`deploy.env.example`） | 构建中间产物 |

> 注意：`dist/` 两个 tar 的构建时间是 12-16 21:00~21:10，而源码在 12-17 15:28~15:38 又修改过（见第 9 节），**包内代码比当前源码旧**。

## 3. 系统架构

### 3.1 组件与调用关系

```text
客户端 / car_intent_client.py
        │  HTTP（/async_submit → /get/{task_id}）
        ▼
Gateway（app/gateway/single_gpu.py，共享网关 app/gateway/shared.py 复用同一套路由）
        │  /car/infer_file 或 /car/infer_file_stream
        ▼
汽车后端（二选一）
  ├─ app/services/car/resident_gpu.py   固定 GPU，模型常驻（推荐）
  └─ app/services/car/single_gpu.py     自动选空闲 GPU
        │
        ▼
推理核心：app/core/car/resident.py / app/core/car/cli.py
        │
        ▼
BOS 输入下载 → 推理 → 结果写 BOS / 本地输出目录
```

家装链路：

```text
共享网关（app/gateway/shared.py，启动脚本 scripts/start_shared_gateway.sh）
        │  按 industry / prompt_id 路由
        ▼
app/services/home/api.py（/async_submit、/get/{task_id}、/cancel/{task_id}、/health）
        │
        ▼
app/pipelines/home.py → app/core/home/inference.py → app/utils/home_bos.py
```

### 3.2 端口

| 模式 | 后端端口 | Gateway 端口 | 启动脚本 |
| --- | --- | --- | --- |
| 常驻单卡（推荐） | `CAR_SERVICE_PORT`，默认 8090 | `GATEWAY_PORT`，默认 8091 | `scripts/start_car_resident_gpu_service.sh` |
| 自动选卡 | 8000~8080 内自动挑空闲端口 | 默认 8003 | `scripts/start_car_single_gpu_free_ports.sh` |
| 家装/共享后端 | 启动参数指定（示例 8000） | — | `scripts/start_home_service.sh <GPU> <PORT>` |
| 共享网关 | — | 启动参数指定（示例 8001） | `scripts/start_shared_gateway.sh <PORT> <BACKEND_URL>` |

默认只监听 `127.0.0.1`，远程访问需在前面加带鉴权的反向代理（nginx 等）。

### 3.3 API 端点

Gateway（`app/gateway/single_gpu.py`，端口 8091）：

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/health` | 健康检查 |
| POST | `/async_submit` | 异步提交任务，立即返回 `task_id` |
| GET | `/get/{task_id}` | 查询任务状态/结果 |
| POST | `/cancel/{task_id}` | 取消任务 |
| GET | `/tasks` | 列出任务 |
| GET | `/stream/{task_id}` | 流式读取结果 |
| POST | `/proxy`、`/proxy_stream` | 代理转发 |

汽车后端（`app/services/car/*.py`）：`/health`、`/car/infer_file`、`/car/infer_file_stream`，自动模式另有 `/monitor/processes`、`/monitor/cleanup`。

家装后端（`app/services/home/api.py`）：`/health`、`/async_submit`、`/get/{task_id}`、`/cancel/{task_id}`。

### 3.4 请求格式

`GatewayReq` 主要字段：

- 路由：`industry`（`car` / `jiazhuang`）、`prompt_id`（或 `promptID` / `scene`）
- 输入（四选一）：`input_bos_target`（单个或逗号分隔多个 BOS key）、`input_bos_key` / `input_bos_keys`、`input_url`、`input_local_path`
- 输入 BOS 配置（可选）：`input_bos_config`
- 模型参数（可选）：`model_params`
- 输出配置（可选）：`output_config`
- 其他：`endpoint`、`body`、`x_api_key`

示例（家装，经共享网关 8001）：

```bash
curl -fsS -X POST http://127.0.0.1:8001/async_submit \
  -H 'Content-Type: application/json' \
  -d '{
    "industry": "jiazhuang",
    "prompt_id": "jiazhuang_v1",
    "body": {"taskType": "se", "inputObjectKey": "path/to/input"}
  }'
curl -fsS http://127.0.0.1:8001/get/<task_id>
```

汽车任务把 `industry` 换成 `car`、`prompt_id` 换成 `car_v1` 即可。批量/示例客户端见根目录 `car_intent_client.py`。

## 4. 目录结构

```text
intent_service/
├── app/
│   ├── core/car/{cli.py, resident.py}      # 汽车推理核心与 CLI
│   ├── core/home/inference.py              # 家装/共享模型推理核心
│   ├── gateway/{single_gpu.py, shared.py}  # 汽车网关 / 共享网关入口
│   ├── pipelines/home.py                   # 家装数据处理与发布流水线
│   ├── services/car/{single_gpu.py, resident_gpu.py, common.py}
│   ├── services/home/api.py                # 家装异步任务 API
│   └── utils/{paths.py, bos_manager.py, home_bos.py}
├── scripts/                                # 启动、预检、冒烟、打包、环境安装脚本（11 个）
├── deploy/                                 # systemd 服务模板 + home uvicorn 日志配置
├── docker/                                 # Dockerfile 相关：package.sh / bundle.sh / entrypoint.sh / start.sh / README.md
├── docs/HOME_SERVICE.md                    # 家装与共享服务说明
├── tests/                                  # pytest 测试（core / gateway / resident_stream / stream_cleanup）
├── runtime/                                # 运行时生成：logs/ output/ tmp/（已 gitignore，当前为空）
├── dist/                                   # 构建产物（已 gitignore，约 75GB）
├── deploy.env.example                      # 部署配置模板（不含真实凭证）
├── Dockerfile / .dockerignore
├── build.sh                                # CI 构建脚本
├── car_intent_client.py                    # 异步提交/轮询示例客户端
├── README.md / DEPLOYMENT.md               # 使用说明 / 迁移部署手册
├── requirements.txt / requirements.lock.txt
└── .gitignore
```

## 5. 配置说明（deploy.env）

复制 `deploy.env.example` 为 `deploy.env`（`chmod 600`），或执行 `scripts/init_deploy_env.sh` 由当前 shell 环境变量生成（已存在时不覆盖，需覆盖设 `FORCE=1`）。

| 分组 | 变量 | 默认值 / 说明 |
| --- | --- | --- |
| 运行环境 | `PYTHON_ENV_DIR` | `/opt/intent-service/python_env`；也可用 `PYTHON_BIN` 指定解释器 |
| 服务 | `SERVICE_HOST` | `127.0.0.1` |
| 服务 | `CAR_SERVICE_GPU_ID` | `0` |
| 服务 | `CAR_SERVICE_PORT` / `GATEWAY_PORT` | `8090` / `8091` |
| 模型 | `CAR_DEFAULT_MODEL_PATH` | 模型目录绝对路径，需含 `config.json` 和完整权重 |
| 模型 | `CAR_RESIDENT_MAX_MODEL_LEN` | `8192` |
| 模型 | `CAR_RESIDENT_GPU_MEMORY_UTILIZATION` | `0.85` |
| 模型 | `CAR_RESIDENT_DTYPE` | `bfloat16` |
| 目录 | `SHARED_DIR` / `LOCAL_OUTPUT_ROOT` / `CAR_INTENT_CACHE_PATH` | 持久化数据目录，需提前创建 |
| BOS 输入 | `BOS_INPUT_AK` / `BOS_INPUT_SK` / `BOS_INPUT_HOST` / `BOS_IN_BUCKETS` / `BOS_IN_PREFIX` | 必填，凭证走安全渠道 |
| BOS 输出 | `BOS_OUTPUT_AK` / `BOS_OUTPUT_SK` / `BOS_OUTPUT_HOST` / `BOS_OUT_BUCKET` / `BOS_OUT_PREFIX` | 必填；输出配置不会回退到输入凭证 |
| 自动选卡 | `CAR_GPU_MEM_FREE_MB` / `CAR_GPU_UTIL_MAX` | `60000` / `20`（默认要求 60GB 空闲显存） |
| 日志 | `CAR_SERVICE_LOG_LEVEL` / `GATEWAY_LOG_LEVEL` | `INFO` / `INFO` |

家装/共享模式额外使用 `HOME_MODEL_PATH`、`HOME_BOS_INPUT_*`、`HOME_BOS_OUTPUT_*`、`HOME_LLM_*`、`HOME_RUNTIME_ROOT` 等，详见 `docs/HOME_SERVICE.md` 和 `scripts/start_home_service.sh`。

> `deploy.env` 含真实凭证，**禁止提交到 git 或打进交付包**。

## 6. 部署与启动

### 方式 A：Docker 包部署（推荐给新机器）

**含模型离线包**（目标机无外网、模型也要带过去时用 `intent-service-offline.tar`，67GB）：

```bash
sha256sum -c intent-service-offline.tar.sha256
tar -xf intent-service-offline.tar
# 包内已含 intent-docker/ 与 Qwen3-30B-A3B-Instruct-2507/
```

**不含模型包**（模型已在目标机）：

```bash
sha256sum -c intent-service-external-model.tar.sha256
tar -xf intent-service-external-model.tar
cd intent-docker
install -m 600 deploy.env.example deploy.env
vi deploy.env          # 填 6 个 BOS 配置 + 模型路径
bash start.sh
```

默认挂载宿主机 `/data/models/Qwen3-30B-A3B-Instruct-2507` 到容器 `/models`，使用 GPU 0、端口 8091。自定义：`MODEL_DIR=/mnt/models/qwen GPU_ID=2 PORT=18091 bash start.sh`。
验证：`curl -fsS http://127.0.0.1:8091/health`、`docker logs -f intent-service`。

### 方式 B：源码 + 运行环境部署

1. 准备完整运行包（含 `python_env/`），或按 `DEPLOYMENT.md` 第 3 节构建；没有现成环境时可在目标机执行 `PYTHON_BOOTSTRAP=python3.10 bash scripts/install_runtime_env.sh`（需联网，版本不保证与线上一致）。
2. 创建 `deploy.env`（见第 5 节）。
3. 预检：`bash scripts/preflight.sh`（检查 `conda-unpack`、Python 依赖、NVIDIA 驱动、PyTorch CUDA、GPU 编号、模型目录、写权限、BOS 配置），所有 `[FAIL]` 必须处理。
4. 启动常驻单卡后端 + Gateway：

```bash
CAR_SERVICE_GPU_ID=4 CAR_SERVICE_PORT=8090 GATEWAY_PORT=8091 \
bash scripts/start_car_resident_gpu_service.sh
```

（只需后端时设 `START_GATEWAY=0`）

5. 验证：

```bash
curl -fsS http://127.0.0.1:8090/health
curl -fsS http://127.0.0.1:8091/health
bash scripts/smoke_test.sh
# 正式交付前还要用真实小输入做端到端推理并确认上传 BOS 成功：
SMOKE_INPUT_URL=https://.../small-input.json bash scripts/smoke_test.sh
```

日志：`runtime/logs/car-resident-gpu0_port8090.log`、`runtime/logs/gateway_resident_gpu0_port8091.log`。

### 交付验收清单（摘自 DEPLOYMENT.md 第 10 节）

- [ ] 运行包包含 `python_env/bin/python`
- [ ] 运行包包含 `requirements.lock.txt`
- [ ] 目标机 `nvidia-smi` 正常
- [ ] 模型目录完整，路径已写入 `deploy.env`
- [ ] BOS 配置通过安全渠道写入 `deploy.env`
- [ ] `scripts/preflight.sh` 全部通过
- [ ] 后端和 Gateway 健康检查通过
- [ ] 小型真实数据推理成功
- [ ] 结果成功上传至 BOS
- [ ] 已记录 GPU 型号、驱动版本、PyTorch、CUDA、vLLM 版本

## 7. 测试与验证（本机已做）

```bash
# 当前 miniforge python 缺 fastapi/uvicorn，借用 release 的 python_env 依赖：
SP=/home/qianxiyu/intent_service_release/intent_service/python_env/lib/python3.12/site-packages
cd /home/qianxiyu/intent_service && PYTHONPATH=$SP python3 -m pytest tests -q
```

结果：**28 passed**（`test_core.py`、`test_gateway.py`、`test_resident_stream.py`、`test_stream_cleanup.py`）。
测试使用 `tests/_env.py` 注入假模型（stub `vllm.SamplingParams`）和临时目录，不需要真实 GPU/模型。

其他已验证项：
- `python3 -m compileall app scripts tests car_intent_client.py` 通过
- README/DEPLOYMENT 中引用的所有文件均存在
- 两个 dist tar 的 sha256 校验均 OK

## 8. 已验证运行环境信息

| 项目 | 版本 / 型号 |
| --- | --- |
| GPU | 8 × NVIDIA A800-SXM4-80GB |
| 驱动 | 535.129.03 |
| Python | 3.12.12（`intent_service_release/intent_service/python_env`） |
| torch | 2.6.0 |
| vLLM | 0.8.5.post1 |
| transformers | 4.56.2 |
| fastapi / uvicorn | 0.123.5 / 0.38.0 |
| pydantic / numpy | 2.12.5 / 2.2.0 |
| 模型 | Qwen3-30B-A3B-Instruct-2507 |

> `python_env` 在 11-26 的 `intent_service_release` 里；当前源码目录下没有 `python_env/`。

## 9. 当前已知问题 / 待办

1. **缺 `deploy.env`**：需要按第 5 节在目标机生成（BOS AK/SK、模型路径等）。
2. **缺模型权重**：源码目录不含 `Qwen3-30B-A3B-Instruct-2507`，需要单独传输/挂载，或使用 `intent-service-offline.tar`。
3. **当前目录没有 `python_env/`**：按 `DEPLOYMENT.md` 设计不入源码；可直接复用 `intent_service_release/intent_service/python_env`，或重打运行包。
4. **dist 包旧于源码**：两个 tar 构建于 12-16 21:00~21:10，源码在 12-17 15:28~15:38 又改过（`app/core/car/cli.py`、`resident.py`、`gateway/shared.py`、`gateway/single_gpu.py`、`services/car/resident_gpu.py`、`single_gpu.py`、`utils/bos_manager.py`、`paths.py`、`docker/package.sh`、`docker/deploy.env.example`，新增 `app/services/car/common.py` 和 4 个测试文件）。交付前需执行 `bash docker/package.sh` 重新打包。
5. **未初始化 git**：项目目录只有 `.gitignore`，没有 `.git`，没有提交历史（README 里写的“Git 仓库中的源码”目前不成立）。
6. **测试依赖**：当前 miniforge 的 python 没装 `fastapi`/`uvicorn`，直接跑 pytest 会 collection 失败，需按第 7 节加 `PYTHONPATH` 或安装 `requirements.txt`。
7. **文档小笔误**：`DEPLOYMENT.md` 第 3 节示例仍写 `cd /path/to/keyue-data-engine`（旧项目名），按需改为 `intent_service` 目录。
8. **可清理项**：`app/`、`tests/`、`scripts/` 下的 `__pycache__`，根目录 `.DS_Store`，`runtime/` 下空目录（运行时自动生成）。
9. **历史变更**：当前版本相对 `intent_service_backup_20261217` 的改动集中在上述 9 个文件 + 新增 `common.py` 与测试；备份中没有任何当前缺失的文件。

## 10. 风险与注意事项

- 严禁把 `deploy.env`、BOS AK/SK、模型权重提交到 git / 写进文档 / 贴到日志。
- 网关默认只监听 `127.0.0.1`，远程访问必须经过带鉴权的反向代理。
- 模型加载需数分钟；健康检查通过只说明服务可访问，**不代表推理正常**，交付前必须用真实输入做端到端验证并确认 BOS 上传成功。
- 单卡显存 80GB；显存不足时调低 `CAR_RESIDENT_GPU_MEMORY_UTILIZATION` 或 `CAR_RESIDENT_MAX_MODEL_LEN`，模型本身装不下单卡时需调整部署方案。
- 修改 `deploy.env`（Docker 模式）后需重建容器；重启前先确认任务已结束。
- 重新发布 dist 包前，先移走 `dist/` 下同名 tar 和 `.sha256` 文件。

## 11. 常用命令速查

```bash
# 预检
bash scripts/preflight.sh

# 常驻单卡启动（后端 8090 + 网关 8091）
CAR_SERVICE_GPU_ID=0 CAR_SERVICE_PORT=8090 GATEWAY_PORT=8091 bash scripts/start_car_resident_gpu_service.sh

# 自动选卡启动
bash scripts/start_car_single_gpu_free_ports.sh

# 家装/共享后端 + 共享网关
HOME_MODEL_PATH=/data/models/Qwen3-30B-A3B-Instruct-2507 bash scripts/start_home_service.sh 0 8000
bash scripts/start_shared_gateway.sh 8001 http://127.0.0.1:8000

# 健康检查与冒烟
curl -fsS http://127.0.0.1:8090/health
curl -fsS http://127.0.0.1:8091/health
bash scripts/smoke_test.sh

# 重新打 Docker 包（依赖 /home/qianxiyu/miniforge3/envs/vllm，镜像 tag 默认 intent-service:20261208）
bash docker/package.sh
bash docker/bundle.sh

# 构建带运行时的源码发布包
PYTHON_ENV_SOURCE=/path/to/venv bash scripts/build_runtime_package.sh runtime

# 清理残留推理进程
python3 scripts/gpu_cleanup.py
```
