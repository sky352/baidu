# 汽车 / 家装独立推理后端（2026-10-23 代码版本）

本目录提取自 `intent_task` 项目，入口是 **`services.home_service:app`**。汽车和家装共用一套后端，按 `prompt_id` 选择场景。

**目标代码版本：2026-10-23；提取日期：2026-10-26。** 包含长 query 截断兜底、推理互斥锁，以及 10 月 23 日新增的推理进度回调、进度状态存储和查询响应中的进度字段。

## 1. 目录

```text
backend_export/
├── README.md
├── start_backend.sh                  # 独立启动入口
├── run_backend_any_machine.sh        # 新机器环境准备和启动入口
├── start_gateway.sh                  # 网关启动脚本
├── bos_gateway_single_gpu.py         # 最新网关源码
├── bos_manager.py                    # 网关 BOS 工具
├── requirements.txt                 # 当前环境直接依赖版本快照
├── car_intent_core.py                # 汽车 prompt / 解析等核心代码
├── car_intent_cache.py               # 汽车核心依赖的缓存工具
└── deploy/
    ├── llm_utils_keyword_home.py      # 常驻模型、汽车/家装推理、锁、截断、进度
    └── services/
        ├── __init__.py
        ├── home_service.py           # HTTP 接口、异步任务管理
        ├── home_pipeline.py          # 输入、清洗、缓存、推理、输出
        ├── home_bos.py               # BOS 下载 / 上传
        └── home_uvicorn_log_config.json
```

已包含后端和最新网关源码。模型权重需单独准备，BOS 凭证通过环境变量配置，请保留本项目目录结构。

网关启动：先启动后端，再在另一个已激活环境并配置 BOS 凭证的终端执行 `sh start_gateway.sh 8001 http://127.0.0.1:8000`。网关默认监听本机，不停止已有服务；`BOS_AK/SK` 未设置时使用 `HOME_BOS_OUTPUT_AK/SK`。提取版移除了源码内置密钥，并将共享临时目录放在提取目录下。

网关提交接口为 `POST http://127.0.0.1:8001/async_submit`，汽车请求格式如下，家装改用 `industry: "jiazhuang"` 和 `prompt_id: "jiazhuang_v1"`：

```json
{
  "industry": "car",
  "prompt_id": "car_v1",
  "body": {
    "taskType": "se",
    "inputObjectKey": "替换为实际输入key"
  }
}
```

使用提交返回的 `task_id` 在同一网关查询 `GET /get/{task_id}`。汽车/家装共享链路由后端使用各自输入/输出凭证处理 BOS；网关完成字段为 `output_bos_urls`、`meta_bos_url`。股票/视频路由代码保留，对应服务不包含在本目录。

## 2. 运行环境

### 环境要求

| 项目 | 要求 |
| --- | --- |
| 操作系统 | Linux |
| Python | 3.12（源码提取环境使用的版本） |
| GPU | 支持所选 PyTorch / vLLM 构建的 NVIDIA GPU，显存需满足模型加载和推理需求 |
| 驱动 / CUDA | 与安装的 PyTorch、vLLM 版本匹配 |
| 模型 | 单独准备 `Qwen3-30B-A3B-Instruct-2507` 模型文件 |
| 对象存储 | 可读取输入、上传结果的百度 BOS Bucket 和凭证 |

### 创建虚拟环境并安装依赖

下载或克隆包含本目录的仓库后，进入含有 `requirements.txt` 和 `start_backend.sh` 的目录，再执行：

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check

# 确认驱动和 PyTorch 能识别 GPU
nvidia-smi
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA:', torch.version.cuda); print('GPU available:', torch.cuda.is_available())"
```

依赖清单包含 `vllm==0.8.5.post1`、`torch==2.6.0` 等原环境版本，是直接依赖快照，**不是完整环境锁文件**。这组版本尚未在干净环境中验证可直接安装；若 pip 报版本冲突，应依据 vLLM 官方安装说明选择兼容的 PyTorch / CUDA 组合，再验证推理，不要使用 `--no-deps` 绕过冲突。

`json_repair` 在汽车核心里是可选导入，不在原环境已安装依赖清单中。

如果希望用一个脚本完成环境准备和启动，可以使用：

```bash
export HOME_MODEL_PATH=/path/to/Qwen3-30B-A3B-Instruct-2507
export HOME_BOS_INPUT_AK='从安全渠道获取'
export HOME_BOS_INPUT_SK='从安全渠道获取'
export HOME_BOS_OUTPUT_AK='从安全渠道获取'
export HOME_BOS_OUTPUT_SK='从安全渠道获取'

./run_backend_any_machine.sh 0 8000
```

脚本会创建本目录下的 `.venv`、安装 `requirements.txt`、检查 NVIDIA GPU 和 PyTorch CUDA、检查模型目录与端口，然后以前台方式启动后端。设置 `INSTALL_DEPS=0` 可以跳过重复安装。脚本不包含模型权重、CUDA/NVIDIA 驱动和真实 BOS 凭证；这三项需要在目标机器单独准备。`vllm` 和 `torch` 的安装必须与目标机器驱动/CUDA 匹配，若依赖安装失败，应先按目标机器的 vLLM 安装方式准备环境，再使用 `INSTALL_DEPS=0` 启动。

## 3. 启动

以下以 GPU `0`、端口 `8000` 为例，请根据部署机器选择空闲 GPU 和端口。脚本不会 kill 或重启旧服务，也不读取其他进程的凭证。

先通过安全方式在 shell 中设置：

```bash
export PYTHON_BIN=python
export HOME_MODEL_PATH=/path/to/Qwen3-30B-A3B-Instruct-2507
export HOME_BOS_INPUT_HOST=bj.bcebos.com
export HOME_BOS_INPUT_BUCKET=your-input-bucket
export HOME_BOS_OUTPUT_HOST=bj.bcebos.com
export HOME_BOS_OUTPUT_BUCKET=your-output-bucket
# 以下四项必须由安全渠道提供真实值，不要把密钥写进源码或提交仓库：
# HOME_BOS_INPUT_AK、HOME_BOS_INPUT_SK
# HOME_BOS_OUTPUT_AK、HOME_BOS_OUTPUT_SK
```

将模型路径、输入/输出 Bucket 和四个凭证变量替换为自己的配置。上述模型路径是占位符，必须指向已下载的本地模型目录。输入凭证需有读取权限，输出凭证需有写入权限。

```bash
# 在已激活虚拟环境、包含 start_backend.sh 的目录执行
sh start_backend.sh 0 8000
```

脚本默认前台运行，日志输出到终端；需要后台运行时可自行用 `nohup`/进程管理器托管。默认仅监听 `127.0.0.1`，远程访问需设置 `BACKEND_HOST=0.0.0.0` 并做好网络访问控制；当前接口不要直接暴露到公网。

默认参数：`max_model_len=8192`、`gpu_memory_utilization=0.85`、`max_num_seqs=16`、单卡推理。可通过对应 `HOME_LLM_*` 环境变量覆盖。
运行目录默认在本目录的 `runtime_gpu<GPU>_port<PORT>/`，可通过 `HOME_RUNTIME_ROOT` 修改。模型权重需单独准备，修改 `HOME_MODEL_PATH` 即可。

## 4. 接口示例

以下是**后端直连协议**，与网关的 `body.inputObjectKey` 包装格式不同。先设置实际监听端口：

```bash
PORT=8000
curl -sS "http://127.0.0.1:$PORT/health"
```

`resident_model.model_loaded=true` 表示模型已加载；同时核对 `resident_model.model_config`。

### 提交汽车任务

将输入 key 和唯一任务 ID 改为实际值：

```bash
curl -sS -X POST "http://127.0.0.1:$PORT/async_submit" \
  -H 'Content-Type: application/json' \
  -d '{
    "taskID": "car_demo_001",
    "taskType": "se",
    "scene": "car",
    "industry": "car",
    "prompt_id": "car_v1",
    "runLLM": true,
    "inputObjectKey": "替换为实际输入对象key或前缀"
  }'
```

家装任务改为 `scene/industry: "jiazhuang"`、`prompt_id: "jiazhuang_v1"`。也可用顶层 `input_local_path` 指向本机可读的测试文件，替代 BOS 输入。

### 查询与取消

使用提交接口返回的 `task_id`：

```bash
TASK_ID=替换为提交返回的task_id
curl -sS "http://127.0.0.1:$PORT/get/$TASK_ID"
curl -sS -X POST "http://127.0.0.1:$PORT/cancel/$TASK_ID"
```

建议每 10～30 秒查询一次：

- `pending` / `processing`：继续等待。
- `done`：包括后处理和 BOS 上传完成；结果看 `output_bos_urls`、`summary_bos_url`、`done_bos_url`。
- `failed`：看 `error`、`error_detail` 和终端日志。
- `canceled`：已标记取消，但不能保证 executor 中正在运行的 GPU 推理线程立即停止。

## 5. 使用限制

- 任务状态保存在内存，服务重启后会丢失；取消不能替代可靠的 GPU 线程中断。
- `processing` 响应可返回 `progress.processed`、`progress.total`、`progress.seconds_since_progress`。`total` 是清洗、去重、缓存命中处理后实际需要推理的数量，不是输入原始行数；进度不覆盖下载、锁等待、上传等全部阶段。未实现 ETA，仍应根据 `status` 判断任务是否结束。
- 已包含网关中文错误摘要、`error_code`、10 秒内部轮询、600 秒停滞检测、3 小时硬等待上限和连续 6 次轮询错误容忍。下载、锁等待和上传可能因没有进度而误判停滞，取消不保证停止 GPU 线程。后端直连失败响应仍可能包含原始异常堆栈。
- 默认 prompt 内置在代码中；自定义 prompt 文件需另行提供。长 query 有截断兜底，但不要把它当成任意模板下绝对不超长的保证。
- 本次只做源码一致性、语法和离线依赖检查，未加载模型启动新服务，未执行 BOS 端到端任务。
