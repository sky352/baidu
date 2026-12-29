# 统一意图服务迁移部署说明

本文用于把统一的 `intent_service` 从已经验证过的构建环境迁移到另一台 Linux GPU 机器。第一次部署请按本文顺序执行。

## 1. 交付物与外部依赖

完整部署由以下部分组成：

| 项目 | 是否包含在源码仓库 | 说明 |
| --- | --- | --- |
| 服务代码和脚本 | 是 | `app/`、`scripts/`、`deploy/` 等 |
| Python/vLLM 运行环境 | 否，构建时加入 | 完整运行包中的 `python_env/` |
| 模型权重 | 否 | 单独传输或挂载到目标机器 |
| 部署配置和密钥 | 否 | 在目标机器创建 `deploy.env` |
| NVIDIA 驱动 | 否 | 由目标机器管理员安装 |

只有源码包时不能直接启动模型服务。推荐交付包含 `python_env/` 的完整运行包，并单独提供模型目录和部署配置。

## 2. 目标机器要求

- Linux x86_64；操作系统和系统库应与运行环境的构建机器兼容。
- 一张显存满足模型要求的 NVIDIA GPU。
- 已安装与 PyTorch CUDA 构建兼容的 NVIDIA 驱动，`nvidia-smi` 可正常执行。
- 模型、输入输出、缓存和日志目录具有足够空间。
- 能访问业务所需的 BOS 地址。

不支持把 macOS 或 Windows 中的 Python 环境直接复制到 Linux 使用。通常不需要在目标机单独安装完整 CUDA Toolkit，但 NVIDIA 驱动必须满足 PyTorch/vLLM 的要求。

## 3. 在构建机器生成完整运行包

构建必须在已经验证能正常导入 vLLM、PyTorch，并且与目标机器兼容的 Linux 环境中完成。完整运行包默认使用 `conda-pack` 处理环境中的绝对路径；先确认构建机可以执行 `conda-pack --version`，或者来源环境中存在 `bin/conda-pack`，不可用时在对应 Conda 环境中安装它。

先确认 Python 环境：

```bash
which python
conda-pack --version
python - <<'PY'
import torch
import vllm
print("vLLM:", vllm.__version__)
print("PyTorch:", torch.__version__)
print("PyTorch CUDA:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
PY
```

假设验证过的环境位于 `/opt/venvs/vllm`：

```bash
cd /path/to/keyue-data-engine

PYTHON_ENV_SOURCE=/opt/venvs/vllm \
bash intent_service/scripts/build_runtime_package.sh runtime
```

构建成功后检查：

```bash
test -x output/intent_service/python_env/bin/python
test -f output/intent_service/requirements.lock.txt
output/intent_service/python_env/bin/python -c \
  "import torch,vllm; print(torch.__version__, vllm.__version__, torch.version.cuda)"
```

`requirements.lock.txt` 记录本次构建环境中的精确 Python 依赖版本，必须与运行包一起保留。

不要依赖普通目录复制来制作跨机器 Python 环境。确需诊断时可以设置 `ALLOW_UNSAFE_ENV_COPY=1`，但这种包可能保留原机器的绝对路径，不能认定为正式可迁移交付物。

将完整目录打包：

```bash
cd /path/to/keyue-data-engine/output
tar -czf intent_service_runtime.tar.gz intent_service
```

## 4. 传输运行包和模型

示例：

```bash
scp intent_service_runtime.tar.gz user@new-machine:/opt/
rsync -avP /path/to/Qwen3-30B-A3B-Instruct-2507/ \
  user@new-machine:/data/models/Qwen3-30B-A3B-Instruct-2507/
```

也可以从内部制品系统下载运行包、从共享存储挂载模型。不要把 BOS 密钥写入运行包。

## 5. 在目标机器创建配置

解压并进入服务目录：

```bash
cd /opt
tar -xzf intent_service_runtime.tar.gz
mv intent_service intent-service
cd /opt/intent-service
```

推荐用脚本生成 `deploy.env`。先在当前 shell 中设置模型路径、bucket 和通过安全渠道获得的 BOS 凭证：

```bash
export CAR_DEFAULT_MODEL_PATH=/data/models/Qwen3-30B-A3B-Instruct-2507
export BOS_INPUT_AK=... BOS_INPUT_SK=... BOS_IN_BUCKETS=实际输入bucket
export BOS_OUTPUT_AK=... BOS_OUTPUT_SK=... BOS_OUT_BUCKET=实际输出bucket
# 可选：CAR_SERVICE_GPU_ID、CAR_SERVICE_PORT、GATEWAY_PORT、DATA_ROOT

bash scripts/init_deploy_env.sh
```

脚本会检查模型目录中的 `config.json`，生成权限为 `600` 的 `deploy.env`，已存在时不会覆盖（需要覆盖时设置 `FORCE=1`）。运行数据默认写在服务目录的 `runtime/` 下。

也可以手动创建：

```bash
cp deploy.env.example deploy.env
chmod 600 deploy.env
```

手动编辑时，至少确认以下配置：

```bash
PYTHON_ENV_DIR=/opt/intent-service/python_env

SERVICE_HOST=127.0.0.1
CAR_SERVICE_GPU_ID=0
CAR_SERVICE_PORT=8090
GATEWAY_PORT=8091

CAR_DEFAULT_MODEL_PATH=/data/models/Qwen3-30B-A3B-Instruct-2507

SHARED_DIR=/data/car-intent/input
LOCAL_OUTPUT_ROOT=/data/car-intent/output
CAR_INTENT_CACHE_PATH=/data/car-intent/cache/query_cache.pkl

BOS_INPUT_AK="由安全渠道提供的输入账号AK"
BOS_INPUT_SK="由安全渠道提供的输入账号SK"
BOS_INPUT_HOST=bj.bcebos.com
BOS_IN_BUCKETS="实际输入bucket"
BOS_OUTPUT_AK="由安全渠道提供的输出账号AK"
BOS_OUTPUT_SK="由安全渠道提供的输出账号SK"
BOS_OUTPUT_HOST=bj.bcebos.com
BOS_OUT_BUCKET="实际输出bucket"
BOS_OUT_PREFIX=car_intent
```

`CAR_DEFAULT_MODEL_PATH` 必须是目标机器上的绝对路径，并且目录中至少存在 `config.json` 和完整模型权重。

## 6. 部署前检查

先检查 GPU 和驱动：

```bash
nvidia-smi
```

然后执行项目预检：

```bash
cd /opt/intent-service
bash scripts/preflight.sh
```

预检会检查：

- 首次解压后执行 `conda-unpack`，修正运行环境中的目标机路径；
- Python 解释器和关键依赖；
- NVIDIA 驱动以及 PyTorch CUDA 可用性；
- GPU 编号；
- 模型路径和 `config.json`；
- 运行目录写权限；
- 必填 BOS 配置。

必须处理所有 `[FAIL]` 后再启动服务。

## 7. 启动与验证

启动常驻单卡后端和 Gateway：

```bash
cd /opt/intent-service
bash scripts/start_car_resident_gpu_service.sh
```

模型加载可能需要数分钟。查看日志：

```bash
tail -f runtime/logs/car-resident-gpu0_port8090.log
tail -f runtime/logs/gateway_resident_gpu0_port8091.log
```

健康检查：

```bash
curl -fsS http://127.0.0.1:8090/health
curl -fsS http://127.0.0.1:8091/health
bash scripts/smoke_test.sh
```

健康检查只证明服务可访问。正式交付前还必须使用一份小型真实输入执行端到端推理，并确认结果成功上传到 BOS：

```bash
SMOKE_INPUT_URL=https://example.com/small-input.json \
bash scripts/smoke_test.sh
```

## 8. 没有现成运行环境时

只能在目标 Linux GPU 机器联网安装时，可执行：

```bash
cd /opt/intent-service
PYTHON_BOOTSTRAP=python3.10 bash scripts/install_runtime_env.sh
```

该命令会创建 `python_env/` 并生成 `requirements.lock.txt`。由于手写 `requirements.txt` 中的 vLLM、PyTorch 没有固定版本，这种方式不保证与原线上环境完全一致。第一次安装成功后必须完成模型加载和真实推理验证，并保存生成的 lock 文件或重新制作完整运行包。

## 9. 常见问题

### `python_env/bin/python` 不存在

当前拿到的是源码包，不是完整运行包。重新执行第 3 节的构建，或者在目标机器执行 `scripts/install_runtime_env.sh`。

### `torch.cuda.is_available()` 返回 `False`

检查 NVIDIA 驱动、GPU 是否可见，以及 PyTorch CUDA 构建与驱动是否兼容：

```bash
nvidia-smi
python_env/bin/python -c \
  "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

### 模型路径检查失败

确认 `CAR_DEFAULT_MODEL_PATH` 是目标机器上的绝对目录，目录中有 `config.json`、分词器文件和所有权重分片。

### 显存不足

确认没有其他进程占用 GPU，必要时降低 `CAR_RESIDENT_GPU_MEMORY_UTILIZATION` 或 `CAR_RESIDENT_MAX_MODEL_LEN`。模型本身无法装入单卡时，需要调整模型或部署方案，不能只靠启动脚本解决。

### BOS 检查或上传失败

分别检查 `BOS_INPUT_AK/SK`、`BOS_OUTPUT_AK/SK`、bucket、endpoint、网络和账号权限。输出配置不会回退到输入凭证；不要把真实密钥粘贴到日志、文档或 Git 提交中。

## 10. 交付验收清单

- [ ] 运行包包含 `python_env/bin/python`。
- [ ] 运行包包含 `requirements.lock.txt`。
- [ ] 目标机器 `nvidia-smi` 正常。
- [ ] 模型目录完整，路径已写入 `deploy.env`。
- [ ] BOS 配置通过安全渠道写入 `deploy.env`。
- [ ] `scripts/preflight.sh` 全部通过。
- [ ] 后端和 Gateway 健康检查通过。
- [ ] 小型真实数据推理成功。
- [ ] 结果成功上传至 BOS。
- [ ] 已记录 GPU 型号、驱动版本、PyTorch、CUDA 和 vLLM 版本。

完成以上检查后，才能把该运行包认定为可迁移、可交付版本。
