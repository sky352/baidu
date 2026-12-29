# 汽车 / 家装意图服务部署说明

> 核查时间：2026-10-26。本文说明当前使用 **GPU 4、GPU 5** 的两条服务链路。
> 项目入口：`/home/qianxiyu/project/intent_task`，实际目录：`/ssd3/qianxiyu/project/intent_task`。

## 1. 当前部署

| 对外网关端口 | 推理后端端口 | GPU | 支持场景 |
| --- | --- | --- | --- |
| 8090 | 18191 | 5 | 汽车、家装 |
| 8091 | 8092 | 4 | 汽车、家装 |

```text
客户端 → 8090 网关 → 18191 后端 → GPU 5
客户端 → 8091 网关 →  8092 后端 → GPU 4
```

- 客户端使用 **8090 或 8091** 提交和查询任务，两条链路分别使用一张卡，并非两卡联合推理。
- **同一个任务必须在提交时使用的网关查询**，不要在两个端口间交叉查询。
- 网关只负责接收、转发、查询和返回结果，**不占用 GPU**；模型由后端常驻加载。
- 后端模块虽然叫 `services.home_service`，实际同时支持 `car_v1` 和 `jiazhuang_v1`。
- “内部后端”是逻辑角色；当前网关、后端均监听 `0.0.0.0`，不代表后端仅本机可访问。

核查时四个 `/health` 均正常、两个后端 `model_loaded=true`、活动任务均为 0。

### 模型参数

| 配置项 | 当前值 |
| --- | --- |
| 模型 | `/ssd3/qianxiyu/Qwen3-30B-A3B-Instruct-2507` |
| Python | `/ssd3/qianxiyu/miniforge3/envs/vllm/bin/python` |
| 最大模型上下文 | `8192` tokens（不是 query 的字符数） |
| 显存利用率 | `0.85` |
| `max_num_seqs` | `16` |
| 默认推理批量 / 默认最大生成长度 | `16` / `128` tokens |
| 单卡显存占用 | 核查时约 73,000 MiB，仅供参考 |

## 2. 一键启动 / 重启

```bash
cd /home/qianxiyu/project/intent_task
sh start.sh
```

**这是重启脚本，不是只补启缺失进程。** 它按以下顺序执行：

```text
GPU5：停后端 → 启后端 → 等模型加载并校验 → 重启网关 → 校验路由
GPU4：停后端 → 启后端 → 等模型加载并校验 → 重启网关 → 校验路由
```

任一步校验失败立即退出，后续链路不再处理；已处理的链路不会自动回滚。
后端加载最长等待 240 秒，网关最长等待 30 秒。

### 重启前必看

1. **先暂停调用方提交新任务，再确认两个网关和两个后端都没有活动任务。**
2. 脚本会检查后端 `active_tasks`，非 0 时中止；但健康检查失败时不能保证保护有效，也不检查网关任务数，不能把它当成无损滚动部署。
3. 重启会丢失进程内任务状态，旧 `task_id` 可能无法再查询。重启后端期间，旧网关仍可能接收到请求。
4. 需要 `sudo` 权限、`curl`、`nvidia-smi`，以及有效的 BOS 输入 / 输出凭证。
5. 当前脚本通过语法及辅助逻辑检查，**尚未完成整套线上重启验收**。

只有确认可以打断任务时才使用：

```bash
sh start.sh --force
```

### BOS 凭证

后端输入、输出使用**两套不同凭证**：

| 用途 | Bucket | 环境变量 |
| --- | --- | --- |
| 输入读取 | `customer-insight-dev` | `HOME_BOS_INPUT_AK`、`HOME_BOS_INPUT_SK` |
| 结果上传 | `acg-algo-public` | `HOME_BOS_OUTPUT_AK`、`HOME_BOS_OUTPUT_SK` |

Host 均为 `bj.bcebos.com`。请通过安全方式在当前 shell 中 export 四个变量，**不要把真实密钥写进 README、提交到仓库或贴到日志中**。

若任一 AK 未设置，脚本尝试从 `CRED_REF_PORT=8096` 的进程环境读取四个变量；最终四个变量必须完整。若两个 AK 已设置但 SK 缺失，脚本会直接校验失败，不会补读。
**8096 只是凭证参考端口，不是本次两条生产链路的后端。** 首次冷启动若参考服务不存在，必须提前准备好四个环境变量。

### 修改 GPU / 端口、扩容或改单卡

编辑 `start.sh` 顶部：

```bash
# 每行格式："GPU号 后端端口 网关端口"
SERVICES=(
    "5 18191 8090"
    "4 8092  8091"
)
```

- 扩容：增加一行，使用**确认空闲**的 GPU、后端端口、网关端口，GPU 和端口不能重复。
- 单卡：只保留目标链路一行。**删除配置行不会自动关闭原链路**，旧链路需要另行停服。
- 修改后执行 `sh start.sh`；脚本会处理配置中的所有链路，不只处理新增项。
- 不要直接用代码默认参数手工启动后端：当前部署必须显式设置 `8192 / 0.85 / 16`，避免回退成 `4096 / 0.75`。

## 3. 健康检查与日志

```bash
cd /home/qianxiyu/project/intent_task

# 网关：检查路由是否指向对应后端
curl -sS http://127.0.0.1:8090/health
curl -sS http://127.0.0.1:8091/health

# 后端：检查 resident_model.model_loaded、model_config、active_tasks
curl -sS http://127.0.0.1:18191/health
curl -sS http://127.0.0.1:8092/health

# 检查显卡占用
nvidia-smi
```

日志路径（相对于项目根目录）：

| 服务 | 日志 |
| --- | --- |
| 8090 网关 / GPU5 链路 | `logs/gateway_shared_gpu5_port8090.log` |
| 18191 后端 / GPU5 | `logs/unified_gpu5_18191.log` |
| 8091 网关 / GPU4 链路 | `logs/gateway_shared_gpu4_port8091.log` |
| 8092 后端 / GPU4 | `logs/unified_gpu4_8092.log` |

```bash
tail -n 100 -f logs/gateway_shared_gpu5_port8090.log
tail -n 100 -f logs/unified_gpu5_18191.log

# 按实际 task_id 查找对应链路的日志
grep -F '实际task_id' logs/gateway_shared_gpu5_port8090.log logs/unified_gpu5_18191.log
```

运行产物和本地缓存分别位于 `runtime_prod_gpu5/`、`runtime_prod_gpu4/`，不要在服务运行中随意删除。

## 4. 客户端调用

### 提交汽车任务

下面是 **网关协议**，将 `inputObjectKey` 替换为输入桶里真实存在的对象 key 或前缀：

```bash
curl -sS -X POST http://127.0.0.1:8090/async_submit \
  -H 'Content-Type: application/json' \
  -d '{
    "industry": "car",
    "prompt_id": "car_v1",
    "body": {
      "taskType": "se",
      "inputObjectKey": "替换为实际输入对象key或前缀"
    }
  }'
```

- 家装任务改为 `industry: "jiazhuang"`、`prompt_id: "jiazhuang_v1"`。
- 另一张卡使用 `8091`，请求格式相同。
- **共享意图链路请把 BOS 输入写在 `body.inputObjectKey` 中，不要用顶层 `input_bos_key` 替代。**
- 也可使用顶层 `input_url` 或 `input_local_path`；本地路径必须在服务所在机器上可读。
- 提交响应中的 `task_id` 由网关生成，请保存，并用于后续查询。

### 查询结果

```bash
curl -sS http://127.0.0.1:8090/get/替换为提交返回的task_id
```

建议客户端每 **10～30 秒**查询一次，以 `status` 为准：

| status | 含义 / 处理方式 |
| --- | --- |
| `pending` | 等待处理，继续查询 |
| `processing` | 处理中，继续查询，不代表卡死 |
| `done` | 整条 pipeline 完成，包含结果上传 BOS 成功；读取 `output_bos_urls`，摘要见 `meta_bos_url` |
| `failed` | 失败，查看 `error`、`error_detail`，再结合对应链路日志排查 |
| `canceled` | 已标记取消；不保证正在执行的 GPU 推理线程已经停止 |

**推理完成不等于任务完成**，后处理和结果上传也必须成功。不要用耗时、QPS 或估算 ETA 代替终态判断。

## 5. 当前运行版本与待生效改动

核查时，网关仍是 **10 月 13 日**启动的进程，后端仍是 **10 月 16 日**启动的进程；没有开启自动重载。

| 能力 | 当前情况 |
| --- | --- |
| 常驻模型、汽车 / 家装共享后端 | 当前运行中 |
| 长 query 截断兜底、共享 `LLM.generate` 推理互斥锁 | 已在 10 月 16 日重启后加载 |
| 后端推理进度、网关中文错误摘要和 `error_code` | 10 月 23 日已改源码，当前进程尚未重启加载 |
| 网关内部轮询从 2 秒改为 10 秒 | 同上，当前运行版本仍为旧轮询逻辑 |
| 最长等待从 3600 秒改为 10800 秒、600 秒无进度检测、连续 6 次轮询错误容忍 | 同上，尚未在当前进程生效 |
| QPS / ETA 返回 | 未实现 |

新代码失败响应保留原有字段，并增加 `error_code`；`error` 改为中文摘要，`error_detail` 改为精简原因。**不要把“源码已修改”当成“线上已生效”。** 下次重启会加载这些改动。

待上线逻辑的限制：进度只覆盖实际推理批次，`total` 是清洗、去重、缓存命中处理后需要推理的数量，不是原始输入行数；下载、锁等待、后处理、上传长时间不更新可能触发 600 秒停滞误判。10800 秒仍是硬上限，即使有进度也可能超时。取消仅尽力发起，不能保证终止 executor 中的推理线程。上线前应确认这些限制适合当前长任务。

## 6. 常见问题

| 现象 | 优先检查 |
| --- | --- |
| 网关启动但不占 GPU | 正常；应检查对应后端和 `model_loaded` |
| `address already in use` | 先用 `ss -ltnp` 查目标端口，避免重复启动或误杀其他服务 |
| `Engine core initialization failed` / 重启后显存未释放 | 检查该 GPU 的 vLLM EngineCore 残留；只杀后端父进程可能不够，禁止批量杀全机 Python 进程 |
| `Access Denied` / 结果上传失败 | 优先核对输出桶凭证和权限，不要拿输入凭证代替输出凭证 |
| 输入为空 / 找不到 BOS 对象 | 核对 `body.inputObjectKey`、输入 bucket、对象前缀和读取权限 |
| 输入超过模型长度 | 核对 `/health` 中是否为 8192；限制作用于完整 prompt 和生成预算，并非固定 query 字数，截断兜底也不应视为绝对保证 |
| 一直 `processing` | 看对应后端日志是否推进，并区分下载、推理、锁等待和上传阶段；不要直接重复提交大任务 |
| `IndexError` | 保留 task_id 和完整后端异常证据，不要仅凭异常名认定是超长输入或并发冲突 |
| 重启后 task_id 查不到 | 任务状态保存在进程内存中，重启会丢失；先确认是否已产出结果，再决定是否重新提交 |

本 README 是 GPU4 / GPU5 部署入口。`deploy/services/README.md` 等子目录文档保留作历史 / 模块参考，其中 GPU6、8096、8002 等旧部署示例**不代表本文这两条链路**。
