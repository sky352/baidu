# Home Intent Backend Service

本文档说明家装意图服务的后端链路、接口约定、处理策略、输出文件和客户端接入方式。

## 目录结构

核心文件：

```text
services/
├── home_gateway.py              # 对外网关入口，负责排队和路由后端
├── home_service.py              # 后端异步任务服务入口，负责实际 pipeline
├── home_pipeline.py             # 家装意图业务 pipeline
├── home_client.py               # 客户端提交任务、轮询状态、返回结果 BOS URL
├── home_bos.py                  # BOS 上传下载封装
├── home_uvicorn_log_config.json # uvicorn 带时间戳日志配置
├── start_home_gateway.sh        # 启动对外网关，默认端口 8093
├── start_home_backend_service.sh # 启动后端服务，默认端口 8094
└── runtime/                     # 服务运行时本地工作目录
```

目标线上拓扑和 8091 汽车服务一致，采用网关 + 后端两层：

```text
client -> 8093 home_gateway -> 8094 home_service backend
```

实际 runtime 和 cache 路径在：

```text
/ssd3/qianxiyu/project/intent_task/deploy/services/runtime
```

`jiazhuang_service/` 是交付/包目录副本，客户端对接方优先使用其中的 `services/home_client.py`。

## 整体链路

```text
调用方
  ↓
home_client.py
  ↓ POST /async_submit
home_gateway.py（8093，对外入口）
  ↓ 排队并路由到后端
home_service.py（8094，后端服务）
  ↓ 后台异步执行
home_pipeline.py
  ↓ 下载输入 BOS、构建 query、按 version 执行策略、生成结果
上传 query_intent_labels.json / summary.json / _SUCCESS 到 BOS
  ↓
home_gateway.py /get/{task_id} 返回 output_bos_urls
  ↓
home_client.py 过滤 summary.json 和 _SUCCESS，只返回业务结果 BOS URL
```

客户端现在不下载结果 CSV，不解析本地数据，也不维护本地 cache。

Gateway 负责：

```text
1. 维护对外任务状态和轮询接口
2. 按 HOME_BACKENDS 后端列表排队路由任务
3. 一个后端同一时间只租给一个 gateway 任务，避免直接压到后端
4. 透传后端 output_bos_urls / summary_bos_url / done_bos_url
5. 取消任务时转发 cancel 到后端
```

后端 `home_service.py` 仍负责 BOS 下载、pipeline 执行、SQLite LLM cache 和 BOS 上传。

## 服务入口

对外网关文件：

```text
services/home_gateway.py
```

后端服务文件：

```text
services/home_service.py
```

对外接口由 gateway 提供：

```text
GET  /health
POST /async_submit
GET  /get/{task_id}
POST /cancel/{task_id}
```

默认对外服务地址：

```text
http://gajl-sys-rpm124alh2md.gajl:8093
```

推荐启动方式：

```bash
cd /ssd3/qianxiyu/project/intent_task/deploy

# 先启动后端服务，默认 127.0.0.1:8094
bash services/start_home_backend_service.sh

# 再启动对外网关，默认 0.0.0.0:8093，路由到 HOME_BACKENDS
bash services/start_home_gateway.sh
```

默认日志和 pid：

```text
/ssd3/qianxiyu/project/intent_task/deploy/log/home-gateway_port8093.log
/ssd3/qianxiyu/project/intent_task/deploy/log/home-gateway_port8093.pid
/ssd3/qianxiyu/project/intent_task/deploy/log/home-backend-gpu6_port8094.log
/ssd3/qianxiyu/project/intent_task/deploy/log/home-backend-gpu6_port8094.pid
```

日志带时间戳，可用：

```bash
tail -f /ssd3/qianxiyu/project/intent_task/deploy/log/home-gateway_port8093.log
tail -f /ssd3/qianxiyu/project/intent_task/deploy/log/home-backend-gpu6_port8094.log
```

## 请求参数

`POST /async_submit` 请求体示例：

```json
{
  "taskID": "jiazhuang_home_intent_20260722",
  "taskType": "se",
  "scene": "jiazhuang",
  "inputObjectKey": "kit/full/se_extend/home-keywords/20260722/",
  "outputObjectKey": "kit/home/jiazhuang_home_intent_20260722/",
  "version": "a"
}
```

字段说明：

```text
taskID           任务 ID，建议调用方传入，便于排查和追踪
taskType         任务类型，当前默认 se
scene            场景标识，不传默认 jiazhuang；服务端据此映射 promptID 和独立 SQLite cache
inputObjectKey   输入数据在 BOS 上的 object key 前缀
outputObjectKey  输出结果写入 BOS 的 object key 前缀
version          处理版本，当前支持 a / c；不传时默认 c
promptID         服务端根据 scene 自动解析，客户端通常不需要传
```

版本说明：

```text
version=a  关键词直出：不跑 LLM，只输出关键词命中的 mobile_md5
version=c  LLM recall：按 scene 映射 promptID 和对应 SQLite cache；命中的 query 直接复用标签，未命中的 query 才送 LLM 打标，再按标签召回 mobile_md5
```

### Scene、Prompt 与 Cache 映射

客户端只需要传 `scene`，服务端负责完成：

```text
scene -> promptID -> prompt 文件/内置 prompt -> promptID 对应 SQLite DB -> query 标签
```

默认映射：

```text
jiazhuang -> jiazhuang_v1 -> home_llm_query_cache.db
```

可通过 `HOME_SCENE_PROMPT_IDS` 配置更多场景，例如：

```bash
export HOME_SCENE_PROMPT_IDS='{"jiazhuang":"jiazhuang_v1","car":"car_v1"}'
export HOME_PROMPT_ROOT=/ssd3/qianxiyu/project/intent_task/deploy/prompts
```

非默认 `promptID` 使用独立 cache：

```text
{HOME_LLM_CACHE_DB_DIR}/home_llm_<promptID>.db
```

客户端不传 prompt 正文，避免不同调用方传入不一致的提示词导致标签和 cache 口径不一致。

## Pipeline 处理逻辑

核心文件：

```text
services/home_pipeline.py
```

主要步骤：

```text
1. 解析请求参数和 BOS 配置
2. 根据 inputObjectKey 下载输入数据到 runtime 工作目录
3. 读取输入数据，计算关键词命中 query 和 LLM 候选 query
4. version=a：直接用关键词命中结果生成最终 md5_score 和明细
5. version=c：查询 SQLite LLM cache，cache miss 的 query 调用 LLM，结果回写 cache
6. version=c：从 LLM prediction 中筛选装修意图 query，回表匹配 mobile_md5
7. 按 mobile_md5 聚合 query_count，score 当前等于 query_count
8. 生成 intent_match_detail.csv 和 md5_score.csv
9. 上传结果文件、summary.json 和 _SUCCESS 到 outputObjectKey
```

当前 `build_query_artifacts()` 会把已加载的 `df` 和关键词直出 `direct_df` 传给后续阶段，避免重复读取输入文件和重复跑关键词正则。

## LLM Query Cache

`version=c` 使用 SQLite cache 复用历史 LLM 打标结果。

线上默认 cache DB：

```text
/ssd3/qianxiyu/project/intent_task/deploy/services/runtime/home_llm_query_cache.db
```

SQLite 文件包括：

```text
home_llm_query_cache.db
home_llm_query_cache.db-wal
home_llm_query_cache.db-shm
```

表结构：

```sql
CREATE TABLE IF NOT EXISTS query_cache(
  query TEXT PRIMARY KEY,
  value TEXT NOT NULL,
  updated_at REAL
);
```

cache 规则：

```text
key    = 归一化后的 query 字符串
value  = LLM prediction JSON，包括 raw_output、decoration_stage、decoration_direction、reason
命中   = 直接生成本次 llm_result，不送 LLM
未命中 = 只把 miss 的 query 送 LLM，完成后 upsert 回 SQLite
```

如果所有 query 都命中 cache，服务不会校验模型路径、不会 import vLLM、不会加载模型。

相关环境变量：

```text
HOME_LLM_CACHE_ENABLED=1
HOME_LLM_CACHE_DB_PATH=/ssd3/qianxiyu/project/intent_task/deploy/services/runtime/home_llm_query_cache.db
HOME_LLM_CACHE_SQLITE_TIMEOUT=30
HOME_LLM_CACHE_SQLITE_IN_CHUNK=900
```

当前 cache DB 和 `-wal/-shm` 文件会保持 `qianxiyu:DOORGOD` 且组可写。

## 输出文件

任务完成后，服务端会上传：

```text
{outputObjectKey}/output/md5_score_YYYYMMDD.csv
{outputObjectKey}/output/intent_match_detail_YYYYMMDD.csv
{outputObjectKey}/output/summary.json
{outputObjectKey}/_SUCCESS
```

### md5_score.csv

```csv
mobile_md5,score
1ad8a92cd539f2fc4c3bcdb92d8c731a,72
049da06b412e7ba689403536ffd693b4,40
```

字段说明：

```text
mobile_md5  用户手机号 MD5
score       命中 query 数量，当前等于 query_count
```

### intent_match_detail.csv

常见字段：

```text
mobile_md5
score
source
query_count
query
query_level_1
query_level_2
query_level_3
event_day
```

### summary.json

任务汇总文件，用于排查和结果追踪。客户端不会返回完整 summary 内容，只保留业务结果 URL。

### _SUCCESS

完成标记文件，用于标识该任务输出目录已经完整写完。客户端会过滤掉这个 URL。

## 服务端任务状态

提交任务后，`home_gateway.py` 在内存中的 `TASK_STORE` 记录对外任务状态；gateway 把任务路由到后端后，`home_service.py` 也会维护后端任务状态并执行 pipeline。

状态流转：

```text
pending -> processing -> done
pending -> processing -> failed
pending/processing -> canceled
```

`GET /get/{task_id}` 在任务完成时返回示例：

```json
{
  "task_id": "jiazhuang_home_intent_20260722",
  "status": "done",
  "time_cost_sec": 22.11,
  "output_bos_urls": [
    "https://bj.bcebos.com/customer-insight-dev/kit/home/jiazhuang_home_intent_20260722/output/md5_score_20260803.csv",
    "https://bj.bcebos.com/customer-insight-dev/kit/home/jiazhuang_home_intent_20260722/output/intent_match_detail_20260803.csv",
    "https://bj.bcebos.com/customer-insight-dev/kit/home/jiazhuang_home_intent_20260722/output/summary.json"
  ],
  "summary_bos_url": "https://bj.bcebos.com/customer-insight-dev/kit/home/jiazhuang_home_intent_20260722/output/summary.json",
  "done_bos_url": "https://bj.bcebos.com/customer-insight-dev/kit/home/jiazhuang_home_intent_20260722/_SUCCESS",
  "message": "task done"
}
```

失败时返回示例：

```json
{
  "task_id": "jiazhuang_home_intent_20260722",
  "status": "failed",
  "time_cost_sec": 12.34,
  "error": "...",
  "error_detail": "...",
  "message": "task failed"
}
```

## 客户端接入

客户端文件：

```text
/ssd3/qianxiyu/project/intent_task/deploy/jiazhuang_service/services/home_client.py
```

客户端负责：

```text
1. 调用 /async_submit 提交任务
2. 轮询 /get/{task_id}
3. 等待任务 done
4. 从服务端返回的 output_bos_urls 中过滤 summary.json 和 _SUCCESS
5. 返回业务结果 BOS URL
```

客户端不下载 CSV，不解析 CSV，不写本地 tmp，也没有本地 cache。

成功返回格式：

```python
{
    "output_bos_urls": [
        "https://bj.bcebos.com/customer-insight-dev/kit/home/xxx/output/md5_score_20260803.csv",
        "https://bj.bcebos.com/customer-insight-dev/kit/home/xxx/output/intent_match_detail_20260803.csv"
    ]
}
```

失败时按 car 客户端风格返回 tuple：

```python
(-1, "submit request failed: ...")
(-2, "create task failed: ...")
(-3, "task failed: ...")
(-4, "output_bos_urls is empty")
```

## 命令行测试

关键词直出 `version=a`：

```bash
cd /ssd3/qianxiyu/project/intent_task/deploy/jiazhuang_service

/ssd3/qianxiyu/miniforge3/envs/vllm/bin/python services/home_client.py \
  --task-id jiazhuang_home_preview_001 \
  --input-object-key kit/full/se_extend/home-keywords/20260722/ \
  --output-object-key kit/home/jiazhuang_home_preview_001/ \
  --version a
```

LLM recall `version=c`：

```bash
cd /ssd3/qianxiyu/project/intent_task/deploy/jiazhuang_service

/ssd3/qianxiyu/miniforge3/envs/vllm/bin/python services/home_client.py \
  --task-id jiazhuang_home_llm_001 \
  --input-object-key kit/full/se_extend/home-keywords/20260722/ \
  --output-object-key kit/home/jiazhuang_home_llm_001/ \
  --version c \
  --interval 5
```

客户端当前支持参数：

```text
--url
--task-id
--task-type
--input-object-key
--output-object-key
--version
--scene
--bos-ak
--bos-sk
--bos-bucket
--bos-host
--interval
```

已移除的旧参数：

```text
--limit
--detail
--prompt-path
--max-queries
--keywords-path
--model-path
```

## 工程侧调用示例

```python
from services.home_client import run_pipeline

payload = {
    "taskID": "home_task_001",
    "taskType": "se",
    "scene": "jiazhuang",
    "inputObjectKey": "kit/full/se_extend/home-keywords/20260722/",
    "outputObjectKey": "kit/home/home_task_001/",
    "version": "a",
}

result = run_pipeline(
    "http://gajl-sys-rpm124alh2md.gajl:8093",
    payload,
    interval=5,
)

if isinstance(result, tuple):
    code, msg = result
    print("task failed", code, msg)
else:
    print(result["output_bos_urls"])
```

也可以使用兼容旧命名的 Manager：

```python
from services.home_client import HomeIntentClassifyManagger

manager = HomeIntentClassifyManagger(url="http://gajl-sys-rpm124alh2md.gajl:8093")
result = manager.run_pipeline(
    task_id="home_task_001",
    input_object_key="kit/full/se_extend/home-keywords/20260722/",
    output_object_key="kit/home/home_task_001/",
    version="a",
)
```

## 注意事项

1. 服务端任务状态保存在进程内存中，服务重启后历史 `TASK_STORE` 不会保留。
2. 客户端成功时只返回业务结果 BOS URL，不返回 `summary.json` 和 `_SUCCESS`。
3. 客户端不再下载文件到本地，因此不会出现旧版 `tmp/<task_id>/` 本地缓存污染。
4. `version=a` 不走 LLM，也不使用 SQLite LLM cache。
5. `version=c` 使用 SQLite query cache；如果 prompt 策略发生重大变化，建议更换 `HOME_LLM_CACHE_DB_PATH` 或清空旧 cache。
6. `customer-insight-dev` 是私有 BOS bucket，调用方需要有可访问结果 URL 的权限。
7. 建议每次任务使用唯一 `taskID`，并让 `outputObjectKey` 与 `taskID` 对齐，便于排查和避免输出路径复用混淆。
