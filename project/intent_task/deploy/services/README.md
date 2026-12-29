# Home Intent Resident Service

本文档说明家装意图常驻服务的部署方式、请求协议、query 粒度 LLM 打标、SQLite cache、BOS 输出和客户端接入方式。

## 1. 服务架构

家装服务采用与汽车服务一致的 Gateway + Resident Backend 两层结构：

```text
home_client.py
    |
    | POST /async_submit
    v
8002 unified gateway
    |
    | prompt_id 路由和任务租约
    v
8096 shared resident backend
    |
    | startup 阶段加载一次模型
    v
GPU 6 单一 Qwen3-30B-A3B-Instruct-2507
```

当前服务职责：

```text
8002 unified gateway
- 同时承接汽车旧客户端和家装客户端
- 维护 gateway 侧任务状态
- 缺省或空 prompt_id 路由到 car_v1
- prompt_id=jiazhuang_v1 路由到家装
- 透传 output_bos_urls、summary_bos_url、done_bos_url
- 支持任务取消

8096 shared resident backend
- 启动时只加载一份模型到 GPU 6
- 兼容汽车旧客户端的 input_url/input_bos_config 请求
- 按 prompt_id 路由汽车和家装 prompt
- prompt_id 为空时默认汽车，保证汽车旧业务不改请求
- 按 prompt_id 使用独立 SQLite cache
- 上传对应场景的结果到 BOS
```

8093/8094 仅保留为旧家装链路的回滚通道。共享切换后不要再次启动 8094，
否则可能在 GPU 6 上加载第二份模型。

模型不会在每个任务中重新执行 `LLM(...)`。服务启动时加载全局 resident model，后续任务复用同一个模型实例。

## 2. 核心文件

```text
services/
├── home_gateway.py               # 旧家装网关，默认 8093
├── home_service.py               # resident 后端实现，正式实例为 8096
├── home_pipeline.py              # 家装 query 打标 pipeline
├── home_client.py                # 提交任务、轮询、返回 BOS URL
├── home_bos.py                   # BOS 访问封装
├── home_uvicorn_log_config.json  # 带时间戳的日志配置
├── start_home_gateway.sh         # 旧 8093 gateway
├── start_home_backend_service.sh # 旧 8094 回滚服务
└── ../start_shared_intent_backend.sh # 正式 8096 shared backend
```

模型推理核心：

```text
/ssd3/qianxiyu/project/intent_task/deploy/llm_utils_keyword_home.py
```

交付给客户端服务方的客户端文件：

```text
/ssd3/qianxiyu/project/intent_task/deploy/jiazhuang_service/services/home_client.py
```

## 3. 启动服务

```bash
cd /ssd3/qianxiyu/project/intent_task/deploy

# 配置输入、输出 BOS 账号。输入和输出可以是不同账号。
export HOME_BOS_INPUT_AK=...
export HOME_BOS_INPUT_SK=...
export HOME_BOS_INPUT_BUCKET=customer-insight-dev
export HOME_BOS_OUTPUT_AK=...
export HOME_BOS_OUTPUT_SK=...
export HOME_BOS_OUTPUT_BUCKET=acg-algo-public

# 启动唯一的 GPU6 resident backend。模型加载完成后 8096 才会健康。
bash start_shared_intent_backend.sh

# 启动统一网关（如果 8002 尚未运行）。
SHARED_INTENT_BACKEND=http://127.0.0.1:8096 \
SHARED_INTENT_BACKEND_ENABLED=1 \
/ssd3/qianxiyu/miniforge3/envs/vllm/bin/python -m uvicorn bos_gateway:app \
  --host 0.0.0.0 --port 8002
```

默认端口：

```text
8002  统一 gateway，对外入口
8096  shared resident backend，只监听本机
8093/8094 旧家装回滚链路，不与 8096 同时作为正式服务
GPU6  家装模型所在 GPU
```

默认环境配置：

```text
HOME_SERVICE_PORT=8096
HOME_SERVICE_GPU_ID=6
SHARED_INTENT_BACKEND=http://127.0.0.1:8096
SHARED_INTENT_BACKEND_ENABLED=1
HOME_MODEL_PATH=/ssd3/qianxiyu/Qwen3-30B-A3B-Instruct-2507
HOME_LLM_MAX_MODEL_LEN=4096
HOME_LLM_GPU_MEMORY_UTILIZATION=0.75
HOME_LLM_MAX_NUM_SEQS=16
HOME_BOS_INPUT_BUCKET=customer-insight-dev
HOME_BOS_OUTPUT_BUCKET=acg-algo-public
```

健康检查：

```bash
curl http://127.0.0.1:8096/health
curl http://127.0.0.1:8002/health
```

8096 模型加载完成后，健康返回中应包含：

```json
{
  "resident_model": {
    "model_loaded": true,
    "model_config": {
      "model": "/ssd3/qianxiyu/Qwen3-30B-A3B-Instruct-2507"
    }
  }
}
```

日志和 pid：

```text
/ssd3/qianxiyu/project/intent_task/shared_intent_backend_8096.log
/ssd3/qianxiyu/project/intent_task/deploy/log/shared-intent-gpu6_port8096.pid
```

查看日志：

```bash
tail -f /ssd3/qianxiyu/project/intent_task/shared_intent_backend_8096.log
```

## 4. 对外接口

8002 unified gateway 提供：

```text
GET  /health
POST /async_submit
GET  /get/{task_id}
POST /cancel/{task_id}
```

默认对外地址：

```text
http://gajl-sys-rpm124alh2md.gajl:8002
```

## 5. 请求协议

`POST /async_submit` 示例：

```json
{
  "taskID": "home_task_001",
  "taskType": "se",
  "scene": "jiazhuang",
  "prompt_id": "jiazhuang_v1",
  "inputObjectKey": "kit/full/se_extend/home-keywords/20260804/",
  "outputObjectKey": "kit/home/home_task_001/"
}
```

字段说明：

```text
taskID           异步任务 ID，建议每次使用唯一值
taskType         任务类型，当前使用 se
scene            场景标识，可选；已知 prompt_id 会优先决定场景
prompt_id        prompt 路由；为空默认 car_v1，家装使用 jiazhuang_v1
inputObjectKey   BOS 输入 object key 前缀
outputObjectKey  BOS 输出 object key 前缀，建议包含 taskID
```

汽车旧客户端也可以直接请求。它不传 prompt_id 时默认使用汽车 prompt；家装请求必须显式传 prompt_id=jiazhuang_v1。

当前客户端不需要传：

```text
version          已移除，服务固定走 LLM query 打标
prompt           不由客户端传入
promptPath       不由客户端传入
modelPath        不由客户端传入
keywordsPath     不由客户端传入
```

## 6. Scene、Prompt 与 Cache

服务端根据场景统一选择提示词和 cache：

```text
scene
  -> promptID
  -> prompt 文件或内置 prompt
  -> promptID 对应 SQLite DB
  -> query cache
  -> LLM query 打标
```

默认家装映射：

```text
jiazhuang -> jiazhuang_v1 -> home_llm_jiazhuang_v1.db
```

可以通过环境变量增加场景映射：

```bash
export HOME_SCENE_PROMPT_IDS='{"jiazhuang":"jiazhuang_v1","car":"car_v1"}'
export HOME_PROMPT_ROOT=/ssd3/qianxiyu/project/intent_task/deploy/prompts
```

默认 cache：

```text
/ssd3/qianxiyu/project/intent_task/deploy/services/runtime/home_llm_query_cache.db
```

非默认 promptID 使用独立 SQLite：

```text
${HOME_LLM_CACHE_DB_DIR}/home_llm_<promptID>.db
```

SQLite 表：

```sql
CREATE TABLE IF NOT EXISTS query_cache(
  query TEXT PRIMARY KEY,
  value TEXT NOT NULL,
  updated_at REAL
);
```

cache 行为：

```text
命中 query  -> 直接复用历史 prediction，不调用 LLM
未命中 query -> 送入常驻模型，结果写回对应 SQLite
```

相关配置：

```text
HOME_LLM_CACHE_ENABLED=1
HOME_LLM_CACHE_DB_PATH=/ssd3/qianxiyu/project/intent_task/deploy/services/runtime/home_llm_query_cache.db
HOME_LLM_CACHE_DB_DIR=/ssd3/qianxiyu/project/intent_task/deploy/services/runtime
HOME_LLM_CACHE_SQLITE_TIMEOUT=30
HOME_LLM_CACHE_SQLITE_IN_CHUNK=900
```

cache 的 `db`、`-wal`、`-shm` 文件需要保持服务账号和组可写。

## 7. Pipeline 处理逻辑

当前 pipeline 只做 query 粒度 LLM 打标：

```text
1. 接收 taskID、scene 和 BOS 输入路径
2. 下载输入 BOS 文件到 runtime 工作目录
3. 清洗和去重 query
4. 查询 scene 对应 promptID 的 SQLite cache
5. cache 命中 query 直接复用 prediction
6. cache miss query 调用 GPU6 常驻模型
7. 将新 prediction 写回 SQLite
8. 发布 query 粒度 JSON
9. 上传 JSON、summary.json 和 _SUCCESS 到 BOS
```

当前不执行：

```text
- 关键词直出
- 用户标识命中和回表
- 用户粒度聚合
- 用户粒度 CSV 输出
```

## 8. BOS 输出格式

默认请求：

```text
outputObjectKey=kit/home/home_task_001/
```

业务结果文件：

```text
kit/home/home_task_001/output/query_intent_labels_YYYYMMDD.json
```

最终 URL 是具体文件 URL，不是目录 URL，并且路径中包含 taskID：

```text
https://{bos_host}/{bucket}/kit/home/home_task_001/output/query_intent_labels_YYYYMMDD.json
```

query 结果文件是 UTF-8 JSON 数组：

```json
[
  {
    "query": "装修公司哪家好",
    "query_type": "se",
    "prediction": {
      "raw_output": "{\"decoration_stage\":\"装修启动\",\"decoration_direction\":\"综合装修\",\"reason\":\"用户明确搜索装修公司。\"}",
      "decoration_stage": "装修启动",
      "decoration_direction": "综合装修",
      "reason": "用户明确搜索装修公司。"
    }
  }
]
```

字段说明：

```text
query                 原始 query
query_type            query 类型
prediction             LLM 打标结果
prediction.raw_output 模型原始 JSON 文本
decoration_stage      装修阶段
decoration_direction  装修方向
reason                LLM 判断原因
```

服务端还会上传：

```text
kit/home/home_task_001/output/summary.json
kit/home/home_task_001/_SUCCESS
```

`summary.json` 用于排查，`_SUCCESS` 用于标记任务完成。客户端不会把这两个辅助文件放进最终业务 URL 列表。

## 9. 任务状态和返回

提交任务：

```text
POST /async_submit
```

轮询任务：

```text
GET /get/{task_id}
```

状态流转：

```text
pending -> processing -> done
pending -> processing -> failed
pending/processing -> canceled
```

完成返回示例：

```json
{
  "task_id": "home_task_001",
  "status": "done",
  "output_bos_urls": [
    "https://bj.bcebos.com/customer-insight-dev/kit/home/home_task_001/output/query_intent_labels_20260804.json"
  ],
  "summary_bos_url": "https://bj.bcebos.com/customer-insight-dev/kit/home/home_task_001/output/summary.json",
  "done_bos_url": "https://bj.bcebos.com/customer-insight-dev/kit/home/home_task_001/_SUCCESS",
  "message": "task done"
}
```

失败返回示例：

```json
{
  "task_id": "home_task_001",
  "status": "failed",
  "error": "...",
  "error_detail": "...",
  "message": "task failed"
}
```

## 10. 客户端接入

交付客户端：

```text
/ssd3/qianxiyu/project/intent_task/deploy/jiazhuang_service/services/home_client.py
```

客户端只负责：

```text
1. POST /async_submit
2. 轮询 GET /get/{task_id}
3. 等待 status=done
4. 过滤 summary.json 和 _SUCCESS
5. 返回 output_bos_urls
```

客户端不下载 BOS 结果、不解析本地结果、不维护本地 LLM cache。

命令行调用：

```bash
cd /ssd3/qianxiyu/project/intent_task/deploy/jiazhuang_service

/ssd3/qianxiyu/miniforge3/envs/vllm/bin/python services/home_client.py \
  --url http://gajl-sys-rpm124alh2md.gajl:8002 \
  --task-id home_task_001 \
  --task-type se \
  --scene jiazhuang \
  --input-object-key kit/full/se_extend/home-keywords/20260804/ \
  --output-object-key kit/home/home_task_001/ \
  --interval 5
```

工程调用：

```python
from services.home_client import run_pipeline

payload = {
    "taskID": "home_task_001",
    "taskType": "se",
    "scene": "jiazhuang",
    "inputObjectKey": "kit/full/se_extend/home-keywords/20260804/",
    "outputObjectKey": "kit/home/home_task_001/",
}

result = run_pipeline(
    "http://gajl-sys-rpm124alh2md.gajl:8002",
    payload,
    interval=5,
)

if isinstance(result, tuple):
    code, message = result
    print(code, message)
else:
    print(result["output_bos_urls"])
```

当前客户端参数：

```text
--url
--task-id
--task-type
--scene
--input-object-key
--output-object-key
--bos-ak
--bos-sk
--bos-bucket
--bos-host
--interval
```

## 11. 注意事项

1. `taskID` 建议每次唯一，并与 `outputObjectKey` 对齐。
2. 家装服务当前固定走 LLM query 打标，不再支持关键词直出版本。
3. 8096 必须使用 GPU 6，且模型加载完成后才算 backend ready。
4. 8002 是统一对外入口，客户端不要直接调用 8096。
5. 服务状态保存在进程内存中，服务重启后历史任务状态不会保留。
6. 私有 BOS bucket 需要调用方具备相应读写权限。
7. 如果 prompt 策略变更，应切换 promptID 或对应 SQLite cache，避免新旧标签混用。
