# Fanhua Intent Service All

本目录整理的是当前后端正在运行的汽车意图异步服务链路，当前线上对应：

```text
8091: bos_gateway_single_gpu:app
8092: intent_service_resident_gpu:app
```

两者运行目录均为：

```text
/ssd3/qianxiyu/project/intent_task
```

本目录用于提交和查看完整后端服务逻辑，并作为后续“按 scene/prompt_id 泛化 query 分类服务”的基础包。

## 当前运行状态

当前 8091 服务：

```text
uvicorn bos_gateway_single_gpu:app --host 0.0.0.0 --port 8091
```

当前 8092 服务：

```text
uvicorn intent_service_resident_gpu:app --host 0.0.0.0 --port 8092
```

8091 `/health` 当前关键信息：

```json
{
  "ok": true,
  "backends": {
    "car": ["http://127.0.0.1:8092"]
  },
  "car_backend_pool": {
    "all": ["http://127.0.0.1:8092"],
    "available_count": 1,
    "in_use": {
      "http://127.0.0.1:8092": 0
    }
  },
  "active_tasks": 0
}
```

8092 `/health` 当前关键信息：

```json
{
  "ok": true,
  "mode": "resident_single_gpu",
  "service": "car-resident-gpu4",
  "port": "8092",
  "gpu_id": "4",
  "model_loaded": true,
  "model": "/ssd3/qianxiyu/Qwen3-30B-A3B-Instruct-2507",
  "cache_enabled": true,
  "cache_path": "/ssd3/qianxiyu/project/intent_task/car_intent_query_cache.db",
  "cache_entries": 9957810
}
```

## 目录结构

```text
fanhua_service_all/
├── README.md
├── bos_gateway_single_gpu.py       # 8091 gateway，负责异步任务、BOS 输入下载、结果上传
├── intent_service_resident_gpu.py  # 8092 resident 后端，常驻加载 vLLM 模型
├── car_intent_core.py              # query 解析、prompt 构造、模型推理、结果解析
├── car_intent_cache.py             # query cache，支持 pickle/jsonl 和 SQLite
├── bos_manager.py                  # BOS 上传下载封装
├── car_intent_client_v2.py         # 客户端调用参考
├── baidubce/                       # 项目内置 BOS SDK 依赖
├── prompts/
│   └── car_v1.txt                  # 当前汽车 prompt 抽取版本，供泛化参考
├── cache/                          # 新服务默认 cache 目录，不包含线上大 cache 数据
├── logs/                           # 启动日志目录
├── start_resident_8092.sh          # 启动 8092 resident 后端
└── start_gateway_8091.sh           # 启动 8091 gateway
```

说明：线上 `car_intent_query_cache.db` 当前约 1.8G，没有复制进本目录。需要复用线上 cache 时，通过环境变量 `CAR_INTENT_CACHE_DB_PATH` 指向原始 DB。

## 服务链路

```text
客户端
  ↓ POST /async_submit
8091 bos_gateway_single_gpu.py
  ↓ 下载输入 BOS 到 shared_dir
  ↓ 调用 8092 /car/infer_file_stream
8092 intent_service_resident_gpu.py
  ↓ 读取本地输入文件
  ↓ 按 query 查 cache
  ↓ cache miss 走常驻 vLLM 模型推理
  ↓ 写本地 output_*.json
8091 gateway
  ↓ 上传 output_*.json 和 meta.json 到 BOS
  ↓ /get/{task_id} 返回 output_bos_urls
客户端
  ↓ 下载 output_bos_urls 中的结果文件
  ↓ postprocess 按 mobile 聚合
```

## Gateway 接口

服务文件：

```text
bos_gateway_single_gpu.py
```

主要接口：

```text
GET  /health
POST /async_submit
GET  /get/{task_id}
POST /cancel/{task_id}
```

提交任务示例：

```json
{
  "industry": "car",
  "input_bos_config": {
    "host": "bj.bcebos.com",
    "bucket": "acg-algo",
    "key": "user/tangxin/tmp/car_test.csv"
  }
}
```

也支持直接传 `input_url`：

```json
{
  "industry": "car",
  "input_url": "https://bj.bcebos.com/acg-algo/user/tangxin/tmp/car_test.csv"
}
```

任务完成时 `/get/{task_id}` 返回：

```json
{
  "task_id": "...",
  "status": "done",
  "backend_base": "http://127.0.0.1:8092",
  "output_bos_urls": [
    ".../meta.json",
    ".../output_xxx.json"
  ],
  "meta_bos_url": ".../meta.json",
  "time_cost_sec": 12.34,
  "message": "任务完成"
}
```

## Resident 后端接口

服务文件：

```text
intent_service_resident_gpu.py
```

主要接口：

```text
GET  /health
POST /car/infer_file
POST /car/infer_file_stream
```

8091 gateway 当前调用的是 streaming 接口：

```text
POST /car/infer_file_stream
```

请求体核心字段：

```json
{
  "input_paths": ["/local/input/file.csv"],
  "task_id": "...",
  "batch_size": 512,
  "max_seq_len": 8192,
  "max_tokens": 128,
  "temperature": 0.0,
  "top_p": 1.0
}
```

后端返回本地结果文件路径，gateway 再负责上传到 BOS。

## 输入格式

当前汽车服务已支持较泛化的 query 输入，核心必需字段是 `query`。

CSV 最小格式：

```csv
query,mobile,day,brand
宝马5系多少钱,13800000000,20260301,宝马
装修报价,13800000000,20260301,UNKNOWN
```

JSON list 最小格式：

```json
[
  {
    "mobile": "13800000000",
    "query": "宝马5系多少钱",
    "day": 20260301
  },
  {
    "mobile": "13800000001",
    "query": "装修报价",
    "day": 20260301
  }
]
```

说明：当前代码内部仍保留 `brand/day/mobile` 兼容字段，但 list/CSV 输入里 `brand/day` 有默认值。后续泛化时可以继续向“只要求 query，其余字段透传”的方向收敛。

## 输出格式

resident 后端输出 `output_*.json`，query 粒度明细示例：

```json
[
  {
    "mobile": "13800000000",
    "query": "宝马5系多少钱",
    "result": {
      "购买意向": "高购买意向",
      "判断理由": "询问价格"
    },
    "brand": "宝马"
  }
]
```

客户端 `car_intent_client_v2.py` 会下载结果文件，并按 `mobile` 聚合：

```python
[
    {
        "mobile": "13800000000",
        "querys": ["宝马5系多少钱", "奔驰E级优惠"],
        "high_num": 2,
        "low_num": 0,
        "buy_num": 0
    }
]
```

## Cache 逻辑

当前 cache 文件：

```text
/ssd3/qianxiyu/project/intent_task/car_intent_query_cache.db
```

当前 8092 `/health` 显示：

```text
cache_enabled=true
cache_entries=9957810
```

当前 cache key 主要是归一化后的 query：

```python
normalize_cache_query(query)
```

对于后续泛化服务，建议 cache key 必须升级为：

```text
model_id + prompt_id + query
```

否则同一个 query 在不同 prompt 下会误命中旧结果。例如：

```text
cache/qwen3_30b/car_v1/{query_hash}.json
cache/qwen3_30b/jiazhuang_v1/{query_hash}.json
```

或者 SQLite 表增加字段：

```text
model_id
prompt_id
query
value
updated_at
PRIMARY KEY(model_id, prompt_id, query)
```

## Prompt 泛化建议

当前汽车 prompt 已抽取到：

```text
prompts/car_v1.txt
```

后续可以新增：

```text
prompts/jiazhuang_v1.txt
prompts/edu_v1.txt
prompts/finance_v1.txt
```

推荐请求参数加入：

```json
{
  "scene": "jiazhuang",
  "prompt_id": "jiazhuang_v1",
  "model_id": "qwen3_30b"
}
```

服务内部根据 `prompt_id` 选择 prompt 文件，根据 `model_id + prompt_id + query` 查 cache。

## 启动方式

启动 8092 resident 后端：

```bash
cd /ssd3/qianxiyu/project/intent_task/fanhua_service_all
bash start_resident_8092.sh
```

启动 8091 gateway：

```bash
cd /ssd3/qianxiyu/project/intent_task/fanhua_service_all
bash start_gateway_8091.sh
```

如果要复用当前线上 cache：

```bash
export CAR_INTENT_CACHE_DB_PATH=/ssd3/qianxiyu/project/intent_task/car_intent_query_cache.db
export CAR_INTENT_CACHE_PATH=/ssd3/qianxiyu/project/intent_task/car_intent_query_cache.pkl
bash start_resident_8092.sh
```

注意：8092 启动会加载大模型 `/ssd3/qianxiyu/Qwen3-30B-A3B-Instruct-2507`，需要 GPU 4 可用。

## 客户端测试

```bash
cd /ssd3/qianxiyu/project/intent_task/fanhua_service_all
python3 car_intent_client_v2.py \
  --mode url \
  --input "https://bj.bcebos.com/acg-algo/user/tangxin/tmp/car_test.csv"
```

或者 BOS 模式：

```bash
cd /ssd3/qianxiyu/project/intent_task/fanhua_service_all
python3 car_intent_client_v2.py \
  --mode bos \
  --bucket acg-algo \
  --host bj.bcebos.com \
  --key user/tangxin/tmp/car_test.csv
```

默认客户端地址：

```text
http://gajl-sys-rpm124alh2md.gajl:8002
```

如果要调用 8091：

```bash
export GATEWAY_URL=http://127.0.0.1:8091
python3 car_intent_client_v2.py --mode bos --bucket acg-algo --key user/tangxin/tmp/car_test.csv
```

## 后续泛化落地建议

建议在当前服务基础上演进，而不是一次性重写：

```text
1. 保留 gateway / resident / BOS 输入输出 / 异步任务框架
2. 把 build_prompt(query) 改为按 prompt_id 读取 prompts/{prompt_id}.txt
3. 把 cache key 从 query 升级为 model_id + prompt_id + query
4. 输入格式收敛为 query 必填，其余字段透传
5. 输出保持 query 粒度结果，业务聚合放到各 scene 客户端或后处理层
6. car / jiazhuang 使用同一个底层模型，通过不同 prompt_id 做分类
```

这样可以实现：同一个底层 Qwen 模型，按不同 `prompt_id` 支持汽车、家装等不同场景，同时 cache 不串版本。
