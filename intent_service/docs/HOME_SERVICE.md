# 家装与共享意图服务

家装能力已经合并到 `intent_service`，不再使用独立的 `backend_export` 目录。共享后端可按 `prompt_id` 处理汽车和家装任务。

## 代码位置

```text
app/
├── core/
│   ├── car/                       # 汽车推理核心
│   └── home/inference.py          # 共享常驻模型和家装推理
├── pipelines/home.py              # 家装输入、清洗、缓存、输出与上传
├── services/home/api.py           # 异步任务 API
├── gateway/shared.py              # 汽车/家装共享网关
└── utils/home_bos.py              # 家装 BOS 读写
```

## 启动共享后端

配置输入、输出专用 BOS 凭证和模型目录：

```bash
export HOME_MODEL_PATH=/data/models/Qwen3-30B-A3B-Instruct-2507
export HOME_BOS_INPUT_AK='input-ak'
export HOME_BOS_INPUT_SK='input-sk'
export HOME_BOS_INPUT_HOST=bj.bcebos.com
export HOME_BOS_INPUT_BUCKET=input-bucket
export HOME_BOS_OUTPUT_AK='output-ak'
export HOME_BOS_OUTPUT_SK='output-sk'
export HOME_BOS_OUTPUT_HOST=bj.bcebos.com
export HOME_BOS_OUTPUT_BUCKET=output-bucket

bash scripts/start_home_service.sh 0 8000
```

后端默认只监听 `127.0.0.1`。健康检查：

```bash
curl -fsS http://127.0.0.1:8000/health
```

## 启动共享网关

另一个终端中执行：

```bash
export HOME_BOS_INPUT_AK='input-ak'
export HOME_BOS_INPUT_SK='input-sk'
export HOME_BOS_INPUT_BUCKET=input-bucket
export HOME_BOS_OUTPUT_AK='output-ak'
export HOME_BOS_OUTPUT_SK='output-sk'
export HOME_BOS_OUTPUT_BUCKET=output-bucket

bash scripts/start_shared_gateway.sh 8001 http://127.0.0.1:8000
```

共享网关会把汽车和家装任务转发到共享后端。输入凭证不会用于输出上传。

## 请求示例

家装任务：

```bash
curl -fsS -X POST http://127.0.0.1:8001/async_submit \
  -H 'Content-Type: application/json' \
  -d '{
    "industry": "jiazhuang",
    "prompt_id": "jiazhuang_v1",
    "body": {
      "taskType": "se",
      "inputObjectKey": "path/to/input"
    }
  }'
```

汽车任务使用 `industry: "car"`、`prompt_id: "car_v1"`。提交成功后使用返回的 `task_id` 查询：

```bash
curl -fsS http://127.0.0.1:8001/get/<task_id>
```

## 注意事项

- 模型权重不包含在代码包中。
- 输入和输出 BOS 凭证必须分别配置。
- 任务状态保存在内存，服务重启后会丢失。
- 正式发布前必须在 Linux GPU 机器完成模型加载和端到端 BOS 测试。
