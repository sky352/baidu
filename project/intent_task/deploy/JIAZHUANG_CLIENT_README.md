# 家装意图客户端接入说明

本文档用于将家装意图客户端交接给客户端业务方。

## 1. 交付文件

交付以下客户端文件：

```text
/home/qianxiyu/project/intent_task/deploy/jiazhuang_client.py
```

实际运行路径为：

```text
/ssd3/qianxiyu/project/intent_task/deploy/jiazhuang_client.py
```

客户端方将 `jiazhuang_client.py` 复制到自己的 Python 项目中即可。

安装依赖：

```bash
pip install requests
```

## 2. 服务地址和架构

家装客户端请求统一网关：

```text
http://gajl-sys-rpm124alh2md.gajl:8002
```

客户端不要直接请求 `8096`。

当前链路：

```text
jiazhuang_client.py
        |
        | POST /async_submit
        v
8002 统一网关
        |
        | prompt_id=jiazhuang_v1
        v
8096 shared resident backend
        |
        v
GPU6 上的常驻大模型
Qwen3-30B-A3B-Instruct-2507
```

汽车和家装共用 `8096` 的同一份 resident 模型：

```text
汽车：prompt_id=car_v1
家装：prompt_id=jiazhuang_v1
```

## 3. 最简单的 Python 调用

将 `jiazhuang_client.py` 和业务代码放在同一个目录：

```text
client_project/
├── jiazhuang_client.py
└── request_home.py
```

在 `request_home.py` 中：

```python
from jiazhuang_client import IntentClassifyManagger


client = IntentClassifyManagger()

result = client.run_pipeline(
    "home_request_001",
    "jiazhuang",
    "https://bj.bcebos.com/customer-insight-dev/input/home_data.csv",
)

if isinstance(result, tuple):
    code, message = result
    print("家装请求失败：", code, message)
else:
    print("家装请求成功：")
    print(result)
```

客户端方只需要替换：

```text
home_request_001
输入文件 URL
```

家装客户端内部已经固定：

```text
网关地址：8002
scene：jiazhuang
prompt_id：jiazhuang_v1
```

客户端方不需要自己拼 HTTP 请求，也不需要自己写任务轮询。

## 4. 参数说明

客户端调用方式与汽车客户端保持一致：

```python
client.run_pipeline(
    log_id,
    scene,
    url,
    input_bos_config=None,
)
```

参数含义：

```text
log_id：
    客户端自己的请求编号或日志编号。
    只用于日志和本地临时目录，不是服务端 task_id。

scene：
    家装场景固定传 "jiazhuang"。

url：
    输入文件的 HTTP/HTTPS 地址。

input_bos_config：
    可选。只有输入文件是私有 BOS，或需要指定其他 BOS 账号时才传。
```

`log_id` 不要求固定写成 `home_request_001`，可以使用业务方自己的请求号：

```python
result = client.run_pipeline(
    request_id,
    "jiazhuang",
    input_file_url,
)
```

## 5. task_id 查询逻辑

客户端传入的 `log_id` 和服务端的 `task_id` 是两个不同的编号。

```text
log_id：
    客户端生成，用于日志和本地目录。

task_id：
    8002 提交任务后自动生成并返回。
    用于查询服务端任务状态。
```

内部流程：

```text
客户端调用 run_pipeline(log_id, ...)
        |
        | POST /async_submit
        v
8002 返回 task_id
        |
        | GET /get/{task_id}
        v
客户端自动轮询 pending/processing/done
```

客户端方不需要根据 `log_id` 自己拼接查询地址。

## 6. 输入文件是公开 BOS 地址

如果输入文件是客户端和服务端都可以直接访问的公开地址，直接传 URL：

```python
input_file_url = (
    "https://bj.bcebos.com/"
    "customer-insight-dev/input/home_data.csv"
)

result = client.run_pipeline(
    "home_request_001",
    "jiazhuang",
    input_file_url,
)
```

BOS bucket 不要求必须是 `acg-algo`。例如：

```text
customer-insight-dev
acg-algo
acg-algo-public
```

只要 URL 可以访问，或者服务端具备读取权限即可。

地址格式使用：

```text
https://bj.bcebos.com/{bucket}/{object_key}
```

不要传：

```text
bos://{bucket}/{object_key}
```

## 7. 输入文件是私有 BOS 文件

如果输入文件是私有 BOS 文件，传入能够读取该文件的 BOS 配置：

```python
input_bos_config = {
    "ak": "读取输入文件的 AK",
    "sk": "读取输入文件的 SK",
    "host": "bj.bcebos.com",
    "bucket": "customer-insight-dev",
    "key": "input/home_data.csv",
}

result = client.run_pipeline(
    "home_request_001",
    "jiazhuang",
    "https://bj.bcebos.com/customer-insight-dev/input/home_data.csv",
    input_bos_config=input_bos_config,
)
```

其中：

```text
ak/sk：
    必须具备输入文件读取权限。

bucket：
    输入文件所在 bucket。

key：
    输入文件在 bucket 中的 object key。
```

生产环境不要把 AK/SK 硬编码在业务代码中，建议从环境变量或配置中心读取。

输出 BOS 配置不需要客户端传，服务端会统一上传处理结果。

## 8. 返回结果

客户端文件会自动：

```text
1. 提交家装任务
2. 获取服务端 task_id
3. 轮询任务状态
4. 获取业务结果 BOS URL
5. 下载并解析 JSON
6. 返回家装结果
```

成功返回的是家装结果列表：

```json
[
  {
    "query": "我想装修新房并了解设计报价",
    "query_type": "se",
    "prediction": {
      "decoration_stage": "装修启动",
      "decoration_direction": "综合装修",
      "reason": "用户明确表达装修需求。"
    }
  }
]
```

家装业务方读取：

```text
prediction.decoration_stage
prediction.decoration_direction
prediction.reason
```

不要使用汽车结果字段：

```text
result.购买意向
result.判断理由
```

## 9. 命令行测试

客户端文件也支持命令行测试：

```bash
python jiazhuang_client.py \
  --mode url \
  --input https://bj.bcebos.com/customer-insight-dev/input/home_data.csv
```

私有 BOS 输入：

```bash
python jiazhuang_client.py \
  --mode bos \
  --input https://bj.bcebos.com/customer-insight-dev/input/home_data.csv \
  --ak "读取输入文件的AK" \
  --sk "读取输入文件的SK" \
  --bucket customer-insight-dev \
  --key input/home_data.csv
```

命令行测试使用固定的测试 `log_id=jiazhuang_test`，正式业务接入建议使用 Python 调用方式，并传入业务方自己的请求编号。

## 10. 汽车业务兼容性

汽车客户端仍然使用原来的调用方式：

```python
car_client.run_pipeline(
    log_id,
    "car",
    input_file_url,
)
```

汽车请求不传 `prompt_id` 时，8002 默认使用：

```text
prompt_id=car_v1
```

家装客户端内部固定使用：

```text
prompt_id=jiazhuang_v1
```

因此：

```text
汽车：
    8002 -> car_v1 -> 8096 -> 汽车结果格式

家装：
    8002 -> jiazhuang_v1 -> 8096 -> 家装结果格式
```

汽车原客户端不需要因为家装接入而修改。

## 11. 后端服务代码逻辑

后端服务正式实例：

```text
文件：/home/qianxiyu/project/intent_task/deploy/services/home_service.py
地址：http://127.0.0.1:8096
GPU：6
模型：/ssd3/qianxiyu/Qwen3-30B-A3B-Instruct-2507
```

后端服务启动时加载一次 resident 模型：

```text
服务启动
    -> load_resident_model()
    -> GPU6 加载 Qwen3-30B-A3B-Instruct-2507
    -> model_loaded=true
    -> 等待任务
```

后续任务不会重复执行模型加载，而是复用已经加载的模型实例。

后端核心文件：

```text
home_service.py
    FastAPI 服务入口、任务状态、提交和查询接口

home_pipeline.py
    输入处理、prompt 路由、结果生成、BOS 上传

llm_utils_keyword_home.py
    resident 模型推理和汽车/家装 prompt 构造

home_bos.py
    BOS 输入下载和结果上传
```

### 11.1 后端接收任务

8096 接收统一的异步任务请求：

```text
POST /async_submit
```

服务端首先处理以下字段：

```text
taskID/task_id
taskType
scene
industry
prompt_id/promptID
input_url
inputObjectKey
input_bos_config
input_local_path
outputObjectKey
```

如果请求没有传 `taskID`，8096 会自动生成一个服务端任务 ID：

```python
task_id = req.taskID or req.task_id or uuid.uuid4().hex
```

这个服务端生成的 `task_id` 会在提交响应中返回给网关，网关再返回给客户端。

### 11.2 后端统一 prompt

后端会将两种字段统一为同一个内部字段：

```python
payload["prompt_id"] = resolve_prompt_id(payload)
payload["promptID"] = payload["prompt_id"]
```

路由规则：

```text
prompt_id 缺失或为空
    -> car_v1
    -> 汽车 prompt

prompt_id=car 或 car_v1
    -> 汽车 prompt

prompt_id=jiazhuang 或 jiazhuang_v1
    -> 家装 prompt
```

这保证了汽车旧客户端不传 `prompt_id` 时仍然使用汽车 prompt。

### 11.3 后端执行汽车任务

汽车任务进入：

```python
_run_car_pipeline(...)
```

处理流程：

```text
下载或读取输入文件
    -> 读取 mobile、query、day 等字段
    -> 提取 query
    -> 使用 car_v1 汽车 prompt
    -> 调用共享 resident 模型
    -> 生成汽车结果
    -> 上传汽车结果和 summary
```

汽车业务结果格式：

```json
[
  {
    "mobile": "car-001",
    "query": "新能源SUV价格",
    "result": {
      "购买意向": "高购买意向",
      "判断理由": "..."
    }
  }
]
```

### 11.4 后端执行家装任务

家装任务进入 `run_home_pipeline()` 的家装分支：

```text
读取输入文件
    -> 清洗和筛选 query
    -> 生成家装候选 query
    -> 使用 jiazhuang_v1 家装 prompt
    -> 查询家装 prompt 对应的 cache
    -> 调用共享 resident 模型
    -> 生成家装标签
    -> 上传 query_intent_labels.json、summary.json、_SUCCESS
```

家装业务结果格式：

```json
[
  {
    "query": "我想装修新房",
    "query_type": "se",
    "prediction": {
      "decoration_stage": "装修启动",
      "decoration_direction": "综合装修",
      "reason": "用户明确表达装修需求。"
    }
  }
]
```

汽车和家装虽然使用同一个模型实例，但使用不同 prompt 和不同结果封装，不会把家装结果转换成汽车字段。

### 11.5 后端输入和输出 BOS

后端将输入 BOS 和输出 BOS 分开配置：

```text
输入：
    HOME_BOS_INPUT_AK
    HOME_BOS_INPUT_SK
    HOME_BOS_INPUT_HOST
    HOME_BOS_INPUT_BUCKET

输出：
    HOME_BOS_OUTPUT_AK
    HOME_BOS_OUTPUT_SK
    HOME_BOS_OUTPUT_HOST
    HOME_BOS_OUTPUT_BUCKET
```

当前正式服务使用：

```text
输入 bucket：customer-insight-dev
输出 bucket：acg-algo-public
```

输入文件是公开 HTTP/HTTPS 地址时，后端直接下载。

输入文件是私有 BOS 文件时，客户端通过 `input_bos_config` 提供读取配置。输出 BOS 配置由服务端统一处理，客户端不需要传。

### 11.6 后端任务状态

8096 在内存中保存任务状态：

```text
pending
    -> processing
    -> done
```

失败或取消时：

```text
pending/processing -> failed
pending/processing -> canceled
```

查询接口：

```text
GET /get/{task_id}
```

完成时返回：

```json
{
  "task_id": "服务端任务ID",
  "status": "done",
  "output_bos_urls": [
    "业务结果文件地址",
    "summary.json地址"
  ],
  "summary_bos_url": "summary.json地址",
  "done_bos_url": "_SUCCESS地址"
}
```

## 12. 8002 统一网关代码逻辑

统一网关代码：

```text
/home/qianxiyu/project/intent_task/bos_gateway.py
```

正式地址：

```text
http://gajl-sys-rpm124alh2md.gajl:8002
```

网关的职责是：

```text
1. 接收汽车和家装客户端请求
2. 根据 prompt_id 判断业务场景
3. 为空 prompt_id 默认按汽车处理
4. 根据共享开关选择后端
5. 将请求转换为 8096 能识别的统一格式
6. 代替客户端轮询 8096
7. 将最终结果返回给客户端
```

### 12.1 网关识别 prompt_id

网关会按以下顺序读取 prompt：

```text
GatewayReq.prompt_id
GatewayReq.promptID
body.prompt_id
body.promptID
```

代码逻辑等价于：

```python
prompt_id = (
    req.prompt_id
    or req.promptID
    or body.get("prompt_id")
    or body.get("promptID")
    or ""
).strip()
```

判断家装：

```text
prompt_id=jiazhuang
prompt_id=jiazhuang_v1
prompt_id 以 jiazhuang_ 开头
    -> 家装
```

其他情况中，如果 `prompt_id` 为空：

```text
默认补为 car_v1
```

### 12.2 网关选择后端

共享开关：

```text
SHARED_INTENT_BACKEND=http://127.0.0.1:8096
SHARED_INTENT_BACKEND_ENABLED=true
```

共享开关打开时：

```text
汽车 -> 8096
家装 -> 8096
```

共享开关关闭时：

```text
汽车 -> 原汽车服务 8012
家装 -> 旧家装链路 8093/8094
```

当前正式运行配置是共享开关打开：

```text
汽车旧客户端 -> 8002 -> 8096
家装客户端   -> 8002 -> 8096
```

### 12.3 网关转换请求

网关将汽车或家装请求转换成统一的 8096 请求：

```json
{
  "taskID": "网关生成的task_id",
  "industry": "car 或 jiazhuang",
  "scene": "car 或 jiazhuang",
  "prompt_id": "car_v1 或 jiazhuang_v1",
  "promptID": "car_v1 或 jiazhuang_v1",
  "taskType": "se",
  "input_url": "输入文件地址",
  "input_bos_config": {},
  "runLLM": true
}
```

汽车旧客户端的请求：

```json
{
  "industry": "car",
  "input_url": "..."
}
```

经过网关后会补成：

```json
{
  "taskID": "网关生成",
  "industry": "car",
  "scene": "car",
  "prompt_id": "car_v1",
  "promptID": "car_v1",
  "input_url": "...",
  "runLLM": true
}
```

家装客户端的请求：

```json
{
  "industry": "jiazhuang",
  "scene": "jiazhuang",
  "prompt_id": "jiazhuang_v1",
  "input_url": "..."
}
```

经过网关后会补齐 `taskID`、`promptID`、`taskType` 和 `runLLM`，然后转发给 8096。

### 12.4 网关提交和轮询

客户端请求：

```text
POST 8002/async_submit
```

网关处理流程：

```text
接收客户端请求
    -> 生成 gateway task_id
    -> 写入网关 TASK_STORE
    -> 判断汽车/家装
    -> 判断是否使用共享后端
    -> POST 8096/async_submit
    -> 获得 backend_task_id
    -> 后台轮询 8096/get/{backend_task_id}
    -> 同步更新网关任务状态
    -> 返回客户端最终结果
```

网关内部会同时保存：

```text
gateway task_id：
    对外返回给客户端的服务端任务 ID

backend_task_id：
    8096 返回的后端任务 ID
```

正常情况下两者通常一致，但客户端不需要依赖这个实现细节，只使用网关返回的 `task_id` 查询。

### 12.5 网关返回结果

客户端查询：

```text
GET 8002/get/{task_id}
```

如果后端完成，网关返回：

```json
{
  "task_id": "网关任务ID",
  "status": "done",
  "output_bos_urls": [
    "业务结果文件地址",
    "summary.json地址"
  ],
  "message": "任务完成"
}
```

家装客户端会过滤辅助文件并下载业务结果。

汽车客户端保持原有兼容方式，继续读取汽车结果文件并按汽车格式解析。

### 12.6 任务取消

客户端调用：

```text
POST 8002/cancel/{task_id}
```

网关会：

```text
1. 将网关任务标记为 canceled
2. 向 8096 发送 cancel 请求
3. 停止网关侧轮询
4. 返回取消结果
```

### 12.7 网关和后端健康检查

查看统一网关：

```bash
curl http://127.0.0.1:8002/health
```

重点确认：

```json
{
  "shared_intent_backend": "http://127.0.0.1:8096",
  "shared_intent_backend_enabled": true
}
```

查看共享后端：

```bash
curl http://127.0.0.1:8096/health
```

重点确认：

```json
{
  "resident_model": {
    "model_loaded": true
  }
}
```

### 12.8 当前正式拓扑

```text
汽车客户端 car_intent_client_v2.py
        |
        | 不传 prompt_id
        v
    8002 统一网关
        |
        | 默认补 car_v1
        v
    8096 shared resident backend
        |
        | 汽车 prompt
        v
    GPU6 同一份 resident 模型
```

```text
家装客户端 jiazhuang_client.py
        |
        | 内部固定 prompt_id=jiazhuang_v1
        v
    8002 统一网关
        |
        | 识别家装 prompt
        v
    8096 shared resident backend
        |
        | 家装 prompt
        v
    GPU6 同一份 resident 模型
```

旧的 `8093/8094` 只作为回滚链路保留。共享模式下不要再次启动新的 8094 resident
实例，避免在 GPU6 上加载第二份模型。

## 13. 客户端交接结论

客户端方最终只需要：

```python
from jiazhuang_client import IntentClassifyManagger

client = IntentClassifyManagger()

result = client.run_pipeline(
    request_id,
    "jiazhuang",
    input_file_url,
)
```

其中：

```text
request_id：
    客户端自己的请求编号。

input_file_url：
    输入文件的公开 HTTP/HTTPS 地址。
```

家装客户端方不需要：

```text
修改汽车客户端
自己设置 prompt_id
直接请求 8096
自己轮询 task_id
自己上传输出 BOS
按汽车格式解析家装结果
```
