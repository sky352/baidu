#!/usr/bin/env python
# -*- coding: utf-8 -*-
import time
import json
from typing import List, Dict, Any, Optional, Tuple
from fastapi import FastAPI
from pydantic import BaseModel, Field
from vllm import LLM, SamplingParams
import baidubce
import httpx
from fastapi import BackgroundTasks
import httpx
import asyncio
# ===========================
# 0. 配置
# ===========================
MODEL_PATH = "/ssd3/qianxiyu/Qwen3-30B-A3B-Instruct-2507"
DTYPE = "bfloat16"
GPU_MEM_UTIL = 0.85
TP_SIZE = 2
DEFAULT_MAX_TOKENS = 512
DEFAULT_TEMPERATURE = 0.0
DEFAULT_TOP_P = 1.0
# ===========================
# 1. Prompt（沿用你的规则）
# ===========================
def build_prompt(sample: Dict[str, Any]) -> str:
    q = str(sample.get("query") or "").strip()
    qt = str(sample.get("query_type") or "").strip()

    
    prompt = f"""
【角色设定】
你是一个资深的数据分析师，擅长从用户的文本行为中挖掘其潜在投资倾向。你的分析逻辑严谨、判断依据明确、输出格式稳定。

【任务目标】
给定“同一个用户”的多条搜索 query 记录，你需要：
1. 对每条 query 判断该用户在这条 query 上是否具备以下任一行为倾向：
   - 买股票
   - 交易股票
   - 学习股票投资

【股票相关语义分类（用于意图判断）】
【1】证券服务类（高优先级）
行为含义：开户、权限、券商服务、交易操作
关键词参考：
证券、开户、证券开户、炒股开户、证券账户
操作权限、交易权限
证券官网、券商 APP、证券投资类官网网址、手续费
→ 命中此类语义 = 强买股意向
→ “是否有股票意向” = 是
→ “语义优先级” = 高
→ “股票意向强度” = 高
包括但不限于新股申购、打新、中签率等与新股交易直接相关的行为，均属于强投资语义 → 判定为“是（高优先级，高意向强度）”。

【2】股票建议类（高优先级）
行为含义：询问买什么、哪个股票好、收益多少
关键词参考：
股市、市场、股票
概念股、基金
排行榜、热榜
哪个好、值得买、能赚多少
大跌、涨停、跌停、暴涨
单位“元”“块”等与股价讨论相关表达
→ 通常代表用户正在考虑交易
→ “是否有股票意向” = 是
→ “语义优先级” = 高
→ “股票意向强度” = 高
炒股群、股票交流群、荐股群、带单群、股友群
→ 若这些内容明确用于股票：
   “是否有股票意向” = 是
   “语义优先级” = 低
   “股票意向强度” = 低

【3】行情分析类（高优先级）
涉及价格/走势/行情：
股票代码、基金代码
今日股价、走势、行情、指数（上证指数）、利好/利空，停牌
XXX 为什么涨/为什么跌。涉及股票买卖点
→ 通常代表交易行为倾向
→ “是否有股票意向” = 是
→ “语义优先级” = 高
→ “股票意向强度” = 高

【4】基本面分析类（中优先级）
行为含义：公司研究 / 商业分析
关键词参考：
基本面、财务数据
公司名称（仅出现公司名 ≠ 基本面分析，要明确涉及“基本面信息”才算）
重组、并购、持股、合伙、资本
市值、估值、IPO、中报、年报、季报
上市、投资、战略
→ 通常代表用户在收集投资研究信息
→ “是否有股票意向” = 是
→ “语义优先级” = 中
→ “股票意向强度” = 中

【上市规则】
只有当用户询问上市相关内容具有投资目的时，才计入投资意向。
以下属于 强投资语义（中优先级），一律视为“有股票意向”：
“预计上市时间”
“上市后股价/估值影响”
“上市利好吗”
“发行价、募资用途、IPO 分析”等
凡用户主动询问“上市时间”，均视为用户在判断上市前景、IPO 机会，必然包含投资动机：
→ “是否有股票意向” = 是
→ “语义优先级” = 中
→ “股票意向强度” = 中

以下属于中性信息查询（默认无投资意图）：
仅询问“是否上市”“在哪上市”，且未出现任何投资目的：
→ “是否有股票意向” = 否
→ “语义优先级” = 低
→ “股票意向强度” = 无

若仅查询某上市公司单一财务科目金额（如审计费、内控审计费、财务费用等），视为“弱投资研究”：
→ “是否有股票意向” = 是
→ “语义优先级” = 低
→ “股票意向强度” = 低

【5】泛投资建议类（中优先级）
行为含义：投资相关但不局限于股票
关键词参考：
黄金、白银、金价
期货、国债、指数
杠杆、铂金、金条
美国股市、美股、港股
→ 若 query 同时明确涉及以上泛投资建议类投资语义（即使不包含股票语义也可以算作中等强度意图）：
   “是否有股票意向” = 是
   “语义优先级” = 中
   “股票意向强度” = 中

量化投资、量化策略、投顾、资金投入并与股票相关的均属于证券投资行为：
→ 默认“是否有股票意向” = 是
→ “语义优先级” = 中
→ “股票意向强度” = 中

【6】技术学习类（低优先级）
只有当 query 学习的“方法/指标/策略”明确属于股票领域时，才判为技术学习类。
必须包含以下特征之一：
股票技术指标（MACD / KDJ / RSI）
K线、量价关系
买点卖点原理
股票风险判断
股票交易策略
股票图形分析
→ 若 query 同时明确涉及以上跟股票相关的技术类投资语义：
   “是否有股票意向” = 是
   “语义优先级” = 低
   “股票意向强度” = 低

若学习的技巧与股票无关（如赌博策略、游戏算法、生活技巧），必须判定为：
→ “是否有股票意向” = 否
→ “语义优先级” = 低
→ “股票意向强度” = 无

### 7. 其他（无意向）
判定原则
凡是未明确体现以上任一行为倾向且与股票不相关的 query，均判定为无股票意向：
包括但不限于：
不包含明确投资、交易、分析、学习意图的查询
判定
股票意向强度为无


【语义优先级 与 股票意向强度】
- “语义优先级”只由所属语义分类决定：高/中/低。
- “股票意向强度”用于描述该条 query 的股票意向强弱：高/中/低/无。
- 即使“是否有股票意向”=否，也可以有“语义优先级”（例如泛投资类但不涉及股票）。

-----------------------------

## 当前 Query
query: {q}
query_type: {qt}

-----------------------------

# 输出要求
- 你必须只输出一个合法 JSON 对象，不要输出任何多余文字。
- 不要使用 ```json 或 ``` 包裹，不要输出代码块。
- 判断理由尽量精简，不要超过15个字
- JSON 结构必须严格为下面俩个字段，不能多也不能少：

{{
    "股票意向强度": "高意向" | "中意向" | "低意向" | "无意向",
    "判断理由": "……",

}}
请直接给出上述 JSON。
"""
    return prompt.strip()

# ===========================
# 2. 解析模型输出 JSON
# ===========================
def parse_model_json(text: str) -> Dict[str, str]:
    if not text:
        return {"股票意向强度": ""}

    cleaned = text.strip()

    # 去掉 ```json / ``` 包裹
    if cleaned.startswith("```"):
        first_newline = cleaned.find("\n")
        last_ticks = cleaned.rfind("```")
        if first_newline != -1 and last_ticks != -1 and last_ticks > first_newline:
            cleaned = cleaned[first_newline + 1:last_ticks].strip()

    try:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            obj_str = cleaned[start:end + 1]
            data = json.loads(obj_str)
            return {"股票意向强度": data.get("股票意向强度", ""), "判断理由": data.get("判断理由", "")}
    except Exception:
        pass

    return {"股票意向强度": "","判断理由":""}

# ===========================
# 3. 去重逻辑（沿用你原先的 (query_type, query)）
# ===========================
def dedup_items(items: List[Dict[str, str]]) -> Tuple[List[Dict[str, str]], List[int]]:
    """
    返回：去重后的items，以及每个去重item对应的原始索引（用于回填结果）
    """
    seen = set()
    uniq = []
    idx_map = []
    for idx, it in enumerate(items):
        q = (it.get("query") or "").strip()
        qt = (it.get("query_type") or "").strip()
        if not q:
            continue
        key = (qt, q)
        if key in seen:
            continue
        seen.add(key)
        uniq.append({"query": q, "query_type": qt})
        idx_map.append(idx)
    return uniq, idx_map

# ===========================
# 4. FastAPI + vLLM 全局加载
# ===========================
app = FastAPI(title="Finance Task Inference Service (vLLM local)")
llm: Optional[LLM] = None
@app.on_event("startup")
def startup_load_model():
    global llm
    t0 = time.time()
    llm = LLM(
        model=MODEL_PATH,
        trust_remote_code=True,
        dtype=DTYPE,
        gpu_memory_utilization=GPU_MEM_UTIL,
        tensor_parallel_size=TP_SIZE,
        enable_prefix_caching=True,
    )
    print(f"[startup] model loaded in {time.time() - t0:.2f}s, path={MODEL_PATH}")

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": llm is not None}

# ===========================
# 5. API schema
# ===========================
class InferItem(BaseModel):
    query: str = Field(..., min_length=1)
    query_type: str = ""

class InferRequest(BaseModel):
    items: List[InferItem]
    max_tokens: int = DEFAULT_MAX_TOKENS
    temperature: float = DEFAULT_TEMPERATURE
    top_p: float = DEFAULT_TOP_P
    dedup: bool = True  # 是否按 (query_type, query) 去重

class InferResult(BaseModel):
    query: str
    query_type: str
    prediction: Dict[str, Any]
    raw_output: str

@app.post("/infer_batch", response_model=List[InferResult])
def infer_batch(req: InferRequest):
    if llm is None:
        return []

    # 原始 items
    raw_items = [{"query": x.query, "query_type": x.query_type} for x in req.items]

    # 可选去重
    if req.dedup:
        uniq_items, _ = dedup_items(raw_items)
    else:
        uniq_items = raw_items

    # 修改：确保将字典传递给 build_prompt
    prompts = [build_prompt({"query": x["query"], "query_type": x["query_type"]}) for x in uniq_items]

    sampling_params = SamplingParams(
        max_tokens=req.max_tokens,
        temperature=req.temperature,
        top_p=req.top_p,
    )

    t0 = time.time()
    outputs = llm.generate(prompts, sampling_params)
    t1 = time.time()

    results: List[Dict[str, Any]] = []
    for i, output in enumerate(outputs):
        raw = output.outputs[0].text if output.outputs else ""
        parsed = parse_model_json(raw)
        item = uniq_items[i]
        results.append({
          "query": item["query"],  # The original query text
          "query_type": item.get("query_type", ""),  # The type of the query, defaulting to an empty string if not provided
          "prediction": {
          "股票意向强度": parsed.get("股票意向强度", ""),  # The predicted intent (whether the query has a stock-related intent), extracting it from the parsed output
          "判断理由": parsed.get("判断理由", "")  # The reason behind the prediction (the rationale), extracted from the parsed output
    },
    "raw_output": raw,  # The raw output from the model inference
    })

    print(f"[infer_batch] n={len(uniq_items)} cost={t1-t0:.2f}s avg={(t1-t0)/max(1,len(uniq_items)):.4f}s")
    return results

import requests



class BosInferRequest(BaseModel):
    bos_urls: List[str]  # 修改为支持多个 BOS URL
    batch_size: int = 64
@app.post("/infer_from_multiple_bos")
def infer_from_multiple_bos(req: BosInferRequest):
    results = []
    # 处理每个 BOS URL
    for bos_url in req.bos_urls:
        # 拉取数据
        data = requests.get(bos_url, timeout=300).json()

        items = []
        for row in data:
            for qi in row.get("query_info", []):
                q = (qi.get("query") or "").strip()
                if q:
                    items.append({
                        "query": q,
                        "query_type": qi.get("query_type", "")
                    })

        # 批量处理并推理
        for i in range(0, len(items), req.batch_size):
            batch = items[i:i + req.batch_size]
            out = infer_batch(InferRequest(items=batch))
            results.extend(out)

    # 返回所有 BOS URL 的结果
    return {"total": len(results), "results": results}

@app.post("/infer_one", response_model=InferResult)
def infer_one(item: InferItem):
    out = infer_batch(InferRequest(items=[item], dedup=False))
    if out:
        return out[0]
    return {
        "query": item.query,
        "query_type": item.query_type,
        "prediction": {},
        "raw_output": "",
    }
import os
from fastapi.responses import FileResponse
import os
import json
import requests

class BosInferToFileRequest(BaseModel):
    bos_urls: List[str]  # 支持多个 BOS URL
    batch_size: int = 64
    output_path: str   # 输出文件夹路径
# BOS 上传函数
def bos_put_object(target_data, upload_data):
    """
    上传数据到BOS（支持字符串、字典或本地文件路径）
    :param target_data: 包含AK/SK、Bucket等信息的字典
    :param upload_data: 待上传的数据（字符串/字典）或本地文件路径
    :return: (code, message)
    """
    import json
    import os

    from baidubce.auth.bce_credentials import BceCredentials
    from baidubce.bce_client_configuration import BceClientConfiguration
    from baidubce.services.bos.bos_client import BosClient

    try:
        ak = target_data.get('ak', '')
        sk = target_data.get('sk', '')
        host = target_data.get('host', '')
        bucket = target_data.get('bucket', '')
        obj = target_data.get('object', '')
        
        config = BceClientConfiguration(
            credentials=BceCredentials(ak, sk),
            endpoint=host
        )
        bos_client = BosClient(config)

        # 处理本地文件上传
        if isinstance(upload_data, str) and os.path.isfile(upload_data):
            bos_client.put_object_from_file(bucket, obj, upload_data)
        # 处理字典/字符串上传
        else:
            if isinstance(upload_data, dict):
                upload_data = json.dumps(upload_data)
            bos_client.put_object_from_string(bucket, obj, upload_data)
        
        target_url = f"https://{host}/{bucket}/{obj}"
        return 0, target_url
    except Exception as e:
        print(f'Failed to upload to {target_data}, err_msg={e}')
        return -1, f"Upload failed: {str(e)}"



# Pydantic 数据模型定义
class BosInferToFileRequest(BaseModel):
    bos_urls: List[str]  # 支持多个 BOS URL
    batch_size: int = 64
    output_path: str  # 输出文件夹路径

# 修改 infer_from_multiple_bos_to_file 的代码
@app.post("/infer_from_multiple_bos_to_file")
async def infer_from_multiple_bos_to_file(req: BosInferToFileRequest, background_tasks: BackgroundTasks):
    results = []
    total_items = 0

    # 处理每个 BOS URL
    for bos_url in req.bos_urls:
        # 拉取数据（异步）
        async with httpx.AsyncClient() as client:
            response = await client.get(bos_url, timeout=300)
        data = response.json()

        items = []
        for row in data:
            for qi in row.get("query_info", []):
                q = (qi.get("query") or "").strip()
                if q:
                    items.append({
                        "query": q,
                        "query_type": qi.get("query_type", "")
                    })

        # 只取前 200 条数据
        items = items[:200]
        total_items += len(items)
        total_batches = (len(items) + req.batch_size - 1) // req.batch_size

        # 确保输出目录存在
        os.makedirs(req.output_path, exist_ok=True)

        # 生成文件路径
        base = bos_url.split("/")[-1]
        file_name = base if base.endswith(".json") else base + ".json"
        output_path = os.path.join(req.output_path, file_name)

        # 异步任务：写入文件
        background_tasks.add_task(write_file_and_upload, items, req.batch_size, output_path, bos_url, results)

    return {"status": "ok", "total": total_items, "results": results}


# 异步写入文件和上传的后台任务
async def write_file_and_upload(items, batch_size, output_path, bos_url, results):
    try:
        with open(output_path, "w", encoding="utf-8") as f:
            f.write("[\n")
            first = True
            for batch_idx, i in enumerate(range(0, len(items), batch_size)):
                batch = items[i:i + batch_size]
                out = infer_batch(InferRequest(items=batch))  # 调用已有的推理批处理逻辑
                for r in out:
                    if not first:
                        f.write(",\n")
                    f.write(json.dumps(r, ensure_ascii=False, indent=2))
                    first = False

                # 进度打印
                processed = min(i + len(batch), len(items))
                remaining = len(items) - processed
                print(f"[infer_from_multiple_bos_to_file] "
                      f"bos_url={bos_url} batch={batch_idx + 1} | "
                      f"processed={processed}/{len(items)} | remaining={remaining}")

            f.write("\n]")

        print(f"File saved successfully: {output_path}")

        # 上传文件到BOS
        target_data = {
            "sk": "your-sky-secret-key",
            "ak": "your-access-key",
            "bucket": "your-bucket",
            "host": "your-bos-endpoint",
            "object": f"your-path/{file_name}"
        }

        state, target_url = await asyncio.to_thread(bos_put_object, target_data, output_path)

        # 返回上传后的 BOS URL
        if state == 0:
            results.append({
                "bos_url": target_url,
                "file_name": file_name
            })
        else:
            print(f"Error while uploading to BOS: {target_url}")

    except Exception as e:
        print(f"Error while saving the file: {str(e)}")


    

