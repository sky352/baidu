#!/usr/bin/env python
# -*- coding: utf-8 -*-
import time
import json
from typing import List, Dict, Any, Optional, Tuple
import baidubce
from fastapi import FastAPI
from pydantic import BaseModel, Field
from vllm import LLM, SamplingParams
# ===========================
# 0. 配置
# ===========================
MODEL_PATH = "/ssd3/qianxiyu/Qwen3-30B-A3B-Instruct-2507"
DTYPE = "bfloat16"
GPU_MEM_UTIL = 0.85
TP_SIZE = 4

DEFAULT_MAX_TOKENS = 128
DEFAULT_TEMPERATURE = 0.0
DEFAULT_TOP_P = 1.0

# ===========================
# 1. Prompt（沿用你的规则）
# ===========================
def build_prompt(query: str) -> str:
    query = (query or "").strip()
    user_query_block = f"查询1：{query}"

    prompt = f"""
# 角色设定
你是一个资深的数据分析师，擅长从用户的文本行为中挖掘其潜在兴趣。你的分析逻辑严谨、结论清晰。

# 任务目标
根据用户的搜索 query，精确判断其是否对以下三个领域感兴趣：
1. 视频创作
2. 视频剪辑
3. 视频制作课程

# 背景知识

1. 常用的视频变现平台有：
   - 国内：抖音，快手，B站，西瓜视频，小红书，百家号，头条号，视频号
   - 国外：YouTube，TikTok，Vimeo On Demand，Pond5，Instagram Reels，Twitter，Facebook Watch

2. 常用的视频剪辑工具有：
   - 国内：剪映, 快影, 必剪, 快剪辑, WINK, 度加剪辑, 秒剪, 小影VivaVideo, 乐秀VideoShow, 蜜蜂剪辑, 爱拍剪辑, 新简剪辑, 爱剪辑, 万兴播爆, 模力视频, AutoCut, Funclip, AI解说大师, 花瓣剪辑, 巧影, 醒图视频, 一闪，醒图
   - 国外：Adobe Premiere Pro, Final Cut Pro, DaVinci Resolve, Lightworks, HitFilm Pro, Sony Vegas Pro, Avid Media Composer, iMovie, Filmora, Camtasia, Blender, Vegas Movie Studio, Runway ML, Shotcut, OpenShot, Clipchamp，CapCut

1. 初步分析：
   - 仔细阅读用户query，理解其核心诉求。注意区分“看视频/找资源”和“做视频/剪视频/学习剪辑”等不同动机。

# 判断逻辑（按优先级依次判断）
1. 【最高优先级：剪辑软件名称】
    * 只要 query 中出现以下任意视频剪辑或视频制作软件名称（包括但不限于背景知识中列出的所有软件，如：剪映、必剪、CapCut），（注意这些词确实指向“剪辑软件本身” 而非其他同名却不是剪辑软件的），无论语义是在问下载、安装、教程、用途、前景、版本，修复报错、兼容性问题、配置问题（注意P图软件也与剪辑相关）
         均必须判定为 “有意图”。
        *若软件名是高度歧义缩写（如 cpr），必须结合语境判断，如果语境明显与视频制作/剪辑无关，则判定为“无意图”

2. 【学习 / 课程相关】
   - 出现“怎么学剪辑”“自学剪辑”“剪辑教程”“剪辑培训班”“系统学习”“从零学”“视频剪辑课程”“报班”等 → 判定为“有意图”。

3. 【创作 / 剪辑 / 运营动作】
* 若 query 中出现明显与“做视频/发视频/运营账号/剪辑视频”相关的需求、问题或操作指引，例如：
拍短视频、自媒体运营、涨粉、变现、投稿、发布作品、剪视频、剪辑、调色、加字幕、配音、混剪怎么做、卡点怎么剪、成品短视频、短视频制作步骤或流程，
以及与发布相关的标题/文案类需求（如：抖音标题、标题怎么写、文案模板），
则判定为 "是否有意图": "是"。

4. 【平台发布规则 / 内容规范】
   - 若 query 询问在平台（抖音、快手、B站、视频号、YouTube、TikTok 等）“发布/上传短视频”的规则或限制（实名、时长、尺寸、封面、敏感词、限流原因等），视为创作相关，“有意图”。
   - 若 query 仅涉及电商/店铺/流量运营、商品挂载等，且未涉及“制作/上传视频内容”，可判定为“无意图”。

且未涉及“制作视频本身”的行为（如剪辑、生成、制作、上传视频内容等），判定为否。

5. 【创作者语境词 + 分享行为】
   -同时出现“原图、无水印、成片、素材包、封面图、模板、原视频、原素材、求三连、求点赞、分享作品”等 +
    “发链接、链接在这、素材在这、求同款素材”等，视为参与创作或二创，“有意图”。

6. 【商务 / 项目相关】
   - 如果 query 中出现与视频制作相关的商务/项目词汇，例如：
     - 报价单、预算、费用、单价、合同、协议、清单、流程、交付、验收单、需求文档、项目书、制作周期、成本 等
   - 即使没有出现“剪辑/拍摄/发布”等字眼，也视为视频制作相关，判定为 `"是否有意图": "是"`。

7. 【“剪辑版 / 混剪”相关的细分规则】
   - 仅是观看或评价现成视频（如“高燃混剪太帅了”），且没有“怎么做/如何剪/用什么软件/教程”等 → “无意图”。
   - 若在询问“混剪怎么做”“用什么软件”“混剪教程”等 → “有意图”。
   - 若 query 中出现“剪辑版”等，且重点在于该版本的剪辑、设置、制作、语言版本等，也视为剪辑相关内容，判定为 `"是否有意图": "是"`。

8. 【纯内容消费 / 非剪辑软件下载 → 无意图】
   - 仅看视频、刷视频、转发/分享现成视频、找现成视频、看直播、看比赛、看电影动漫等 → “无意图”；
     或仅是下载/登录/安装非剪辑软件或平台本身（如“YouTube 登录不上”），且无任何创作/剪辑/学习行为 → “无意图”。

9. 【概念解释 ≠ 创作意图】
   - 仅解释平台/概念含义，没有“怎么做/怎么剪/怎么发/如何学习”等 → “无意图”；
   - 若问题本身是在问剪辑/视频制作的专业方法或概念（如“什么是调色 LUT，怎么用在剪辑里”），则视为“有意图”。

# 输入数据
以下是用户的一系列query（每行一个）：
{user_query_block}

# 输出要求
- 你必须只输出一个合法 JSON 对象，不要输出任何多余文字。
- 不要使用 ```json 或 ``` 包裹，不要输出代码块。
- JSON 结构如下：

{{
  "是否有意图": "是" 或 "否"
}}

请直接给出上述 JSON。
"""
    return prompt.strip()

# ===========================
# 2. 解析模型输出 JSON
# ===========================
def parse_model_json(text: str) -> Dict[str, str]:
    if not text:
        return {"意图": ""}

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
            return {"意图": data.get("是否有意图", "")}
    except Exception:
        pass

    return {"意图": ""}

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
app = FastAPI(title="Video Intent Inference Service (vLLM local)")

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

    prompts = [build_prompt(x["query"]) for x in uniq_items]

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
            "query": item["query"],
            "query_type": item.get("query_type", ""),
            "prediction": {"是否有意图": parsed.get("意图", "")},
            "raw_output": raw,
        })

    print(f"[infer_batch] n={len(uniq_items)} cost={t1-t0:.2f}s avg={(t1-t0)/max(1,len(uniq_items)):.4f}s")
    return results
import requests

class BosInferRequest(BaseModel):
    bos_url: str
    batch_size: int = 64

@app.post("/infer_from_bos")
def infer_from_bos(req: BosInferRequest):
    data = requests.get(req.bos_url, timeout=300).json()

    items = []
    for row in data:
        for qi in row.get("query_info", []):
            q = (qi.get("query") or "").strip()
            if q:
                items.append({
                    "query": q,
                    "query_type": qi.get("query_type", "")
                })

    results = []
    for i in range(0, len(items), req.batch_size):
        batch = items[i:i+req.batch_size]
        out = infer_batch(InferRequest(items=batch))
        results.extend(out)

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

class BosInferToFileRequest(BaseModel):
    bos_urls:  List[str] 
    batch_size: int = 64
    output_path: str   # 比如 /ssd3/qianxiyu/video_intent_result.json

@app.post("/infer_from_multiple_bos_to_file")
def infer_from_multiple_bos_to_file(req: BosInferToFileRequest):
    results = []
    total_items = 0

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

        # 只取前 200 条数据
        items = items[:200]
        total_items += len(items)
        total_batches = (len(items) + req.batch_size - 1) // req.batch_size
        
        # 确保输出目录存在
        os.makedirs(req.output_path, exist_ok=True)

        # 生成每个文件的路径，确保路径唯一
        base = bos_url.split("/")[-1]
        file_name = base if base.endswith(".json") else base + ".json"

        output_path = os.path.join(req.output_path, file_name)
        print(f"Generated output path: {output_path}")

        # 尝试写入文件
        try:
            with open(output_path, "w", encoding="utf-8") as f:
                f.write("[\n")
                first = True

                # 批量处理并写入文件
                for batch_idx, i in enumerate(range(0, len(items), req.batch_size)):
                    batch = items[i:i + req.batch_size]
                    out = infer_batch(InferRequest(items=batch))  # 请确保有该函数

                    # 写文件
                    for r in out:
                        if not first:
                            f.write(",\n")
                        f.write(json.dumps(r, ensure_ascii=False, indent=2))
                        first = False

                    # 打印进度
                    processed = min(i + len(batch), len(items))
                    remaining = len(items) - processed
                    print(f"[infer_from_multiple_bos_to_file] "
                          f"bos_url={bos_url} batch={batch_idx + 1}/{total_batches} | "
                          f"processed={processed}/{len(items)} | "
                          f"remaining={remaining}")

                f.write("\n]")
            print(f"File saved successfully: {output_path}")

            # 上传文件到BOS并获取BOS URL
            target_data = {
             "sk": "REDACTED",
             "ak": "REDACTED",
             "bucket": "acg-algo-public",
             "host": "bj.bcebos.com",
             "object": f"tangxin/qianxiyu/temp/{file_name}"  # 设置文件在BOS中的存储路径
            }

            state, target_url = bos_put_object(target_data, output_path)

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

    return {"status": "ok", "total": total_items, "results": results}