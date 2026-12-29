#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""提供模块接口及相关处理逻辑。"""
import json
import argparse
import time
import signal
import sys
import threading
import gc
import atexit
import re
from typing import List, Dict, Any, Optional, Tuple
import os
from transformers import AutoTokenizer
import numpy as np
import csv

from car_intent_cache import (
    CACHE_ENABLED,
    CACHE_PATH,
    CACHE_SAVE_INTERVAL,
    append_query_cache_delta,
    load_query_cache,
    normalize_cache_query,
)

ROW_ERROR_DEFAULT_INTENT = os.getenv("CAR_ROW_ERROR_DEFAULT_INTENT", "低购买意向")
ROW_ERROR_DEFAULT_REASON = os.getenv("CAR_ROW_ERROR_DEFAULT_REASON", "单条推理异常")
TRUNCATED_QUERY_REASON = os.getenv("CAR_TRUNCATED_QUERY_REASON", "输入过长已截断")
INTENT_DIGIT_FALLBACK = os.getenv("CAR_INTENT_DIGIT_FALLBACK", "低购买意向")
REASON_DIGIT_FALLBACK = os.getenv("CAR_REASON_DIGIT_FALLBACK", "根据查询语义判断")
QUERY_TOKEN_MARGIN = int(os.getenv("CAR_QUERY_TOKEN_MARGIN", "512"))
QUERY_FALLBACK_MAX_CHARS = int(os.getenv("CAR_QUERY_MAX_CHARS", "4096"))
QUERY_LOG_PREVIEW_CHARS = int(os.getenv("CAR_QUERY_LOG_PREVIEW_CHARS", "2000"))
ENFORCE_EAGER = os.getenv("CAR_ENFORCE_EAGER", "1").strip().lower() not in {"0", "false", "no", "off"}


# =========================
# GPU 资源清理
# =========================
_global_llm = None  # 全局引用，用于清理


def _cleanup_gpu_resources():
    """清理 GPU 资源，释放显存"""
    global _global_llm
    
    if _global_llm is not None:
        print("[清理] 正在释放模型资源...", flush=True)
        try:
            del _global_llm
            _global_llm = None
        except Exception as e:
            print(f"[清理] 删除模型对象失败: {e}", flush=True)
    
    # 强制垃圾回收
    gc.collect()
    
    # 清理 CUDA 缓存
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            print("[清理] CUDA 缓存已清理", flush=True)
    except Exception as e:
        print(f"[清理] CUDA 清理失败: {e}", flush=True)


def _signal_handler(signum, frame):
    """信号处理器：收到终止信号时清理资源"""
    sig_name = signal.Signals(signum).name if hasattr(signal, 'Signals') else str(signum)
    print(f"\n[信号] 收到 {sig_name}，正在清理资源...", flush=True)
    _cleanup_gpu_resources()
    sys.exit(128 + signum)


# 共享 resident 服务会在线程池中导入本模块，只有主线程允许注册信号处理器。
if threading.current_thread() is threading.main_thread():
    signal.signal(signal.SIGTERM, _signal_handler)
    signal.signal(signal.SIGINT, _signal_handler)

# 注册退出时清理
atexit.register(_cleanup_gpu_resources)


def derive_output_path(input_path: str, prefix: str = "output_") -> str:
    """
    保留输入路径的完整目录结构，只修改文件名：
    hiyuIntersect-1223v12Num1250w/match/select_detail.json
    -> hiyuIntersect-1223v12Num1250w/match/output_select_detail.json
    """
    dir_name = os.path.dirname(input_path)
    base_name = os.path.basename(input_path)
    stem, _ = os.path.splitext(base_name)

    out_name = prefix + stem + ".json"
    return os.path.join(dir_name, out_name)
def _parse_car_records_from_json(in_path: str) -> List[Dict[str, Any]]:
    """
    兼容三种 JSON 结构，输出 records:
    1) 顶层 dict（品牌分组）:
       { "品牌A": [ {day, query, mobile_md5?, mobile?}, ...], ... }
    2) 顶层 list（新 records）:
       [ {brand, day, query, mobile_md5?, mobile?}, ... ]
    3) 顶层 list（旧结构 query_info）:
       [ {query_info:[{query, query_type}...], brand?, day?, mobile_md5?, mobile?}, ... ]
    """
    with open(in_path, "r", encoding="utf-8") as f:
        data_obj = json.load(f)

    records: List[Dict[str, Any]] = []

    # 1) 品牌分组 dict
    if isinstance(data_obj, dict):
        for brand, items in data_obj.items():
            if not isinstance(items, list):
                continue
            for it in items:
                if not isinstance(it, dict):
                    continue
                q = (it.get("query") or "").strip()
                if not q:
                    continue
                # ✅ day 字段可选，默认为 1
                day = it.get("day")
                if day is None or day == "":
                    day = 1
                records.append({
                    "brand": str(brand),
                    "day": day,
                    "query": q,
                    "mobile_md5": (it.get("mobile_md5") or "").strip(),
                    "mobile": (it.get("mobile") or "").strip(),
                })
        return records

    # 2/3) 顶层 list
    if isinstance(data_obj, list):
        for it in data_obj:
            if not isinstance(it, dict):
                continue

            # 2) 简化 list 格式：只需 query 即可，brand/day 可选
            #    [{"mobile": xxx, "query": "xxx", "day": 20260301}, ...]
            if "query" in it:
                q = (it.get("query") or "").strip()
                if not q:
                    continue
                brand = (it.get("brand") or "UNKNOWN").strip()
                day = it.get("day")
                if day is None or day == "":
                    day = 1
                mobile = it.get("mobile")
                # 支持 mobile 为 int 或 str
                if mobile is not None:
                    mobile = str(mobile).strip()
                else:
                    mobile = ""
                records.append({
                    "brand": str(brand),
                    "day": day,
                    "query": q,
                    "mobile_md5": (it.get("mobile_md5") or "").strip(),
                    "mobile": mobile,
                })
                continue

            # 3) 旧结构 query_info
            qi = it.get("query_info")
            if isinstance(qi, list) and qi:
                q = (qi[0].get("query") or "").strip()
                if not q:
                    continue
                brand = str((it.get("brand") or "UNKNOWN")).strip()
                day = it.get("day")
                if day is None or day == "":
                    day = 1
                records.append({
                    "brand": brand,
                    "day": day,
                    "query": q,
                    "mobile_md5": (it.get("mobile_md5") or "").strip(),
                    "mobile": (it.get("mobile") or "").strip(),
                })
                continue

        return records

    raise ValueError("car input json 顶层必须是 dict 或 list")


# ===========================
# 1. 加载数据
# ===========================
def load_data(input_files: List[str]) -> List[Dict[str, Any]]:
    """加载多个 JSON 输入文件并合并记录。"""
    """提供该接口的核心处理能力。"""
    all_data = []
    for path in input_files:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, list):
            raise ValueError(f"{path} 内容不是 list")
        all_data.extend(data)
    return all_data


def load_grouped_brand_json(input_path: str) -> List[Dict[str, Any]]:
    """
    读取形如 { "品牌": [ {day, query, mobile_md5, (可选 mobile)} , ... ], ... } 的 JSON
    拍平成逐条 records：[{brand, day, query, mobile_md5, mobile}]
    """
    with open(input_path, "r", encoding="utf-8") as f:
        obj = json.load(f)

    if not isinstance(obj, dict):
        raise ValueError(f"{input_path} 不是品牌分组 dict")

    records = []
    for brand, items in obj.items():
        if not isinstance(items, list):
            continue
        for it in items:
            if not isinstance(it, dict):
                continue
            q = (it.get("query") or "").strip()
            day = it.get("day")
            if not q or not day:
                continue
            records.append({
                "brand": str(brand),
                "day": day,
                "query": q,
                "mobile": it.get("mobile", ""),
            })
    return records


def load_data_from_csv(input_path: str) -> List[Dict[str, Any]]:
    """
    读取 CSV，至少要有 query 列。
    可选 query_type 列（没有就填 'UNKNOWN'）。
    输出结构兼容 run_inference(): [{"query_info":[{"query":..., "query_type":...}]}]
    """
    all_data = []
    with open(input_path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            q = (row.get("query") or "").strip()
            if not q:
                continue
            qt = (row.get("query_type") or "").strip() or "UNKNOWN"
            all_data.append({
                "query_info": [
                    {"query": q, "query_type": qt}
                ]
            })
    return all_data


def load_records_from_car_csv(input_path: str) -> List[Dict[str, Any]]:
    """
    读取 CSV 并输出 records: [{brand, day, query, mobile}]
    兼容最小列:
    - 必填: query
    - 可选: brand(缺省用 UNKNOWN), day(缺省/非法用 1), mobile
    """
    records = []
    with open(input_path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            q = (row.get("query") or "").strip()
            if not q:
                continue

            brand = (row.get("brand") or "UNKNOWN").strip()
            day_raw = (row.get("day") or "").strip()
            try:
                day_int = int(day_raw) if day_raw else 1
            except Exception:
                day_int = 1

            records.append({
                "brand": brand,
                "day": day_int,
                "query": q,
                "mobile": (row.get("mobile") or "").strip(),
                "意图": (row.get("意图") or "").strip(),
            })
    return records


def load_data_from_txt(input_path: str, default_query_type: str = "UNKNOWN") -> List[Dict[str, Any]]:
    """
    读取 TXT：每行一个 query（会跳过空行）
    输出结构兼容 run_inference(): [{"query_info":[{"query":..., "query_type":...}]}]
    """
    all_data = []
    with open(input_path, "r", encoding="utf-8-sig") as f:
        for line in f:
            q = (line or "").strip()
            if not q:
                continue
            all_data.append({
                "query_info": [
                    {"query": q, "query_type": default_query_type}
                ]
            })
    return all_data


# ===========================
# 2. 构造 Prompt
# ===========================
def build_prompt(query: str) -> str:
    """根据查询文本构造意图识别提示词。"""
    """提供该接口的核心处理能力。"""
    query = (query or "").strip()
    user_query_block = f"查询1：{query}"

    prompt = f"""
# 任务描述
你是一名汽车营销场景下的用户意向识别专家。你的任务是请根据用户搜索 query 的含义，将每条 query 判定为以下四种意向之一：

1. 已购车人群
一旦命中，直接判定为已购车，不再考虑其他意向，已购车人群示例：
- 明确体现车辆已在使用中
- 包含车辆使用、设置、功能操作、换电使用、故障/异响、账号登录、用车体验等内容

2. 高购买意向

- 明确处于购车决策阶段
- 关注价格、落地价、优惠、是否值得买
- 出现车型/品牌之间的直接对比（如“哪个好”“怎么选”）
- 提到了明确的品牌车型
- 关注参数、配置、档次、版本差异、续航、电池选择等
- 关注某一车型的图片 / 外观 / 内饰 / 实拍
- 关注汽车是哪个厂商生产的，例如：零跑汽车是哪个厂生产的、领克和极氪什么关系
- 关注汽车的质量、口碑，例如：长安cs75质量如何、买零跑B01十大忠告、零跑b01真实口碑

3. 低购买意向
- 关于汽车品牌泛品牌认知、新闻、股票、市值等跟具体汽车无关的内容
- 无明显购车或决策信号
- 通过query判断不适合进行电话营销

# 输入query:

{user_query_block}

# 输出要求
- 输出包括<购车意向>和<判断理由>，购车意向包括: <已购车>, <高购买意向>, <低购买意向>; 判断理由要尽量精简，不要超过15个字。
- 数据按照标准JSON格式，不要输出任何多余字符：
{{
    "购买意向": "已购车 | 高购买意向 | 低购买意向",
    "判断理由": "简述触发判断的关键语义"
}}
"""
    return prompt


def _query_for_log(query: str) -> str:
    """生成适合日志输出的查询文本预览。"""
    """提供该接口的核心处理能力。"""
    q = (query or "").replace("\n", "\\n").replace("\r", "\\r")
    if len(q) > QUERY_LOG_PREVIEW_CHARS:
        return q[:QUERY_LOG_PREVIEW_CHARS] + f"...<truncated log, chars={len(q)}>"
    return q


def _normalize_cache_query(query: str) -> str:
    """规范化缓存查询键。"""
    """提供该接口的核心处理能力。"""
    return normalize_cache_query(query)


def _load_query_cache(cache_path: str) -> Dict[str, Dict[str, Any]]:
    """加载查询缓存数据。"""
    """提供该接口的核心处理能力。"""
    return load_query_cache(cache_path)


def _append_query_cache_delta(
    delta: Dict[str, Dict[str, Any]],
    cache_path: str = CACHE_PATH,
) -> None:
    """追加查询缓存增量数据。"""
    """提供该接口的核心处理能力。"""
    append_query_cache_delta(delta, cache_path)


def _sanitize_intent(intent: Any) -> str:
    """清理并校验模型返回的购买意向。"""
    """提供该接口的核心处理能力。"""
    text = "" if intent is None else str(intent).strip()
    if re.search(r"[0-9０-９]", text):
        return INTENT_DIGIT_FALLBACK
    return text


def _sanitize_reason(reason: Any) -> str:
    """清理并校验模型返回的判断理由。"""
    """提供该接口的核心处理能力。"""
    text = "" if reason is None else str(reason).strip()
    if re.search(r"[0-9０-９]", text):
        return REASON_DIGIT_FALLBACK
    return text


def _cache_prediction_from_parsed(parsed: Dict[str, Any]) -> Dict[str, Any]:
    """从解析结果生成缓存预测记录。"""
    """提供该接口的核心处理能力。"""
    return {
        "购买意向": _sanitize_intent(parsed.get("购买意向", "")),
        "判断理由": _sanitize_reason(parsed.get("判断理由", "")),
    }


def _make_result_item(
    x: Dict[str, Any],
    parsed: Optional[Dict[str, Any]] = None,
    row_error: Optional[str] = None,
    row_error_detail: Optional[str] = None,
) -> Dict[str, Any]:
    """根据输入记录和预测结果构造输出项。"""
    """提供该接口的核心处理能力。"""
    parsed = parsed or {}
    result = {
        "购买意向": _sanitize_intent(parsed.get("购买意向", "")),
        "判断理由": _sanitize_reason(parsed.get("判断理由", "")),
    }
    if row_error:
        result["购买意向"] = result["购买意向"] or ROW_ERROR_DEFAULT_INTENT
        result["判断理由"] = result["判断理由"] or ROW_ERROR_DEFAULT_REASON
        result["error"] = row_error
        if row_error_detail:
            result["error_detail"] = row_error_detail
    if x.get("_query_truncated"):
        result["query_truncated"] = True
        result["original_query_chars"] = x.get("_query_original_chars", len(x.get("query", "") or ""))
        if x.get("_query_original_tokens") is not None:
            result["original_query_tokens"] = x.get("_query_original_tokens")
        if not row_error:
            result["判断理由"] = result["判断理由"] or TRUNCATED_QUERY_REASON

    result_item = {
        "mobile": x.get("mobile", ""),
        "query": x.get("query", ""),
        "result": result,
    }
    if x.get("brand"):
        result_item["brand"] = x.get("brand", "")
    if x.get("mobile_md5"):
        result_item["mobile_md5"] = x.get("mobile_md5", "")
    return result_item


def _truncate_query_by_tokens(query: str, tokenizer, max_query_tokens: int) -> str:
    """按 token 上限截断查询文本。"""
    """提供该接口的核心处理能力。"""
    if tokenizer is None:
        return query[:QUERY_FALLBACK_MAX_CHARS]
    query_ids = tokenizer.encode(query, add_special_tokens=False)
    if len(query_ids) <= max_query_tokens:
        return query
    return tokenizer.decode(query_ids[:max_query_tokens], skip_special_tokens=True).strip()


def _prepare_batch_prompts(
    batch: List[Dict[str, Any]],
    tokenizer,
    max_seq_len: int,
) -> Tuple[List[str], int]:
    """构造批量提示词并处理超长查询。"""
    """提供该接口的核心处理能力。"""
    prompts = [build_prompt(x["query"]) for x in batch]

    if tokenizer is None:
        for i, x in enumerate(batch):
            q = x.get("query", "") or ""
            if len(q) > QUERY_FALLBACK_MAX_CHARS:
                x["_query_truncated"] = True
                x["_query_original_chars"] = len(q)
                truncated = q[:QUERY_FALLBACK_MAX_CHARS]
                x["_query_for_model"] = truncated
                prompts[i] = build_prompt(truncated)
                print(
                    f"[ROW_WARN] query truncated by chars | batch_query_index={i} "
                    f"| original_chars={len(q)} | kept_chars={len(truncated)} "
                    f"| query={_query_for_log(q)}",
                    flush=True,
                )
        return prompts, 0

    enc = tokenizer(prompts, add_special_tokens=True, padding=False, truncation=False)
    token_lens = [len(ids) for ids in enc["input_ids"]]
    in_tok = sum(token_lens)
    if not token_lens:
        return prompts, in_tok

    empty_prompt_tokens = len(tokenizer.encode(build_prompt(""), add_special_tokens=True))
    max_query_tokens = max(1, max_seq_len - empty_prompt_tokens - QUERY_TOKEN_MARGIN)

    changed = False
    for i, (x, tok_len) in enumerate(zip(batch, token_lens)):
        if tok_len <= max_seq_len - 1:
            continue
        q = x.get("query", "") or ""
        truncated = _truncate_query_by_tokens(q, tokenizer, max_query_tokens)
        x["_query_truncated"] = True
        x["_query_original_chars"] = len(q)
        x["_query_original_tokens"] = tok_len
        x["_query_for_model"] = truncated
        prompts[i] = build_prompt(truncated)
        changed = True
        print(
            f"[ROW_WARN] query truncated by tokens | batch_query_index={i} "
            f"| prompt_tokens={tok_len} | max_seq_len={max_seq_len} "
            f"| kept_query_tokens<={max_query_tokens} | query={_query_for_log(q)}",
            flush=True,
        )

    if changed:
        enc = tokenizer(prompts, add_special_tokens=True, padding=False, truncation=False)
        in_tok = sum(len(ids) for ids in enc["input_ids"])

    return prompts, in_tok


# ===========================
# 3. 解析模型输出 JSON
# ===========================
def parse_model_json(text: str) -> dict:
    """
    解析模型输出为 JSON：
    1) 直接 json.loads
    2) json_repair 修复后再 loads
    3) 从文本中抽取 { ... } 候选块
    """
    if not text:
        return {}

    cleaned = text.strip()

    # 去掉 ``` 包裹
    if cleaned.startswith("```"):
        first_newline = cleaned.find("\n")
        last_ticks = cleaned.rfind("```")
        if first_newline != -1 and last_ticks != -1 and last_ticks > first_newline:
            cleaned = cleaned[first_newline + 1:last_ticks].strip()

    # 1) 先直接解析
    try:
        return json.loads(cleaned)
    except Exception:
        pass

    # 2) 再尝试 json_repair
    try:
        from json_repair import repair_json
        repaired = repair_json(cleaned, return_objects=False)
        return json.loads(repaired)
    except Exception:
        pass

    # 3) 抽取所有 {...} 候选（括号深度法）
    candidates = []
    depth = 0
    start_idx = None
    for i, ch in enumerate(cleaned):
        if ch == "{":
            if depth == 0:
                start_idx = i
            depth += 1
        elif ch == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and start_idx is not None:
                    candidates.append(cleaned[start_idx:i + 1])
                    start_idx = None

    if not candidates:
        return {}

    last_valid = None
    for cand in candidates:
        try:
            last_valid = json.loads(cand)
            continue
        except Exception:
            pass

        try:
            from json_repair import repair_json
            repaired = repair_json(cand, return_objects=False)
            last_valid = json.loads(repaired)
        except Exception:
            continue

    return last_valid or {}


# ===========================
# ✅ 新增：给 intent_cli.py 复用的函数
# ===========================
def predict_texts(
    texts: List[str],
    model_path: str,
    batch_size: int = 16,
    max_seq_len: int = 8192,
    max_tokens: int = 128,
    temperature: float = 0.0,
    top_p: float = 1.0,
    tensor_parallel_size: int = 1,
    gpu_memory_utilization: float = 0.85,
    enable_token_stats: bool = False,
) -> Dict[str, Any]:
    """
    输入 texts(list[str])，直接返回推理结果（不依赖 brand/day/mobile）
    供 intent_cli.py 调用。
    """
    # ✅ lazy import：避免 stock 模式也要求 vllm 环境
    from vllm import LLM, SamplingParams

    if not texts:
        return {"results": [], "stats": {"n": 0}}

    prompts = [build_prompt(t) for t in texts]

    tokenizer = None
    if enable_token_stats:
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, use_fast=True)
        except Exception:
            tokenizer = None

    t_load0 = time.time()
    llm = LLM(
        model=model_path,
        trust_remote_code=True,
        dtype="bfloat16",
        gpu_memory_utilization=gpu_memory_utilization,
        tensor_parallel_size=tensor_parallel_size,
        max_model_len=max_seq_len,
        enforce_eager=ENFORCE_EAGER,
    )
    t_load1 = time.time()

    sp = SamplingParams(
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
    )

    results: List[Dict[str, Any]] = []
    total_infer_time = 0.0

    for i in range(0, len(prompts), batch_size):
        batch_prompts = prompts[i:i + batch_size]
        t0 = time.time()
        outs = llm.generate(batch_prompts, sp)
        t1 = time.time()
        total_infer_time += (t1 - t0)

        for j, o in enumerate(outs):
            raw = o.outputs[0].text if o.outputs else ""
            parsed = parse_model_json(raw)
            results.append({
                "query": texts[i + j],
                "新车购买意向": parsed.get("购买意向", ""),
                "判断理由": parsed.get("判断理由", ""),
            })

    return {
        "results": results,
        "stats": {
            "n": len(texts),
            "model_load_sec": round(t_load1 - t_load0, 3),
            "infer_sec": round(total_infer_time, 3),
        }
    }


# ===========================
# 4. 按 records 粒度预测：返回一个 list（你原来的逻辑保留）
# ===========================
def run_inference(
    records: List[Dict[str, Any]],
    model_path: str,
    batch_size: int = 16,
    max_seq_len: int = 8192,
    max_tokens: int = 128,
    temperature: float = 0.0,
    top_p: float = 1.0,
    tensor_parallel_size: int = 1,
    enable_token_stats: bool = True,
) -> List[Dict[str, Any]]:
    """批量执行模型推理并返回记录结果。"""
    """提供该接口的核心处理能力。"""
    global _global_llm  # ✅ 保存引用以便清理
    
    # ✅ lazy import：避免被别的脚本 import 时立刻要求 vllm
    from vllm import LLM, SamplingParams

    # 去重：按 (brand, day, query, mobile_md5, mobile) 去重
    seen = set()
    samples = []
    for r in records:
        brand = (r.get("brand") or "").strip()
        query = (r.get("query") or "").strip()
        day = r.get("day")
        mobile_md5 = r.get("mobile_md5", "")
        mobile = str(r.get("mobile", "")).strip()  # ✅ 新增：mobile 参与去重

        # ✅ 修改点：不再用 not day（会误杀 day=0）
        if not brand or not query or day is None or day == "":
            continue

        key = (brand, day, query, mobile_md5, mobile)  # ✅ 加入 mobile
        if key in seen:
            continue
        seen.add(key)
        samples.append(r)

    num_samples = len(samples)
    print(f"共 {num_samples} 条记录，batch={batch_size}", flush=True)

    query_cache = _load_query_cache(CACHE_PATH)
    results: List[Optional[Dict[str, Any]]] = [None] * num_samples
    miss_samples: List[Dict[str, Any]] = []
    cache_hits = 0
    cache_updates = 0
    cache_delta_updates: Dict[str, Dict[str, Any]] = {}
    for index, sample in enumerate(samples):
        cache_key = _normalize_cache_query(sample.get("query", ""))
        cached = query_cache.get(cache_key) if cache_key else None
        if cached:
            results[index] = _make_result_item(sample, parsed=cached)
            cache_hits += 1
            continue
        sample["_result_index"] = index
        sample["_cache_key"] = cache_key
        miss_samples.append(sample)

    print(
        f"[CACHE] enabled={CACHE_ENABLED} | hits={cache_hits} "
        f"| misses={len(miss_samples)} | entries={len(query_cache)}",
        flush=True,
    )
    if not miss_samples:
        print("[CACHE] all records hit cache, skip model inference", flush=True)
        return [item for item in results if item is not None]

    print(f"[模型加载] 开始加载模型：{model_path} | max_seq_len={max_seq_len}", flush=True)

    # tokenizer（仅用于统计 tokens，不影响推理）
    tokenizer = None
    if enable_token_stats:
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, use_fast=True)
        except Exception as e:
            print(f"[WARN] tokenizer 加载失败，将跳过 token 统计: {e}")
            tokenizer = None

    # 模型加载计时
    t_load0 = time.time()
    llm = LLM(
        model=model_path,
        trust_remote_code=True,
        dtype="bfloat16",
        gpu_memory_utilization=0.85,
        tensor_parallel_size=tensor_parallel_size,
        max_model_len=max_seq_len,
        enforce_eager=ENFORCE_EAGER,
    )
    _global_llm = llm  # ✅ 保存全局引用，用于信号处理时清理
    t_load1 = time.time()
    print(f"[模型加载] 完成，耗时：{t_load1 - t_load0:.2f}s", flush=True)

    sampling_params = SamplingParams(
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p
    )

    # 统计：只算推理阶段（不含加载）
    total_infer_time = 0.0
    total_infer_reqs = 0
    total_in_tokens = 0
    total_out_tokens = 0

    batch_qps_list = []

    num_miss_samples = len(miss_samples)
    for start_idx in range(0, num_miss_samples, batch_size):
        end_idx = min(start_idx + batch_size, num_miss_samples)
        batch = miss_samples[start_idx:end_idx]
        prompts, in_tok = _prepare_batch_prompts(batch, tokenizer, max_seq_len)

        t0 = time.time()
        try:
            outputs = llm.generate(prompts, sampling_params)
            output_items = [
                (x, outputs[i] if i < len(outputs) else None, None)
                for i, x in enumerate(batch)
            ]
        except Exception as batch_exc:
            print(
                f"[BATCH_WARN] batch inference failed; fallback to single-row mode "
                f"| rows={start_idx}-{end_idx - 1} | error={repr(batch_exc)}",
                flush=True,
            )
            output_items = []
            for row_offset, (x, prompt) in enumerate(zip(batch, prompts)):
                row_index = start_idx + row_offset
                try:
                    single_outputs = llm.generate([prompt], sampling_params)
                    output_items.append((x, single_outputs[0] if single_outputs else None, None))
                except Exception as row_exc:
                    err = repr(row_exc)
                    print(
                        f"[ROW_ERROR] skip bad row | index={row_index} | error={err} "
                        f"| query={_query_for_log(x.get('query', ''))}",
                        flush=True,
                    )
                    output_items.append((x, None, err))
        t1 = time.time()

        batch_time = t1 - t0
        bs = len(batch)
        qps = bs / batch_time if batch_time > 0 else 0.0

        total_infer_time += batch_time
        total_infer_reqs += bs
        batch_qps_list.append(qps)
        total_in_tokens += in_tok

        out_tok = 0
        for x, output, row_error in output_items:
            result_index = int(x.get("_result_index", len(results)))
            if row_error:
                results[result_index] = _make_result_item(
                    x, row_error="single_row_inference_failed", row_error_detail=row_error
                )
                continue
            if output is None:
                results[result_index] = _make_result_item(
                    x,
                    row_error="single_row_inference_failed",
                    row_error_detail="empty model output",
                )
                continue

            raw = output.outputs[0].text if output.outputs else ""
            if tokenizer is not None:
                out_tok += len(tokenizer.encode(raw, add_special_tokens=False))

            parsed = parse_model_json(raw)
            if isinstance(parsed, list):
                parsed = parsed[0] if parsed and isinstance(parsed[0], dict) else {}
            if not isinstance(parsed, dict):
                parsed = {}

            results[result_index] = _make_result_item(x, parsed=parsed)
            cache_key = x.get("_cache_key") or _normalize_cache_query(x.get("query", ""))
            if CACHE_ENABLED and cache_key and parsed.get("购买意向"):
                cache_value = _cache_prediction_from_parsed(parsed)
                query_cache[cache_key] = cache_value
                cache_delta_updates[cache_key] = cache_value
                cache_updates += 1
                if CACHE_SAVE_INTERVAL > 0 and cache_updates % CACHE_SAVE_INTERVAL == 0:
                    _append_query_cache_delta(cache_delta_updates, CACHE_PATH)
                    cache_delta_updates = {}

        total_out_tokens += out_tok

        if bs > 0:
            if tokenizer is None:
                print(
                    f"[进度] miss={end_idx}/{num_miss_samples} | total={cache_hits + end_idx}/{num_samples} "
                    f"| batch={bs} | {batch_time:.2f}s | {qps:.2f} req/s", flush=True
                )
            else:
                in_tps = in_tok / batch_time if batch_time > 0 else 0.0
                out_tps = out_tok / batch_time if batch_time > 0 else 0.0
                print(
                    f"[进度] miss={end_idx}/{num_miss_samples} | total={cache_hits + end_idx}/{num_samples} "
                    f"| batch={bs} | {batch_time:.2f}s | "
                    f"QPS={qps:.2f} | in={in_tps:.0f} tok/s | out={out_tps:.0f} tok/s", flush=True
                )

    _append_query_cache_delta(cache_delta_updates, CACHE_PATH)
    print(
        f"[CACHE] summary | hits={cache_hits} | misses={num_miss_samples} "
        f"| updates={cache_updates} | entries={len(query_cache)}", flush=True
    )

    print("\n========== 推理性能汇总（不含模型加载） ==========")
    if total_infer_reqs > 0 and total_infer_time > 0:
        avg_qps = total_infer_reqs / total_infer_time
        avg_sec_per_req = total_infer_time / total_infer_reqs
        print(f"推理总请求数      : {total_infer_reqs}")
        print(f"推理总耗时        : {total_infer_time:.2f}s")
        print(f"平均 QPS          : {avg_qps:.2f} req/s")
        print(f"平均耗时(秒/条)   : {avg_sec_per_req:.6f}s")
        if tokenizer is not None:
            print(f"总输入 tokens      : {total_in_tokens}")
            print(f"总输出 tokens      : {total_out_tokens}")
            print(f"平均输入 tok/s     : {total_in_tokens / total_infer_time:.0f}")
            print(f"平均输出 tok/s     : {total_out_tokens / total_infer_time:.0f}")

        arr = np.array(batch_qps_list, dtype=np.float64)
        print("\n========== Batch QPS 抖动 ==========")
        print(f"batch 数          : {len(batch_qps_list)}")
        print(
            f"QPS p50/p90/p99   : {np.percentile(arr, 50):.2f} / "
            f"{np.percentile(arr, 90):.2f} / {np.percentile(arr, 99):.2f}"
        )
        print(f"QPS min/max       : {arr.min():.2f} / {arr.max():.2f}")
    else:
        print("[WARN] 无推理数据或耗时为 0，无法统计。")

    return [item for item in results if item is not None]


# ===========================
# 5. CLI：读 JSON/CSV → 跑预测 → 输出 JSON（list）
# ===========================
def parse_args():
    """解析命令行参数。"""
    """提供该接口的核心处理能力。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="+", help="多个输入文件路径（json/csv/txt），用空格分隔")
    parser.add_argument("--outputs", nargs="+", required=False, help="多个输出文件路径（数量需与inputs一致）")
    parser.add_argument("--output", required=False, help="输出 JSON 文件路径（未使用；保留参数兼容）")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--max-seq-len", type=int, default=8192)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--tp-size", type=int, default=1)
    return parser.parse_args()


def main():
    """执行命令行推理流程。"""
    """提供该接口的核心处理能力。"""
    args = parse_args()
    if not args.inputs:
        raise ValueError("必须同时指定 --inputs ")

    if args.outputs is None:
        outputs = [derive_output_path(p, prefix="output_") for p in args.inputs]
    else:
        if len(args.inputs) != len(args.outputs):
            raise ValueError(f"--inputs 数量({len(args.inputs)}) 必须等于 --outputs 数量({len(args.outputs)})")
        outputs = args.outputs

    for in_path, out_path in zip(args.inputs, outputs):
        print("=" * 80)
        print(f"输入：{in_path}")
        print(f"输出：{out_path}")

        lower = in_path.lower()
        records: List[Dict[str, Any]] = []

        if lower.endswith(".json"):
            with open(in_path, "r", encoding="utf-8") as f:
                data_obj = json.load(f)

            # 情况1：品牌分组 dict
            if isinstance(data_obj, dict):
                for brand, items in data_obj.items():
                    if not isinstance(items, list):
                        continue
                    for it in items:
                        if not isinstance(it, dict):
                            continue
                        q = (it.get("query") or "").strip()
                        if not q:
                            continue
                        # ✅ day 字段可选，默认为 1
                        day = it.get("day")
                        if day is None or day == "":
                            day = 1
                        records.append({
                            "brand": str(brand),
                            "day": day,
                            "query": q,
                            "mobile_md5": it.get("mobile_md5", ""),
                            "mobile": it.get("mobile", ""),
                        })

            # 情况2：顶层 list（自动解析）
            elif isinstance(data_obj, list):
                records = []
                for it in data_obj:
                    if not isinstance(it, dict):
                        continue

                    # 2.1 简化 list 格式：只需 query 即可，brand/day 可选
                    #    [{"mobile": xxx, "query": "xxx", "day": 20260301}, ...]
                    if "query" in it:
                        q = (it.get("query") or "").strip()
                        if not q:
                            continue
                        brand = (it.get("brand") or "UNKNOWN").strip()
                        day = it.get("day")
                        if day is None or day == "":
                            day = 1
                        mobile = it.get("mobile")
                        if mobile is not None:
                            mobile = str(mobile).strip()
                        else:
                            mobile = ""
                        records.append({
                            "brand": str(brand),
                            "day": day,
                            "query": q,
                            "mobile_md5": (it.get("mobile_md5") or "").strip(),
                            "mobile": mobile,
                        })
                        continue

                    # 2.2 旧结构：[{query_info:[{query, query_type}, ...]}]
                    if "query_info" in it and isinstance(it.get("query_info"), list) and it["query_info"]:
                        q = (it["query_info"][0].get("query") or "").strip()
                        if not q:
                            continue
                        brand = str(it.get("brand") or "UNKNOWN")
                        day = it.get("day")
                        if day is None or day == "":
                            day = 1
                        records.append({
                            "brand": brand,
                            "day": day,
                            "query": q,
                            "mobile_md5": it.get("mobile_md5", ""),
                            "mobile": it.get("mobile", ""),
                        })
                        continue

                if not records:
                    raise ValueError("list JSON 未能解析为 records（需要 query 字段）")
            else:
                raise ValueError("不支持的 JSON 顶层结构（必须是 dict 或 list）")

        elif lower.endswith(".csv"):
            records = load_records_from_car_csv(in_path)

        elif lower.endswith(".txt"):
            raise ValueError("TXT 版本暂未按 brand/day/mobile 适配，请用 JSON 分组格式或 CSV")

        else:
            raise ValueError("不支持的文件类型")

        results = run_inference(
            records=records,
            model_path=args.model_path,
            batch_size=args.batch_size,
            max_seq_len=args.max_seq_len,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            tensor_parallel_size=args.tp_size,
        )

        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)

        print(f"结果已写入：{out_path} | 条数={len(results)}")


if __name__ == "__main__":
    main()
