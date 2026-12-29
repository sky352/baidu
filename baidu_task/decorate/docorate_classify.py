#!/usr/bin/env python
# -*- coding: utf-8 -*-
import json
import argparse
import time
from typing import List, Dict, Any
from copy import deepcopy
from vllm import LLM, SamplingParams
import os
from transformers import AutoTokenizer
import numpy as np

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

# ===========================
# 1. 加载数据：输入必须是 list
# ===========================

def load_data(input_files: List[str]) -> List[Dict[str, Any]]:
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
                "mobile_md5": it.get("mobile_md5", ""),
                # 如果你有明文手机号字段（比如 mobile），这里就能带上
                "mobile": it.get("mobile", ""),
            })
    return records


import csv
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
    读取字段包含 day,mobile_md5,brand,query,(可选 mobile/意图) 的 CSV
    输出 records: [{brand, day, query, mobile_md5, mobile, 意图}]
    """
    records = []
    with open(input_path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            q = (row.get("query") or "").strip()
            brand = (row.get("brand") or "").strip()
            day = (row.get("day") or "").strip()
            if not q or not brand or not day:
                continue

            # day 转成 int（你后面去重判断用到了 day）
            try:
                day_int = int(day)
            except Exception:
                # 如果 day 不是数字，就跳过或改成 0
                continue

            records.append({
                "brand": brand,
                "day": day_int,
                "query": q,
                "mobile_md5": (row.get("mobile_md5") or "").strip(),
                "mobile": (row.get("mobile") or "").strip(),   # CSV 没有就空
                "意图": (row.get("意图") or "").strip(),        # 可选：把原始意图也带上
                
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
# 2. 构造 Prompt（你那一套规则）
# ===========================
def build_prompt(query: str) -> str:
    query = (query or "").strip()
    user_query_block = f"查询1：{query}"

    prompt = f"""
你是装修线索分类助手。请根据用户查询的真实意图判断其装修阶段，主要识别新房装修、毛坯房装修、老房/旧房整体翻新相关人群。核心关注收房验房、设计与预算、旧房评估、方案预算，以及由此进入装修服务选择的人群。不要机械依赖单个词，要结合查询对象、需求完整度和行动意图判断。

    用户画像参考：新房业主、期房/现房业主、旧房翻新业主；25-50岁为主，关注装修规划、装修服务选择、预算报价、收房验房、旧房翻新评估等。

    分类规则：
    1. 装修启动期：必须明确有整套住宅装修、新房/毛坯房装修、老房/旧房整体翻新、全屋方案、装修流程、整体预算、装修风格、装修方式、旧房状况评估、翻新范围、注意事项等整体规划意图；重点是“整套房准备怎么装”，还没有明显进入服务方选择。若查询只关注某一个局部对象、单项材料、单项服务、施工工艺、施工节点、施工工种、尺寸标准、价格参数、环保治理或入住安全，即使出现“装修”二字，也不算启动期——这些属于单项材料、施工环节、局部问题或装修后处理。只有当 query 同时明确表达整套装修、整体翻新、全屋预算、装修流程或整体方案规划时，才允许归入装修启动期。
    2. 装修决策期：已经明确要找家庭装修服务，正在比较装修公司、设计师、整装/全包/半包方案、设计方案、方案预算、报价明细、口碑、案例、合同、量房评估或咨询预约等；重点是“找谁装、多少钱、是否要咨询下单”，且目标必须是整套住宅装修或整体翻新服务。只要查询明确指向装修公司名称、排名、评价、联系方式或预约等，就属于决策期，不应归入前置期或启动期。仅关注除甲醛、防水、保洁、检测等单项服务公司选择，不算决策期，归入装修中后期用户。
    3. 装修前置期：查询字面必须明确出现房屋交付、收房、验房、毛坯房验收、新房交付、拿钥匙、装修钥匙/正式钥匙等装修前动作；重点是“房子即将可装修”。不准推测——仅凭"到家了""看房""房屋质量鉴定""甲醛检测""可以入住""装修时间""扰民""钢筋""水泥""施工""验收规程""装饰城""大门""玄关""水泥墩""三通一平"等词，不可推测用户处于收房验房节点。不要仅凭房产平台（安居客、贝壳、链家等）推测为前置期，房产平台不等于处于收房验房节点；仅查询"贝壳"等房产平台名称，不视为前置期。查询装修公司或其他整装服务选择类的，不属于前置期。如果同时出现设计预算、旧房评估、整体装修规划或服务选择意图，归入装修启动期用户或装修决策期用户。
    4. 装修中后期：关注具体施工环节、主材建材、材料品牌、厂家、官网、联系方式、家具家电、软装搭配或单项材料价格；重点是“已经进入材料/施工/采购阶段”，不作为装修前期目标线索。
    5. 局部维修改造：只解决单点问题或局部空间，不是整套住宅装修或整体翻新；包括维修、安装、补漏、防水、门窗安装、墙面修补、厨房/卫生间单独翻新、局部改造等。
    6. 非装修类别：查询来源和意图可能非常多样，只要不符合以上家庭装修前期、中后期、维修局改相关类别，就归入非装修类别；不要强行解释成装修相关。

    通用判断原则：
    - 优先判断查询主体和真实业务意图，不要因为出现“装修、设计、报价、排名、官网”等泛词就归入前期目标类。
    - 只有整套住宅装修、新房/毛坯房装修、老房/旧房整体翻新、旧房翻新评估、整装/全包装修、装修公司服务选择，才归入装修启动期或装修决策期。
    - 判断启动期时先问：query 是否在讨论“整套房怎么装/整体翻新怎么做”？如果只是某个材料、某个空间、某道工序、某个尺寸、某个工种、某个检测治理、某个施工价格或某个入住问题，不代表整套装修规划；没有明确整套装修、整体翻新、全屋方案、装修流程或整体预算意图时，不要归入装修启动期。
    - 对短 query 和泛化词要保守：不能因为一个词可能出现在装修流程中，就补全为整套装修规划；必须以 query 字面表达出的主体和意图为准。
    - 房产平台（安居客、贝壳、链家等）、找房租房买房、看房咨询、楼盘/小区寻址、商业办公厂房实验室等工装，不属于家庭装修目标线索。房产平台查询不代表用户处于收房验房节点，也不代表要找装修服务，除非查询内容明确涉及收房、验房、交付、拿钥匙等动作。无明确装修前节点、整装意图、施工材料采购或维修局改意图的，归入非装修类别。
    - 房屋质量鉴定、房屋安全检测、第三方检测机构、甲醛浓度/入住安全、开窗通风、装修施工时间/扰民规定等，不等于装修前置期；没有明确收房、验房、交付、拿钥匙动作时，不要归入装修前置期。
    - 单项建材、材料品牌、厂家官网、联系方式、材料价格、家具家电、软装搭配，归入装修中后期；即使涉及设计、预算或排名，也不要推测为启动期或决策期，除非查询同时明确表达整套装修/整体翻新规划。
    - 单点施工、维修安装、局部翻新、补漏防水等，归入局部维修改造；不要归入装修启动期或装修决策期。
    - 与家庭装修及其上下游阶段无关的查询，或无法判断为装修相关的各种来源 query，归入非装修类别；不要强行归入装修中后期。
    - 优先级：装修决策期 > 装修启动期 > 装修前置期 > 装修中后期 > 局部维修改造 > 非装修类别。

    待判断查询：
    {query}

    输出：
    {{"category":"装修决策期","reason":"选择装修服务方"}}

    输出约束：
    category 只能是以下 6 个标签之一：装修启动期、装修决策期、装修前置期、装修中后期、局部维修改造、非装修类别。
    reason 用一句中文说明依据，30字以内。
"""
    return prompt

# ===========================
# 3. 解析模型输出 JSON
# ===========================
def parse_model_json(text: str) -> dict:
    """›
    解析模型输出为 JSON：
    1) 直接 json.loads
    2) json_repair 修复后再 loads
    3) 从文本中抽取 { ... } 候选块（你原来的逻辑）
       - 对每个候选块先 loads，不行再 repair+loads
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
        # repair_json 可能返回字符串，也可能返回对象（取决于版本参数），这里按字符串处理
        return json.loads(repaired)
    except Exception:
        pass

    # 3) 抽取所有 {...} 候选（你原来的括号深度法）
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
                    candidates.append(cleaned[start_idx:i+1])
                    start_idx = None

    if not candidates:
        return {}

    valid_labels = {"装修启动期", "装修决策期", "装修前置期", "装修中后期", "局部维修改造", "非装修类别"}
    valid_objects = []
    fallback_objects = []
    for cand in candidates:
        obj = None
        try:
            obj = json.loads(cand)
        except Exception:
            try:
                from json_repair import repair_json
                repaired = repair_json(cand, return_objects=False)
                obj = json.loads(repaired)
            except Exception:
                obj = None
        if not isinstance(obj, dict):
            continue
        category = obj.get("category") or obj.get("装修阶段") or obj.get("分类结果") or obj.get("阶段")
        reason = obj.get("reason") or obj.get("判断理由") or obj.get("理由")
        if category in valid_labels and reason:
            valid_objects.append(obj)
        else:
            fallback_objects.append(obj)

    if valid_objects:
        return valid_objects[0]
    if fallback_objects:
        return fallback_objects[0]
    return {}


DECORATION_STAGE_LABELS = {"装修启动期", "装修决策期", "装修前置期", "装修中后期", "局部维修改造", "非装修类别"}
STAGE_ALIASES = {
    "装修启动期用户": "装修启动期",
    "装修决策期用户": "装修决策期",
    "装修前置期用户": "装修前置期",
    "装修中后期用户": "装修中后期",
    "维修/局部改造用户": "局部维修改造",
    "局部维修/改造": "局部维修改造",
    "维修局部改造": "局部维修改造",
}


def fallback_decoration_result(query: str) -> dict:
    query = str(query or "")
    if any(word in query for word in ["装修公司", "装饰公司", "装修报价", "量房", "全包装修", "半包装修", "装修合同", "设计师"]):
        return {"装修阶段": "装修决策期", "判断理由": "涉及装修服务选择"}
    if any(word in query for word in ["收房", "交房", "验房", "拿钥匙", "交付验收"]):
        return {"装修阶段": "装修前置期", "判断理由": "涉及收房验房准备"}
    if any(word in query for word in ["漏水", "返潮", "裂纹", "怎么处理", "怎么修", "维修", "补漏", "修补", "更换", "切割"]):
        return {"装修阶段": "局部维修改造", "判断理由": "具体局部维修处理"}
    if any(word in query for word in ["材料", "瓷砖", "乳胶漆", "腻子", "水管", "地板", "甲醛", "窗台", "自流平", "美缝", "吊顶"]):
        return {"装修阶段": "装修中后期", "判断理由": "涉及材料施工或入住处理"}
    if any(word in query for word in ["装修", "装潢", "全屋", "新房", "旧房", "毛坯房", "翻新", "风格", "预算"]):
        return {"装修阶段": "装修启动期", "判断理由": "涉及整体装修规划"}
    return {"装修阶段": "非装修类别", "判断理由": "未体现装修阶段意图"}


def normalize_decoration_result(parsed: dict, query: str = "") -> dict:
    if not isinstance(parsed, dict):
        return fallback_decoration_result(query)

    stage = (
        parsed.get("category")
        or parsed.get("装修阶段")
        or parsed.get("新车购买意向")
        or parsed.get("分类结果")
        or parsed.get("阶段")
        or ""
    )
    reason = parsed.get("reason") or parsed.get("判断理由") or parsed.get("理由") or ""
    stage = STAGE_ALIASES.get(stage, stage)

    if stage not in DECORATION_STAGE_LABELS:
        for label in DECORATION_STAGE_LABELS | set(STAGE_ALIASES):
            if label not in parsed:
                continue
            value = parsed.get(label)
            if isinstance(value, str) and (value in DECORATION_STAGE_LABELS or value in STAGE_ALIASES):
                stage = STAGE_ALIASES.get(value, value)
            else:
                stage = STAGE_ALIASES.get(label, label)
                if not reason and isinstance(value, str):
                    reason = value[:50]
            break

    if stage not in DECORATION_STAGE_LABELS or not reason:
        fallback = fallback_decoration_result(query)
        if stage not in DECORATION_STAGE_LABELS:
            stage = fallback["装修阶段"]
        if not reason:
            reason = fallback["判断理由"]
    return {"装修阶段": stage, "判断理由": reason}


# ===========================
# 4. 按query粒度预测：返回一个 list
# ===========================
def run_inference(
    records: List[Dict[str, Any]],
    model_path: str,
    batch_size: int = 16,
    max_tokens: int = 128,
    temperature: float = 0.0,
    top_p: float = 1.0,
    tensor_parallel_size: int = 1,
    enable_token_stats: bool = True,   # 是否统计 tokens（会稍慢一点）
) -> List[Dict[str, Any]]:
    # 去重：按 (brand, day, query, mobile_md5) 去重
    seen = set()
    samples = []
    for r in records:
        brand = (r.get("brand") or "").strip()
        query = (r.get("query") or "").strip()
        day = r.get("day")
        mobile_md5 = r.get("mobile_md5", "")
        if not brand or not query or not day:
            continue
        key = (brand, day, query, mobile_md5)
        if key in seen:
            continue
        seen.add(key)
        samples.append(r)

    num_samples = len(samples)
    print(f"共 {num_samples} 条记录，batch={batch_size}")
    print(f"加载模型：{model_path}")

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
        max_model_len=4096,
        enforce_eager=True,
    )
    t_load1 = time.time()
    print(f"模型加载耗时：{t_load1 - t_load0:.2f}s")

    sampling_params = SamplingParams(
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p
    )

    results: List[Dict[str, Any]] = []

    # 统计：只算推理阶段（不含加载）
    total_infer_time = 0.0
    total_infer_reqs = 0
    total_in_tokens = 0
    total_out_tokens = 0

    # batch 级别统计（看抖动）
    batch_qps_list = []
    batch_time_list = []
    batch_in_tok_list = []
    batch_out_tok_list = []

    for start_idx in range(0, num_samples, batch_size):
        end_idx = min(start_idx + batch_size, num_samples)
        batch = samples[start_idx:end_idx]
        user_prompts = [build_prompt(x["query"]) for x in batch]
        if tokenizer is not None and hasattr(tokenizer, "apply_chat_template"):
            prompts = [
                tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for prompt in user_prompts
            ]
        else:
            prompts = user_prompts

        # 统计输入 token
        in_tok = 0
        if tokenizer is not None:
            # 批量 tokenize 更快
            enc = tokenizer(prompts, add_special_tokens=True, padding=False, truncation=False)
            in_tok = sum(len(ids) for ids in enc["input_ids"])

        # 只统计 generate 耗时
        t0 = time.time()
        outputs = llm.generate(prompts, sampling_params)
        t1 = time.time()

        batch_time = t1 - t0
        bs = len(batch)
        qps = bs / batch_time if batch_time > 0 else 0.0

        total_infer_time += batch_time
        total_infer_reqs += bs
        batch_qps_list.append(qps)
        batch_time_list.append(batch_time)
        batch_in_tok_list.append(in_tok)

        # 解析 + 统计输出 token
        out_tok = 0
        for i, output in enumerate(outputs):
            raw = output.outputs[0].text if output.outputs else ""
            if tokenizer is not None:
                out_tok += len(tokenizer.encode(raw, add_special_tokens=False))
            parsed = parse_model_json(raw)
            if isinstance(parsed, list):
                parsed = parsed[0] if parsed and isinstance(parsed[0], dict) else {}
            x = batch[i]
            normalized = normalize_decoration_result(parsed, x.get("query", ""))
            results.append({
                "md5号码": x.get("mobile", ""),
                "品牌": x.get("brand", ""),
                "query": x.get("query", ""),
                "时间": x.get("day", ""),
                "装修阶段": normalized.get("装修阶段", ""),
                "判断理由": normalized.get("判断理由", ""),
                "raw_output": raw,
            })

        batch_out_tok_list.append(out_tok)
        total_in_tokens += in_tok
        total_out_tokens += out_tok
        if bs > 0:
            # 每 batch 输出一行对齐日志
            if tokenizer is None:
                print(f"[进度] {end_idx}/{num_samples} | batch={bs} | {batch_time:.2f}s | {qps:.2f} req/s")
            else:
                in_tps = in_tok / batch_time if batch_time > 0 else 0.0
                out_tps = out_tok / batch_time if batch_time > 0 else 0.0
                print(f"[进度] {end_idx}/{num_samples} | batch={bs} | {batch_time:.2f}s | "
                      f"QPS={qps:.2f} | in={in_tps:.0f} tok/s | out={out_tps:.0f} tok/s")

    # 全局汇总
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

        # 抖动统计（p50/p90/p99）
        arr = np.array(batch_qps_list, dtype=np.float64)
        print("\n========== Batch QPS 抖动 ==========")
        print(f"batch 数          : {len(batch_qps_list)}")
        print(f"QPS p50/p90/p99   : {np.percentile(arr,50):.2f} / {np.percentile(arr,90):.2f} / {np.percentile(arr,99):.2f}")
        print(f"QPS min/max       : {arr.min():.2f} / {arr.max():.2f}")
    else:
        print("[WARN] 无推理数据或耗时为 0，无法统计。")

    return results

# ===========================
# 5. CLI：读 JSON → 跑预测 → 输出 JSON（list）
# ===========================
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="+", help="多个输入文件路径（json/csv/txt），用空格分隔")
    parser.add_argument("--outputs", nargs="+",required=False, help="多个输出文件路径（数量需与inputs一致）")
    parser.add_argument("--output", required=False, help="输出 JSON 文件路径，内容是 list，每个元素多一个 prediction 字段")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--tp-size", type=int, default=1)
    return parser.parse_args()

def main():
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
        records = []
        data_obj = None
        if lower.endswith(".json"):
            with open(in_path, "r", encoding="utf-8") as f:
                data_obj = json.load(f)

            if isinstance(data_obj, dict):
                records = []
                # 直接用拍平逻辑（不用重复读文件）
                for brand, items in data_obj.items():
                    if not isinstance(items, list):
                        continue
                    for it in items:
                        q = (it.get("query") or "").strip()
                        day = it.get("day")
                        if not q or not day:
                            continue
                        records.append({
                            "brand": str(brand),
                            "day": day,
                            "query": q,
                            "mobile_md5": it.get("mobile_md5", ""),
                            "mobile": it.get("mobile", ""),
                        })
            elif isinstance(data_obj, list):
                # 兼容你旧的 list 格式（如果还要用）
                # 这里你原来是 query_info 结构，不同；建议你以后统一 records
                raise ValueError("检测到 list JSON，但你的新需求是品牌分组 dict；请确认输入格式。")
            else:
                raise ValueError("不支持的 JSON 顶层结构")

        elif lower.endswith(".csv"):
            records = load_records_from_car_csv(in_path)
        elif lower.endswith(".txt"):
            raise ValueError("TXT 版本暂未按 brand/day/mobile 适配，请用 JSON 分组格式")
        else:
            raise ValueError("不支持的文件类型")

        results = run_inference(
            records=records,
            model_path=args.model_path,
            batch_size=args.batch_size,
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
