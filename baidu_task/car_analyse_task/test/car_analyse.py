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
import csv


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
# 1. 加载数据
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
                continue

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
    query = (query or "").strip()
    user_query_block = f"查询1：{query}"

    prompt = f"""
你是一名汽车营销场景下的用户意向识别专家。
请根据用户搜索 query 的含义，将每条 query 判定为以下四类之一：
分类说明：
1. 已购车人群
    *明确体现车辆已在使用中（如“我的车”“用着”“开了一段时间”）
    *涉及车辆设置、功能操作（询问车辆支不支持具体功能的算中购买意向）、系统使用、账号登录
    *涉及故障、异响、报警、维修、保养、保险、事故
    *涉及随车物品或车内工具的位置、使用或缺失问题，例如：
    *三角警示牌 / 充电枪 / 随车工具 / 备胎 / 补胎液 / 车内急救包位置
    *体现真实用车体验、吐槽、评价

2. 高购买意向
    * 明确处于购车决策阶段
    * 关注价格（包括二手车）、落地价、优惠、是否值得买
    * 或出现车型/品牌之间的明确决策型直接对比（如“哪个好”“怎么选”）、问区别的算中意向

3. 中购买意向
    * 有明确车型兴趣、关注车辆的具体图片、但仍在评估阶段
    * 关注参数、配置、档次、版本差异、续航、电池选择，功能形态（如车机、座舱、智能系统）等但未体现实际使用行为
    * 未直接询问价格或最终购买决策

4. 低购买意向
    * 泛品牌认知、内容浏览、图片/视频、新闻、股票、市值等
    * 无明显购车或决策信号
    * 不适合外呼

输入
用户搜索 query：{ user_query_block }

输出格式（仅输出 JSON，不要附加说明）
{{
"新车购买意向": "已购车 / 高购买意向 / 中购买意向 / 低购买意向",
"判断理由": "简述触发判断的关键语义，不超过15个字",
}}
"""
    return prompt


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
# 4. 按 query 粒度预测：返回一个 list
# ===========================
def run_inference(
    records: List[Dict[str, Any]],
    model_path: str,
    batch_size: int = 16,
    max_tokens: int = 128,
    temperature: float = 0.0,
    top_p: float = 1.0,
    tensor_parallel_size: int = 1,
    enable_token_stats: bool = True,
) -> List[Dict[str, Any]]:
    # 去重：按 (brand, day, query, mobile_md5) 去重
    seen = set()
    samples = []
    for r in records:
        brand = (r.get("brand") or "").strip()
        query = (r.get("query") or "").strip()
        day = r.get("day")
        mobile_md5 = r.get("mobile", "")

        # ✅ 修改点：不再用 not day（会误杀 day=0）
        if not brand or not query or day is None or day == "":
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

    batch_qps_list = []

    for start_idx in range(0, num_samples, batch_size):
        end_idx = min(start_idx + batch_size, num_samples)
        batch = samples[start_idx:end_idx]
        prompts = [build_prompt(x["query"]) for x in batch]

        # 统计输入 token
        in_tok = 0
        if tokenizer is not None:
            enc = tokenizer(prompts, add_special_tokens=True, padding=False, truncation=False)
            in_tok = sum(len(ids) for ids in enc["input_ids"])

        t0 = time.time()
        outputs = llm.generate(prompts, sampling_params)
        t1 = time.time()

        batch_time = t1 - t0
        bs = len(batch)
        qps = bs / batch_time if batch_time > 0 else 0.0

        total_infer_time += batch_time
        total_infer_reqs += bs
        batch_qps_list.append(qps)
        total_in_tokens += in_tok

        out_tok = 0
        for i, output in enumerate(outputs):
            raw = output.outputs[0].text if output.outputs else ""
            if tokenizer is not None:
                out_tok += len(tokenizer.encode(raw, add_special_tokens=False))

            parsed = parse_model_json(raw)
            if isinstance(parsed, list):
                parsed = parsed[0] if parsed and isinstance(parsed[0], dict) else {}

            x = batch[i]
            results.append({
                "mobile号码": x.get("mobile", ""),
                "品牌": x.get("brand", ""),
                "query": x.get("query", ""),
                "时间": x.get("day", ""),
                "新车购买意向": parsed.get("新车购买意向", ""),
                "判断理由": parsed.get("判断理由", ""),
                # "raw_output": raw,
            })

        total_out_tokens += out_tok

        if bs > 0:
            if tokenizer is None:
                print(f"[进度] {end_idx}/{num_samples} | batch={bs} | {batch_time:.2f}s | {qps:.2f} req/s")
            else:
                in_tps = in_tok / batch_time if batch_time > 0 else 0.0
                out_tps = out_tok / batch_time if batch_time > 0 else 0.0
                print(f"[进度] {end_idx}/{num_samples} | batch={bs} | {batch_time:.2f}s | "
                      f"QPS={qps:.2f} | in={in_tps:.0f} tok/s | out={out_tps:.0f} tok/s")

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
        print(f"QPS p50/p90/p99   : {np.percentile(arr,50):.2f} / {np.percentile(arr,90):.2f} / {np.percentile(arr,99):.2f}")
        print(f"QPS min/max       : {arr.min():.2f} / {arr.max():.2f}")
    else:
        print("[WARN] 无推理数据或耗时为 0，无法统计。")

    return results


# ===========================
# 5. CLI：读 JSON/CSV → 跑预测 → 输出 JSON（list）
# ===========================
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="+", help="多个输入文件路径（json/csv/txt），用空格分隔")
    parser.add_argument("--outputs", nargs="+", required=False, help="多个输出文件路径（数量需与inputs一致）")
    parser.add_argument("--output", required=False, help="输出 JSON 文件路径（未使用；保留参数兼容）")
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
                        day = it.get("day")
                        if not q or day is None or day == "":
                            continue
                        records.append({
                            "brand": str(brand),
                            "day": day,
                            "query": q,
                            "mobile_md5": it.get("mobile_md5", ""),
                            "mobile": it.get("mobile", ""),
                        })

            # 情况2：顶层 list（✅ 新增：自动解析，而不是报错）
            elif isinstance(data_obj, list):
                records = []
                for it in data_obj:
                    if not isinstance(it, dict):
                        continue

                    # 2.1 新 records 结构：[{brand, day, query, mobile_md5, mobile}]
                    if "query" in it and "brand" in it and "day" in it:
                        q = (it.get("query") or "").strip()
                        brand = (it.get("brand") or "").strip()
                        day = it.get("day")
                        if q and brand and (day is not None and day != ""):
                            records.append({
                                "brand": str(brand),
                                "day": day,
                                "query": q,
                                "mobile_md5": it.get("mobile_md5", ""),
                                "mobile": it.get("mobile", ""),
                            })
                        continue

                    # 2.2 旧结构：[{query_info:[{query, query_type}, ...]}]
                    if "query_info" in it and isinstance(it.get("query_info"), list) and it["query_info"]:
                        q = (it["query_info"][0].get("query") or "").strip()
                        if not q:
                            continue

                        # 旧结构可能没 brand/day：给默认值，但不要让 day 被过滤掉
                        brand = str(it.get("brand") or "UNKNOWN")
                        day = it.get("day")
                        if day is None or day == "":
                            day = 1  # ✅ 给个非空默认值，避免被过滤

                        records.append({
                            "brand": brand,
                            "day": day,
                            "query": q,
                            "mobile_md5": it.get("mobile_md5", ""),
                            "mobile": it.get("mobile", ""),
                        })
                        continue

                if not records:
                    raise ValueError("list JSON 未能解析为 records（需要字段 brand/day/query 或 query_info）")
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
