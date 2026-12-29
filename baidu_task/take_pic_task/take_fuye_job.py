#!/usr/bin/env python
# -*- coding: utf-8 -*-
import json
import argparse
import time
from typing import List, Dict, Any
from copy import deepcopy
from vllm import LLM, SamplingParams
import os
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
def expand_input_paths(path: str) -> List[str]:
    """
    如果是文件，直接返回 [path]
    如果是目录，返回该目录下所有 .json/.csv/.txt 文件（非递归）
    """
    if os.path.isfile(path):
        return [path]

    if os.path.isdir(path):
        files = []
        for name in os.listdir(path):
            full_path = os.path.join(path, name)
            if os.path.isfile(full_path) and name.lower().endswith((".json", ".csv", ".txt")):
                files.append(full_path)
        if not files:
            raise ValueError(f"目录 {path} 下没有可用的 json/csv/txt 文件")
        return sorted(files)

    raise ValueError(f"路径不存在：{path}")
# ===========================
# 2. 构造 Prompt（你那一套规则）
# ===========================
def build_prompt(query: str) -> str:
    query = (query or "").strip()
    user_query_block = f"查询1：{query}"

    prompt = f"""
# 角色设定
你是一个资深的数据分析师，擅长通过用户搜索行为判断其是否存在副业、兼职或变现动机。你能够区分“泛好奇 / 吃瓜”和“真实变现意向”。

# 任务目标
根据用户的搜索 query，判断其是否对【副业 / 兼职 / 个人变现 / 赚钱项目】存在明确或潜在意图。

# 背景知识
1. 常见副业 / 变现类型包括：
   - 内容变现（图文 / 视频 / 自媒体）
   - 技能接单（设计、剪辑、写作、配音、AI）
   - AI 副业（AI 作图、AI 写作、AI 接单）
   - 电商 / 带货 / 私域
   - 平台型副业（小红书、抖音、B站、公众号、知乎等）

# 判断逻辑（按优先级依次判断）

1.【最高优先级：直接赚钱 / 副业词】
   - query 中出现以下任一关键词：
     副业、兼职、赚钱、变现、搞钱、增加收入、接单、私活、
     月入、收入来源、项目、能不能挣钱
     → 判定为“有意图”。

2.【“平台 + 收入 / 变现”组合】
   - 出现：
     小红书赚钱吗、抖音副业、公众号变现、B站接单、
     AI 能不能赚钱
     → 判定为“有意图”。

3.【学习某技能 + 目的偏向赚钱】
   - 出现：
     学XX能赚钱吗、学XX接单、学XX副业、靠XX赚钱
     即使是“还没开始”，也视为变现探索
     → 判定为“有意图”。

4.【成本 / 回报 / 风险评估】
   - 出现：
     投入多少、多久回本、靠谱吗、割韭菜吗、风险大吗
     → 属于典型副业决策期，“有意图”。

5.【项目制 / 路线型问题】
   - 出现：
     新手怎么做副业、副业路径、副业流程、起步方案、
     一个人能做的副业
     → 判定为“有意图”。

6.【纯资讯 / 吃瓜 / 讨论 → 无意图】
   - 仅讨论：
     某人靠XX赚了多少钱、新闻报道、别人案例
     且没有“我怎么做 / 能不能做 / 怎么开始”
     → 判定为“无意图”。

7.【概念解释 ≠ 副业意图】
   - 仅问：
     什么是副业、什么是被动收入
     且没有个人行动倾向 → “无意图”。
# 输入数据
以下是用户的一系列 query（每行一个）：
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
    return prompt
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
# 3. 解析模型输出 JSON
# ===========================
def parse_model_json(text: str) -> Dict[str, str]:
    """
    从模型输出中尽量提取 JSON；失败则返回空字段。
    同时处理可能的 ```json 代码块。
    """
    if not text:
        return {"意图": ""}

    cleaned = text.strip()

    # 去掉可能的 ```json / ``` 包裹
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
            return {
                "意图": data.get("是否有意图", ""),
            }
    except Exception:
        pass

    return {"意图": ""}
# ===========================
# 4. 按query粒度预测：返回一个 list
# ===========================
def run_inference(
    data: List[Dict[str, Any]],
    model_path: str,
    batch_size: int = 16,
    max_tokens: int = 128,
    temperature: float = 0.0,
    top_p: float = 1.0,
    tensor_parallel_size: int = 1,
) -> List[Dict[str, Any]]:

    # 1) 展开成 query 粒度 + 去重 (query_type, query)
    seen = set()
    query_samples: List[Dict[str, Any]] = []
    for sample in data:
        for qi in sample.get("query_info", []):
            query = (qi.get("query") or "").strip()
            query_type = (qi.get("query_type") or "").strip()
            if not query or not query_type:
                continue

            key = (query_type, query)
            if key in seen:
                continue
            seen.add(key)

            # 只保留必要字段（避免把一堆无用字段带着跑）
            query_samples.append({
                "query": query,
                "query_type": query_type,
            })

    num_samples = len(query_samples)
    print(f"共 {num_samples} 条去重后的 query，batch={batch_size}")
    print(f"加载模型：{model_path}")

    llm = LLM(
        model=model_path,
        trust_remote_code=True,
        dtype="bfloat16",
        gpu_memory_utilization=0.85,
        tensor_parallel_size=tensor_parallel_size,
    )

    sampling_params = SamplingParams(
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p
    )

    results: List[Dict[str, Any]] = []

    for start_idx in range(0, num_samples, batch_size):
        end_idx = min(start_idx + batch_size, num_samples)
        batch = query_samples[start_idx:end_idx]

        prompts = [build_prompt(x["query"]) for x in batch]
        outputs = llm.generate(prompts, sampling_params)

        for i, output in enumerate(outputs):
            raw = output.outputs[0].text if output.outputs else ""
            parsed = parse_model_json(raw)

            qi = batch[i]
            results.append({
                "query": qi["query"],
                "query_type": qi["query_type"],
                "prediction": {
                    "raw_output": raw,
                    "是否有意图": parsed.get("意图", ""),
                }
            })

        print(f"[进度] {end_idx}/{num_samples}")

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
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--tp-size", type=int, default=1)
    return parser.parse_args()

def main():
    args = parse_args()
    if not args.inputs:
      raise ValueError("必须指定 --inputs")

    for in_path in args.inputs:
      input_files = expand_input_paths(in_path)

      for file_path in input_files:
        out_path = derive_output_path(file_path)  # ✅ 注意这里用 file_path

        print("=" * 80)
        print(f"输入：{file_path}")
        print(f"输出：{out_path}")

        data = []
        lower = file_path.lower()
        if lower.endswith(".csv"):
            data.extend(load_data_from_csv(file_path))
        elif lower.endswith(".txt"):
            data.extend(load_data_from_txt(file_path))
        else:
            data.extend(load_data([file_path]))

        results = run_inference(
            data=data,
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
