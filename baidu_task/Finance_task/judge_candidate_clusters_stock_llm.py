#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Use local vLLM to judge whether candidate query clusters are stock-related."""

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List


def build_prompt(cluster_id: int, examples: List[str], max_examples: int) -> str:
    query_lines = "\n".join(f"- {q}" for q in examples[:max_examples])
    return f"""任务：判断一个金融检索 query 簇是否与“股票/A股/港股/美股/个股/股吧/股票行情/选股/买卖股票/ST/新股/上市公司/股票代码/证券市场”直接相关。

请注意：
1. 股票相关包括：个股、股票代码、股吧、股票行情、股票涨跌、目标价、上市公司、A股/港股/美股、ST、新股、证券交易、券商股票服务等。
2. 非股票相关包括：黄金、外汇、期货、基金、ETF、债券、银行利率、保险、贷款、数字货币、贵金属平台、开户平台、财经泛资讯，但没有股票/个股/证券市场语义。
3. 如果簇里既有股票又有非股票，以主要语义为准。
4. 只输出一个 JSON，不要输出解释、代码块或多余文字。

簇信息：
- cluster_id: {cluster_id}
- cluster_size: {len(examples)}

代表 query：
{query_lines}

输出格式：
{{"cluster_id": {cluster_id}, "is_stock_related": 0或1, "category": "股票相关/非股票相关/混合", "reason": "20字以内原因"}}
"""


def build_chat_prompt(tokenizer: Any, cluster_id: int, examples: List[str], max_examples: int) -> str:
    messages = [
        {
            "role": "system",
            "content": "你是金融 query 簇分类器。禁止输出思考过程、代码块或额外文字，只输出合法 JSON。",
        },
        {"role": "user", "content": build_prompt(cluster_id, examples, max_examples)},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def parse_json(raw: str, cluster_id: int) -> Dict[str, Any]:
    text = (raw or "").strip()
    candidates = []
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    candidates.append(text)
    match = re.search(r"\{[\s\S]*\}", text)
    if match:
        candidates.append(match.group(0))
    for candidate in candidates:
        try:
            obj = json.loads(candidate)
            is_stock = obj.get("is_stock_related", 0)
            try:
                is_stock = int(is_stock)
            except Exception:
                is_stock = 1 if str(is_stock).strip() in {"是", "true", "True", "股票相关"} else 0
            return {
                "cluster_id": int(obj.get("cluster_id", cluster_id)),
                "is_stock_related": 1 if is_stock == 1 else 0,
                "category": str(obj.get("category", "")).strip(),
                "reason": str(obj.get("reason", "")).strip(),
                "parse_ok": True,
            }
        except Exception:
            continue
    return {
        "cluster_id": cluster_id,
        "is_stock_related": 0,
        "category": "解析失败",
        "reason": "解析失败",
        "parse_ok": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="/ssd3/qianxiyu/task/Finance_task/condidate_clusters_20260609.json")
    parser.add_argument("--output", default="/ssd3/qianxiyu/task/Finance_task/candidate_cluster_eval_20260609/cluster_stock_related_llm.json")
    parser.add_argument("--model", default="/ssd3/qianxiyu/Qwen3-30B-A3B-Instruct-2507")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--tp-size", type=int, default=2)
    parser.add_argument("--max-examples", type=int, default=30)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    args = parser.parse_args()

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    clusters = json.loads(Path(args.input).read_text(encoding="utf-8"))
    print(f"读取候选簇: {len(clusters)}")

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    stop_token_ids = [im_end_id] if isinstance(im_end_id, int) and im_end_id >= 0 else None

    prompts = [
        build_chat_prompt(tokenizer, idx, cluster.get("examples") or [], args.max_examples)
        for idx, cluster in enumerate(clusters)
    ]

    llm = LLM(
        model=args.model,
        trust_remote_code=True,
        dtype="bfloat16",
        device="cuda",
        enforce_eager=True,
        gpu_memory_utilization=args.gpu_memory_utilization,
        tensor_parallel_size=args.tp_size,
        disable_async_output_proc=True,
        enable_prefix_caching=True,
        max_model_len=args.max_model_len,
        max_num_seqs=args.batch_size,
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results = []
    start_time = time.time()
    sampling = SamplingParams(max_tokens=96, temperature=0.0, top_p=1.0, stop_token_ids=stop_token_ids)
    for start in range(0, len(prompts), args.batch_size):
        end = min(start + args.batch_size, len(prompts))
        batch_outputs = llm.generate(prompts[start:end], sampling)
        for offset, out in enumerate(batch_outputs):
            cluster_id = start + offset
            raw = out.outputs[0].text.strip() if out.outputs else ""
            parsed = parse_json(raw, cluster_id)
            examples = clusters[cluster_id].get("examples") or []
            results.append({
                "cluster_id": cluster_id,
                "cluster_size": len(examples),
                "examples": examples[:50],
                "raw_output": raw,
                **parsed,
            })
        elapsed = time.time() - start_time
        print(f"[进度] {end}/{len(prompts)} | 耗时 {elapsed:.1f}s")

    stock_count = sum(r["is_stock_related"] == 1 for r in results)
    parse_fail = sum(not r["parse_ok"] for r in results)
    size100_stock = sum(r["is_stock_related"] == 1 and r["cluster_size"] > 100 for r in results)
    result_obj = {
        "input": args.input,
        "model": args.model,
        "total_clusters": len(results),
        "stock_related_count": stock_count,
        "parse_fail_count": parse_fail,
        "size_gt_100_stock_related_count": size100_stock,
        "results": results,
    }
    output_path.write_text(json.dumps(result_obj, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"股票相关簇: {stock_count}/{len(results)}")
    print(f"size>100 且股票相关簇: {size100_stock}")
    print(f"解析失败: {parse_fail}")
    print(f"写入: {output_path}")


if __name__ == "__main__":
    main()
