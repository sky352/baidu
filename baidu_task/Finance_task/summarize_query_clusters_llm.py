#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Summarize positive query clusters with local Qwen/vLLM."""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List


def build_cluster_prompt(cluster: Dict[str, Any], max_queries: int) -> str:
    query_lines = []
    for item in cluster.get("top_positive_queries", [])[:max_queries]:
        query_lines.append(
            f"- {item['query']}（pos={item['pos_query_count']}, neg={item['neg_query_count']}, "
            f"pos_users={item['pos_user_count']}, neg_users={item['neg_user_count']}）"
        )
    frequent_lines = []
    for item in cluster.get("frequent_queries", [])[:max_queries]:
        frequent_lines.append(f"- {item['query']}（pos={item['pos_query_count']}, neg={item['neg_query_count']}）")

    return f"""你要分析一个由算法自动聚出来的金融检索 query 簇。这个簇被标记为“正向簇”，因为簇内正负样本 query 比例高于全局正负比例。

任务目标：总结这个簇代表的人群画像，并提炼可落地的判断规则。这里的正样本目标是“用户可能需要股票推荐/选股建议/投顾服务”。

请注意：
1. 不要只复述 query，要抽象出用户行为特征。
2. 要区分“真正有推荐/决策诉求”和“普通资讯浏览/开户/券商通道/公司信息”的误伤。
3. 需要特别判断：这个簇是否能挖掘出类似“股民/散户/亏损/被套/退市/不会选股”这样的泛化人群特征。如果没有，也要明确说没有。
4. 输出必须是 JSON，不要输出代码块，不要输出额外解释。

簇信息：
- cluster_id: {cluster['cluster_id']}
- confidence_lift: {cluster['confidence_lift']}
- pos_query_count: {cluster['pos_query_count']}
- neg_query_count: {cluster['neg_query_count']}
- pos_user_count: {cluster['pos_user_count']}
- neg_user_count: {cluster['neg_user_count']}
- top_terms: {', '.join(cluster.get('top_terms', []))}

正向代表 query：
{chr(10).join(query_lines)}

高频 query：
{chr(10).join(frequent_lines)}

请输出如下 JSON：
{{
  "cluster_id": {cluster['cluster_id']},
  "theme": "一句话主题",
  "crowd_profile": "人群画像，说明这类用户在做什么",
  "positive_signals": ["正向信号1", "正向信号2"],
  "negative_or_noise_signals": ["容易误伤的负样本1", "容易误伤的负样本2"],
  "rules": ["可落地规则1", "可落地规则2"],
  "stockholder_feature": "是否能概括出股民/散户/亏损/被套等泛化特征，不能则写不能",
  "confidence_comment": "结合 lift 和 pos/neg 数量评价可信度"
}}"""


def build_chat_prompt(tokenizer: Any, cluster: Dict[str, Any], max_queries: int) -> str:
    messages = [
        {
            "role": "system",
            "content": "你是金融检索query人群画像分析专家。禁止输出思考过程、代码块或额外文字，只输出一个合法 JSON 对象。",
        },
        {
            "role": "user",
            "content": build_cluster_prompt(cluster, max_queries=max_queries),
        },
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def safe_generate_batch(
    llm: Any,
    prompts: List[str],
    init_max_tokens: int,
    temperature: float,
    top_p: float,
    max_limit: int,
    stop_token_ids: List[int] | None,
) -> List[str]:
    from vllm import SamplingParams

    remaining_indices = list(range(len(prompts)))
    results = [""] * len(prompts)
    current_prompts = prompts[:]
    max_tokens = init_max_tokens

    while remaining_indices:
        print(f"[generate] prompts={len(current_prompts)} max_tokens={max_tokens}")
        kwargs = {"max_tokens": max_tokens, "temperature": temperature, "top_p": top_p}
        if stop_token_ids:
            kwargs["stop_token_ids"] = stop_token_ids
        outputs = llm.generate(current_prompts, SamplingParams(**kwargs))

        next_prompts = []
        next_indices = []
        for i, output in enumerate(outputs):
            global_idx = remaining_indices[i]
            text = output.outputs[0].text if output.outputs else ""
            finish_reason = output.outputs[0].finish_reason if output.outputs else None
            results[global_idx] = text
            if finish_reason == "length" and max_tokens < max_limit:
                next_prompts.append(prompts[global_idx])
                next_indices.append(global_idx)
        if not next_prompts:
            break
        current_prompts = next_prompts
        remaining_indices = next_indices
        max_tokens = min(max_tokens * 2, max_limit)
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="/ssd3/qianxiyu/task/Finance_task/query_cluster_mining/query_cluster_summary.json")
    parser.add_argument("--output", default="/ssd3/qianxiyu/task/Finance_task/query_cluster_mining/cluster_llm_summaries.json")
    parser.add_argument("--report", default="/ssd3/qianxiyu/task/Finance_task/query_cluster_mining/cluster_llm_summaries.md")
    parser.add_argument("--model", default="/ssd3/qianxiyu/Qwen3-30B-A3B-Instruct-2507")
    parser.add_argument("--top-clusters", type=int, default=30)
    parser.add_argument("--max-queries", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--tp-size", type=int, default=2)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    args = parser.parse_args()

    from transformers import AutoTokenizer
    from vllm import LLM

    data = json.loads(Path(args.input).read_text(encoding="utf-8"))
    clusters = [c for c in data.get("clusters", []) if c.get("is_positive_cluster")][: args.top_clusters]
    print(f"load positive clusters: {len(clusters)}")

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    stop_token_ids = [im_end_id] if isinstance(im_end_id, int) and im_end_id >= 0 else None

    prompts = [build_chat_prompt(tokenizer, cluster, args.max_queries) for cluster in clusters]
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

    summaries = []
    for start in range(0, len(prompts), args.batch_size):
        end = min(start + args.batch_size, len(prompts))
        texts = safe_generate_batch(
            llm,
            prompts[start:end],
            init_max_tokens=768,
            temperature=args.temperature,
            top_p=args.top_p,
            max_limit=2048,
            stop_token_ids=stop_token_ids,
        )
        for cluster, raw in zip(clusters[start:end], texts):
            summaries.append({"cluster_id": cluster["cluster_id"], "cluster_metrics": cluster, "raw_output": raw.strip()})
        print(f"done {end}/{len(prompts)}")

    result = {"source": args.input, "model": args.model, "summaries": summaries}
    Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = ["# Query Cluster LLM Summaries", ""]
    for item in summaries:
        cluster = item["cluster_metrics"]
        lines.append(f"## cluster_{item['cluster_id']} lift={cluster['confidence_lift']} pos={cluster['pos_query_count']} neg={cluster['neg_query_count']}")
        lines.append(item["raw_output"])
        lines.append("")
    Path(args.report).write_text("\n".join(lines), encoding="utf-8")
    print(f"write {args.output}")
    print(f"write {args.report}")


if __name__ == "__main__":
    main()
