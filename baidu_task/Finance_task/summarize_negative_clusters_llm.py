#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Summarize negative-enriched clusters and compare with positive personas."""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List


def build_negative_prompt(clusters: List[Dict[str, Any]], max_clusters: int, queries_per_cluster: int) -> str:
    blocks = []
    for cluster in clusters[:max_clusters]:
        queries = []
        for q in cluster.get("frequent_queries", [])[:queries_per_cluster]:
            queries.append(f"- {q['query']}（pos={q['pos_query_count']}, neg={q['neg_query_count']}）")
        blocks.append(
            f"""## cluster_{cluster['cluster_id']} lift={cluster['confidence_lift']} pos={cluster['pos_query_count']} neg={cluster['neg_query_count']}
top_terms: {', '.join(cluster.get('top_terms', []))}
代表 query:
{chr(10).join(queries)}"""
        )
    return f"""你是金融检索 query 人群画像分析专家。

下面是负向富集的 query 簇：这些簇的正负样本比例低于全局，通常更不像“需要股票推荐/选股建议/投顾服务”的人群。

任务：
1. 跨簇总结 5-8 类负向人群画像。
2. 每类画像包含：画像名称、核心行为、代表 query、为什么偏负向、容易和正向混淆的地方、排除规则。
3. 总结负向人群和正向股民/散户画像的核心差别。
4. 输出要概括，不要逐簇复述。
5. 只输出 Markdown，不要输出 JSON，不要输出代码块。

负向簇输入：

{chr(10).join(blocks)}
"""


def build_compare_prompt(positive_report: str, negative_report: str) -> str:
    return f"""你是金融检索人群画像分析专家。

下面有两份报告：一份是正向人群画像，一份是负向人群画像。请总结两者最明显的差别，并提炼可落地的区分规则。

要求：
1. 输出 6-10 条正负差异。
2. 给出正向强信号、负向强信号、易混淆边界。
3. 说明如何避免把负向用户误判成正向。
4. 只输出 Markdown。

【正向人群画像】
{positive_report[:12000]}

【负向人群画像】
{negative_report[:12000]}
"""


def build_chat_prompt(tokenizer: Any, prompt: str) -> str:
    messages = [
        {"role": "system", "content": "你是金融用户画像和规则挖掘专家。请输出结构清晰、可落地的中文 Markdown。"},
        {"role": "user", "content": prompt},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def generate(llm: Any, prompt: str, max_tokens: int, temperature: float, top_p: float, stop_token_ids: List[int] | None) -> str:
    from vllm import SamplingParams

    kwargs = {"max_tokens": max_tokens, "temperature": temperature, "top_p": top_p}
    if stop_token_ids:
        kwargs["stop_token_ids"] = stop_token_ids
    outputs = llm.generate([prompt], SamplingParams(**kwargs))
    return outputs[0].outputs[0].text if outputs and outputs[0].outputs else ""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cluster-summary", default="/ssd3/qianxiyu/task/Finance_task/query_cluster_mining/query_cluster_summary.json")
    parser.add_argument("--positive-report", default="/ssd3/qianxiyu/task/Finance_task/query_cluster_mining/overall_summary_based_analysis.md")
    parser.add_argument("--output-dir", default="/ssd3/qianxiyu/task/Finance_task/query_cluster_mining")
    parser.add_argument("--model", default="/ssd3/qianxiyu/Qwen3-30B-A3B-Instruct-2507")
    parser.add_argument("--top-clusters", type=int, default=30)
    parser.add_argument("--queries-per-cluster", type=int, default=8)
    parser.add_argument("--min-total", type=int, default=50)
    parser.add_argument("--max-lift", type=float, default=0.9)
    parser.add_argument("--tp-size", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--max-model-len", type=int, default=16384)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    args = parser.parse_args()

    from transformers import AutoTokenizer
    from vllm import LLM

    output_dir = Path(args.output_dir)
    data = json.loads(Path(args.cluster_summary).read_text(encoding="utf-8"))
    clusters = [
        c for c in data.get("clusters", [])
        if c.get("confidence_lift", 999) < args.max_lift and c.get("total_query_count", 0) >= args.min_total
    ]
    clusters.sort(key=lambda c: (c.get("confidence_lift", 999), -c.get("total_query_count", 0)))
    selected = clusters[: args.top_clusters]
    print(f"selected negative clusters: {len(selected)}")

    negative_prompt = build_negative_prompt(selected, args.top_clusters, args.queries_per_cluster)
    (output_dir / "negative_cluster_overall_prompt.md").write_text(negative_prompt, encoding="utf-8")

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    stop_token_ids = [im_end_id] if isinstance(im_end_id, int) and im_end_id >= 0 else None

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

    neg_text = generate(
        llm,
        build_chat_prompt(tokenizer, negative_prompt),
        args.max_tokens,
        args.temperature,
        args.top_p,
        stop_token_ids,
    ).strip()
    negative_path = output_dir / "negative_overall_analysis.md"
    negative_path.write_text(neg_text + "\n", encoding="utf-8")
    print(f"write {negative_path}")

    positive_text = Path(args.positive_report).read_text(encoding="utf-8")
    compare_prompt = build_compare_prompt(positive_text, neg_text)
    (output_dir / "positive_negative_compare_prompt.md").write_text(compare_prompt, encoding="utf-8")
    compare_text = generate(
        llm,
        build_chat_prompt(tokenizer, compare_prompt),
        args.max_tokens,
        args.temperature,
        args.top_p,
        stop_token_ids,
    ).strip()
    compare_path = output_dir / "positive_negative_persona_compare.md"
    compare_path.write_text(compare_text + "\n", encoding="utf-8")
    print(f"write {compare_path}")

    combined = "# 正负向人群画像对比\n\n## 负向人群画像\n\n" + neg_text + "\n\n## 正负向差异总结\n\n" + compare_text + "\n"
    combined_path = output_dir / "negative_and_compare_analysis.md"
    combined_path.write_text(combined, encoding="utf-8")
    print(f"write {combined_path}")


if __name__ == "__main__":
    main()
