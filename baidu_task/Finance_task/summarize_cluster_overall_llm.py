#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Overall summarization for query cluster mining results."""

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List


def parse_jsonish(raw: str) -> Dict[str, Any]:
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except Exception:
        return {}


def build_prompt_mode_a(clusters: List[Dict[str, Any]], max_clusters: int, queries_per_cluster: int) -> str:
    blocks = []
    for cluster in clusters[:max_clusters]:
        queries = []
        for q in cluster.get("top_positive_queries", [])[:queries_per_cluster]:
            queries.append(f"- {q['query']}（pos={q['pos_query_count']}, neg={q['neg_query_count']}）")
        blocks.append(
            f"""## cluster_{cluster['cluster_id']} lift={cluster['confidence_lift']} pos={cluster['pos_query_count']} neg={cluster['neg_query_count']}
top_terms: {', '.join(cluster.get('top_terms', []))}
代表 query:
{chr(10).join(queries)}"""
        )
    return f"""你是金融检索 query 人群画像分析专家。

下面给你多个正向 query 簇。每个簇只给少量代表 query，请不要逐簇复述，而是跨簇归纳更高层的人群画像。

任务：
1. 把多个簇合并成更概括的 5-8 类人群画像。
2. 每类画像要说明：用户特点、代表 query 模式、判断规则、误伤点。
3. 特别关注是否能自动挖出“股民/散户/持仓焦虑/亏损被套/选股困难/依赖外部推荐”等泛化特征。
4. 输出要比逐簇总结更抽象，不要写成 cluster_1、cluster_2 的流水账。
5. 只输出 Markdown，不要输出 JSON，不要输出代码块。

输入簇：

{chr(10).join(blocks)}
"""


def build_prompt_mode_b(llm_summaries: List[Dict[str, Any]], max_clusters: int, examples_per_cluster: int) -> str:
    blocks = []
    for item in llm_summaries[:max_clusters]:
        cluster = item.get("cluster_metrics", {})
        parsed = parse_jsonish(item.get("raw_output", ""))
        examples = []
        for q in cluster.get("top_positive_queries", [])[:examples_per_cluster]:
            examples.append(q.get("query", ""))
        blocks.append(
            f"""## cluster_{item.get('cluster_id')} lift={cluster.get('confidence_lift')} pos={cluster.get('pos_query_count')} neg={cluster.get('neg_query_count')}
主题：{parsed.get('theme', '')}
人群画像：{parsed.get('crowd_profile', '')}
正向信号：{'；'.join(parsed.get('positive_signals', [])[:4])}
误伤点：{'；'.join(parsed.get('negative_or_noise_signals', [])[:3])}
股民画像判断：{parsed.get('stockholder_feature', '')}
query 示例：{'；'.join(examples)}"""
        )
    return f"""你是金融检索 query 人群画像分析专家。

下面是每个正向簇已经由大模型单独总结出的结果。现在请你做第二层整体归纳：把这些具体簇总结合并为更概括的人群画像和规则。

任务：
1. 不要逐簇复述，而是合并同类项，输出 5-8 个更高层的人群画像。
2. 每个人群画像包含：画像名称、核心行为、代表 query、可落地规则、容易误伤的情况。
3. 总结出最值得进入规则/Prompt 的关键词和组合模式。
4. 单独说明“股民”这件事：字面‘股民’是否被自动挖出？更泛化的股民/散户画像是什么？
5. 给出下一步如何回测/落地的建议。
6. 只输出 Markdown，不要输出 JSON，不要输出代码块。

输入簇总结：

{chr(10).join(blocks)}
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
    parser.add_argument("--llm-summaries", default="/ssd3/qianxiyu/task/Finance_task/query_cluster_mining/cluster_llm_summaries.json")
    parser.add_argument("--output-dir", default="/ssd3/qianxiyu/task/Finance_task/query_cluster_mining")
    parser.add_argument("--model", default="/ssd3/qianxiyu/Qwen3-30B-A3B-Instruct-2507")
    parser.add_argument("--top-clusters", type=int, default=30)
    parser.add_argument("--queries-per-cluster", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--tp-size", type=int, default=2)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--max-model-len", type=int, default=16384)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    args = parser.parse_args()

    from transformers import AutoTokenizer
    from vllm import LLM

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cluster_data = json.loads(Path(args.cluster_summary).read_text(encoding="utf-8"))
    clusters = [c for c in cluster_data.get("clusters", []) if c.get("is_positive_cluster")]
    llm_data = json.loads(Path(args.llm_summaries).read_text(encoding="utf-8"))
    llm_summaries = llm_data.get("summaries", [])

    prompt_a = build_prompt_mode_a(clusters, max_clusters=args.top_clusters, queries_per_cluster=args.queries_per_cluster)
    prompt_b = build_prompt_mode_b(llm_summaries, max_clusters=args.top_clusters, examples_per_cluster=3)
    (output_dir / "overall_query_based_prompt.md").write_text(prompt_a, encoding="utf-8")
    (output_dir / "overall_summary_based_prompt.md").write_text(prompt_b, encoding="utf-8")

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    stop_token_ids = [im_end_id] if isinstance(im_end_id, int) and im_end_id >= 0 else None

    chat_prompts = [build_chat_prompt(tokenizer, prompt_a), build_chat_prompt(tokenizer, prompt_b)]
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

    outputs = []
    names = ["overall_query_based_analysis.md", "overall_summary_based_analysis.md"]
    for name, chat_prompt in zip(names, chat_prompts):
        text = generate(llm, chat_prompt, args.max_tokens, args.temperature, args.top_p, stop_token_ids)
        (output_dir / name).write_text(text.strip() + "\n", encoding="utf-8")
        outputs.append({"name": name, "output": text.strip()})
        print(f"write {output_dir / name}")

    combined = ["# Overall Cluster Analysis Compare", ""]
    combined.append("## 方式一：多个簇代表 query 整体分析")
    combined.append(outputs[0]["output"])
    combined.append("")
    combined.append("## 方式二：每簇画像结果整体分析")
    combined.append(outputs[1]["output"])
    combined.append("")
    (output_dir / "overall_cluster_analysis_compare.md").write_text("\n".join(combined), encoding="utf-8")
    print(f"write {output_dir / 'overall_cluster_analysis_compare.md'}")


if __name__ == "__main__":
    main()
