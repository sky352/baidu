#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""用大模型逐用户判断“是否属于正向人群”，并评估指标和推理 QPS。"""

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


from stock_recommend_eval import (
    TARGET_LABEL_KEY,
    TARGET_REASON_KEY,
    load_data,
    preprocess_queries,
)


def build_prompt(queries: Sequence[Dict[str, Any]]) -> str:
    lines: List[str] = []
    if not queries:
        block = "（该用户无有效金融检索记录）"
    else:
        for idx, q in enumerate(queries, start=1):
            date = str(q.get("date") or "").strip()
            date = re.sub(r"\D", "", date)[:8] or "unknown"
            query = str(q.get("query") or "").strip()
            lines.append(f"[Q{idx}] {date} | {query}")
        block = "\n".join(lines)

    return f"""任务：给定同一个用户的一组近期金融检索记录，判断这个用户是否属于“正向人群”。

正向人群定义（基于前序聚类和大模型总结）：
1. 焦虑型散户：被套了怎么办、跌停怎么办、退市怎么办、监管函怎么办、还有希望吗、主力净流入为什么还在涨
2. 价值焦虑型投资者：值得长期持有吗、可以长期持有吗、目标价、估值多少、2026目标价
3. 技术依赖型散户：主力吸筹、主力洗盘、主力净流入、主力封仓
4. 信息整合型用户：十大龙头股、龙头股一览表、概念股有哪些、最受益十股
5. 事件驱动型投机者：重大利好、迎来利好、最受益
6. 社区互动型用户：XXX股吧、XXX股吧最新

负向人群定义：
- 信息查询型：今日金价多少钱、上证指数涨跌、十大股东名单
- 金融工具使用者：贷款、信用卡、公积金、征信、银行
- 基础金融知识学习者：区别、是什么、定义、入门
- 数据与图表查看者：k线图、走势图、净值查询
- 平台工具使用者：官网、下载、电话、app、手续费

要求：
1. 优先看后半段和最后阶段的 query；
2. 至少出现一次明确的“买/选/推荐/长期持有/目标价/被套/主力/龙头”等动作或决策信号，才判 1；
3. 只有金价、汇率、官网、下载、概念解释等查询的，判 0；
4. 若同时有正负信号，以正向信号是否真的形成决策链为主。

只输出一个单行 JSON：
{{"{TARGET_LABEL_KEY}": 0或1, "{TARGET_REASON_KEY}": "不超过18个字的判断理由"}}

检索记录（按时间从早到晚）：
{block}"""


def extract_label(raw: str, fallback_text: str) -> Tuple[int, str]:
    text = (raw or "").strip()
    m = re.search(r"\{[^{}]*\}", text)
    if m:
        try:
            obj = json.loads(m.group(0))
            label = int(obj.get(TARGET_LABEL_KEY, 0))
            reason = str(obj.get(TARGET_REASON_KEY, "")).strip() or "模型未给理由"
            if label in (0, 1):
                return label, reason
        except Exception:
            pass
    digits = re.findall(r"[01]", fallback_text or text)
    if digits:
        return int(digits[0]), "从输出片段推断"
    return 0, "解析失败默认0"


def run_inference(
    users: List[Dict[str, Any]],
    model_path: str,
    batch_size: int,
    temperature: float,
    top_p: float,
    tensor_parallel_size: int,
    top_n: int,
    top_days: int,
    dedup_key: str,
    max_model_len: int,
    gpu_memory_utilization: float,
    log_source_filter: Optional[str],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    print(f"共 {len(users)} 个用户，batch_size={batch_size}, top_n={top_n}, top_days={top_days}")
    print(f"加载模型：{model_path}")

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    stop_token_ids = [im_end_id] if isinstance(im_end_id, int) and im_end_id >= 0 else None

    sampling_params = SamplingParams(
        max_tokens=96,
        temperature=temperature,
        top_p=top_p,
        stop_token_ids=stop_token_ids,
    )

    t_load0 = time.time()
    llm = LLM(
        model=model_path,
        trust_remote_code=True,
        dtype="bfloat16",
        gpu_memory_utilization=gpu_memory_utilization,
        tensor_parallel_size=tensor_parallel_size,
        max_model_len=max_model_len,
        max_num_seqs=batch_size,
        enforce_eager=True,
    )
    t_load1 = time.time()
    print(f"模型加载耗时：{t_load1 - t_load0:.2f}s")

    results: List[Dict[str, Any]] = []
    t_infer0 = time.time()
    total_in_tokens = 0
    total_out_tokens = 0

    for start in range(0, len(users), batch_size):
        end = min(start + batch_size, len(users))
        batch = users[start:end]
        processed_batch: List[List[Dict[str, Any]]] = []
        prompts: List[str] = []
        for user in batch:
            processed = preprocess_queries(
                user["query_info"],
                top_n=top_n,
                top_days=top_days,
                dedup_key=dedup_key,
                equity_only=False,
                log_source_filter=log_source_filter,
            )
            processed_batch.append(processed)
            user_text = build_prompt(processed)
            messages = [{"role": "user", "content": user_text}]
            chat_text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            prompts.append(chat_text)

        outputs = llm.generate(prompts, sampling_params)
        for i, out in enumerate(outputs):
            raw = (out.outputs[0].text if out.outputs else "").strip()
            pred, reason = extract_label(raw, fallback_text=raw)
            user = batch[i]
            user_info = user.get("user_info", {})
            processed = processed_batch[i]
            results.append(
                {
                    "user_id": user_info.get("user_id", ""),
                    "label": int(user.get("label", 0)),
                    "prediction": int(pred),
                    "reason": reason,
                    "finance_query_count": len(processed),
                    "finance_queries": [
                        {
                            "query": q.get("query", ""),
                            "query_type": q.get("query_type", ""),
                            "date": q.get("date", ""),
                        }
                        for q in processed[:10]
                    ],
                    "raw_output": raw,
                }
            )
            total_in_tokens += len(out.prompt_token_ids) if getattr(out, "prompt_token_ids", None) else 0
            total_out_tokens += len(out.outputs[0].token_ids) if out.outputs else 0

        if (end // batch_size) % 5 == 0 or end == len(users):
            print(f"[进度] {end}/{len(users)}")

    t_infer1 = time.time()
    elapsed = t_infer1 - t_infer0
    perf = {
        "inference_seconds": round(elapsed, 4),
        "qps": round(len(users) / elapsed, 4) if elapsed > 0 else 0.0,
        "avg_seconds_per_user": round(elapsed / len(users), 6) if users else 0.0,
        "in_tokens": total_in_tokens,
        "out_tokens": total_out_tokens,
        "in_tok_s": round(total_in_tokens / elapsed, 2) if elapsed > 0 else 0.0,
        "out_tok_s": round(total_out_tokens / elapsed, 2) if elapsed > 0 else 0.0,
    }
    print("\n========== 推理性能汇总 ==========")
    print(json.dumps(perf, ensure_ascii=False, indent=2))
    return results, perf


def evaluate(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    tp = fp = fn = tn = 0
    for r in results:
        label = int(r["label"])
        pred = int(r["prediction"])
        if label == 1 and pred == 1:
            tp += 1
        elif label == 0 and pred == 1:
            fp += 1
        elif label == 1 and pred == 0:
            fn += 1
        else:
            tn += 1
    total = len(results)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    accuracy = (tp + tn) / total if total else 0.0
    return {
        "total": total,
        "positive_count": tp + fn,
        "negative_count": fp + tn,
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "confusion_matrix": {"TP": tp, "FP": fp, "FN": fn, "TN": tn},
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="大模型逐用户判断正向人群 + 评估")
    parser.add_argument("--input", default="/ssd3/qianxiyu/task/Finance_task/test_sample.json")
    parser.add_argument(
        "--output",
        default="/ssd3/qianxiyu/task/Finance_task/query_cluster_mining/persona_llm_top20_d7.json",
    )
    parser.add_argument(
        "--report",
        default="/ssd3/qianxiyu/task/Finance_task/query_cluster_mining/persona_llm_top20_d7.md",
    )
    parser.add_argument("--model-path", default="/ssd3/qianxiyu/Qwen3-30B-A3B-Instruct-2507")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--tp-size", type=int, default=2)
    parser.add_argument("--top-n", type=int, default=20)
    parser.add_argument("--top-days", type=int, default=7)
    parser.add_argument("--dedup-key", default="query", choices=["query", "query_type_query"])
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--log-source", default=None)
    parser.add_argument("--limit", type=int, default=0, help=">0 时只跑前 N 个用户")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    users = load_data(args.input)
    if args.limit and args.limit > 0:
        users = users[: args.limit]
    pos = sum(1 for u in users if u.get("label") == 1)
    print(f"读取 {len(users)} 个用户，正样本 {pos}")

    results, perf = run_inference(
        users=users,
        model_path=args.model_path,
        batch_size=args.batch_size,
        temperature=args.temperature,
        top_p=args.top_p,
        tensor_parallel_size=args.tp_size,
        top_n=args.top_n,
        top_days=args.top_days,
        dedup_key=args.dedup_key,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        log_source_filter=args.log_source,
    )

    metrics = evaluate(results)
    output = {
        "config": {
            "input": args.input,
            "top_n": args.top_n,
            "top_days": args.top_days,
            "dedup_key": args.dedup_key,
            "model_path": args.model_path,
            "batch_size": args.batch_size,
            "tp_size": args.tp_size,
            "max_model_len": args.max_model_len,
            "limit": args.limit,
        },
        "performance": perf,
        "metrics": metrics,
        "all_results": results,
    }
    Path(args.output).write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# 大模型逐用户正向人群判断评估",
        "",
        "## 评估配置",
        f"- 输入样本：`{args.input}`",
        f"- 用户近期 query：最近 `{args.top_days}` 天、最多 `{args.top_n}` 条金融 query",
        f"- 模型：`{args.model_path}`",
        f"- batch_size={args.batch_size}, tp_size={args.tp_size}, max_model_len={args.max_model_len}",
        "",
        "## 效果指标",
        f"- 总样本：{metrics['total']}，正样本：{metrics['positive_count']}，负样本：{metrics['negative_count']}",
        f"- Accuracy：{metrics['accuracy']}",
        f"- Precision：{metrics['precision']}",
        f"- Recall：{metrics['recall']}",
        f"- F1：{metrics['f1']}",
        f"- 混淆矩阵：TP={metrics['confusion_matrix']['TP']}，FP={metrics['confusion_matrix']['FP']}，FN={metrics['confusion_matrix']['FN']}，TN={metrics['confusion_matrix']['TN']}",
        "",
        "## 推理性能",
        f"- 推理耗时：{perf['inference_seconds']} 秒",
        f"- 平均 QPS：{perf['qps']} 用户/秒",
        f"- 平均耗时：{perf['avg_seconds_per_user']} 秒/用户",
        f"- 输入 tokens：{perf['in_tokens']}，输出 tokens：{perf['out_tokens']}",
        f"- 输入 tok/s：{perf['in_tok_s']}",
        f"- 输出 tok/s：{perf['out_tok_s']}",
    ]
    Path(args.report).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"结果已写入：{args.output}")
    print(f"报告已写入：{args.report}")


if __name__ == "__main__":
    main()
