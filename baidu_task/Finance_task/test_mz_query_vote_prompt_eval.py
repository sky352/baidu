#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""单条 query LLM 判断，再对用户内部多条 query 投票聚合。"""

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

import stock_recommend_eval as sre

TARGET_LABEL_KEY = sre.TARGET_LABEL_KEY
TARGET_REASON_KEY = sre.TARGET_REASON_KEY
FINAL_PROMPT_PATH = "/ssd3/qianxiyu/task/Finance_task/candidate_cluster_eval_20260609/stock_size100_55/final_prompt_analysis_combined.md"


def load_prompt_template() -> str:
    text = Path(FINAL_PROMPT_PATH).read_text(encoding="utf-8")
    text = text.replace("给定同一个用户的一组金融检索 query", "给定一条金融检索 query")
    text = text.replace("你需要综合用户最近一段时间的多条 query，而不是只看单条 query。请优先关注用户是否已经从“信息查询”进入“投资判断/交易决策/风险应对/持仓焦虑/短线择时”阶段。", "请判断这一条 query 是否体现出股票投资判断、交易决策、风险应对、持仓焦虑或短线择时意图。")
    text = text.replace("## 五、待判断用户检索记录", "## 五、待判断 query")
    return text


def build_prompt(query: str) -> str:
    return load_prompt_template().format(
        query_block=f"- {query}",
        target_label_key=TARGET_LABEL_KEY,
        target_reason_key=TARGET_REASON_KEY,
    )


def build_chat_prompt(tokenizer: Any, query: str) -> str:
    messages = [
        {
            "role": "system",
            "content": "你是股票正向 query 分类器。禁止输出思考过程、解释、列表、代码块或额外文字，只输出一个单行 JSON 对象。",
        },
        {"role": "user", "content": build_prompt(query)},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def parse_json(raw: str) -> Dict[str, Any]:
    text = (raw or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    candidates = [text]
    match = re.search(r"\{[\s\S]*\}", text)
    if match:
        candidates.append(match.group(0))
    for candidate in candidates:
        try:
            obj = json.loads(candidate)
            label = int(obj.get(TARGET_LABEL_KEY, 0))
            reason = str(obj.get(TARGET_REASON_KEY, "")).strip()
            return {"prediction": 1 if label == 1 else 0, "reason": reason, "parse_ok": True}
        except Exception:
            continue
    return {"prediction": 0, "reason": "解析失败", "parse_ok": False}


def select_recent_queries(query_info: List[Dict[str, Any]], top_n: int, top_days: int) -> List[Dict[str, Any]]:
    return sre.preprocess_queries(query_info, top_n=top_n, top_days=top_days)


def aggregate_votes(query_results: List[Dict[str, Any]], vote_threshold: int, ratio_threshold: float) -> Dict[str, Any]:
    positive = [r for r in query_results if r["prediction"] == 1]
    positive_count = len(positive)
    total = len(query_results)
    ratio = positive_count / total if total else 0.0
    prediction = 1 if positive_count >= vote_threshold and ratio >= ratio_threshold else 0
    reason = "无正向query"
    if positive:
        reason = positive[0].get("reason") or "正向query投票"
    return {
        "prediction": prediction,
        "vote_positive_count": positive_count,
        "vote_total_count": total,
        "vote_positive_ratio": ratio,
        "reason": reason,
    }


def evaluate(results: List[Dict[str, Any]], output_path: str) -> None:
    tp = fp = fn = tn = 0
    for r in results:
        y = int(r["label"])
        pred = int(r["prediction"])
        if y == 1 and pred == 1:
            tp += 1
        elif y == 0 and pred == 1:
            fp += 1
        elif y == 1 and pred == 0:
            fn += 1
        else:
            tn += 1
    total = len(results)
    accuracy = (tp + tn) / total if total else 0
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
    metrics = {
        "total": total,
        "positive_label": tp + fn,
        "negative_label": tn + fp,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "confusion_matrix": {"TP": tp, "FP": fp, "FN": fn, "TN": tn},
    }
    out = {"metrics": metrics, "results": results}
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n" + "=" * 50)
    print("           单 query 投票评估结果")
    print("=" * 50)
    print(f"总样本数       : {total}")
    print(f"正样本(label=1): {tp + fn}")
    print(f"负样本(label=0): {tn + fp}")
    print(f"Accuracy       : {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"Precision      : {precision:.4f} ({precision*100:.2f}%)")
    print(f"Recall         : {recall:.4f} ({recall*100:.2f}%)")
    print(f"F1             : {f1:.4f} ({f1*100:.2f}%)")
    print(f"TP={tp} FP={fp} FN={fn} TN={tn}")
    print(f"评估结果已写入：{output_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model-path", default="/ssd3/qianxiyu/Qwen3-30B-A3B-Instruct-2507")
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--tp-size", type=int, default=2)
    parser.add_argument("--top-n", type=int, default=20)
    parser.add_argument("--top-days", type=int, default=7)
    parser.add_argument("--vote-threshold", type=int, default=1)
    parser.add_argument("--ratio-threshold", type=float, default=0.0)
    parser.add_argument("--max-model-len", type=int, default=8192)
    args = parser.parse_args()

    users = sre.load_data(args.input)
    print(f"读取 {len(users)} 个用户")
    selected_queries = []
    query_refs = []
    for user_idx, user in enumerate(users):
        queries = select_recent_queries(user.get("query_info", []), args.top_n, args.top_days)
        for query_idx, item in enumerate(queries):
            query = str(item.get("query", "")).strip()
            if not query:
                continue
            selected_queries.append(query)
            query_refs.append((user_idx, query_idx, item))
    print(f"待判断 query 数: {len(selected_queries)}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    stop_token_ids = [im_end_id] if isinstance(im_end_id, int) and im_end_id >= 0 else None
    prompts = [build_chat_prompt(tokenizer, query) for query in selected_queries]

    llm = LLM(
        model=args.model_path,
        trust_remote_code=True,
        dtype="bfloat16",
        device="cuda",
        enforce_eager=True,
        gpu_memory_utilization=0.9,
        tensor_parallel_size=args.tp_size,
        disable_async_output_proc=True,
        enable_prefix_caching=True,
        max_model_len=args.max_model_len,
        max_num_seqs=args.batch_size,
    )
    sampling = SamplingParams(max_tokens=96, temperature=0.0, top_p=1.0, stop_token_ids=stop_token_ids)
    query_outputs = []
    start_time = time.time()
    for start in range(0, len(prompts), args.batch_size):
        end = min(start + args.batch_size, len(prompts))
        batch_outputs = llm.generate(prompts[start:end], sampling)
        for offset, out in enumerate(batch_outputs):
            raw = out.outputs[0].text.strip() if out.outputs else ""
            parsed = parse_json(raw)
            query_outputs.append({"raw_output": raw, **parsed})
        elapsed = time.time() - start_time
        print(f"[进度] {end}/{len(prompts)} query | 耗时 {elapsed:.1f}s")

    per_user = [[] for _ in users]
    for ref, query, output in zip(query_refs, selected_queries, query_outputs):
        user_idx, _, item = ref
        per_user[user_idx].append({
            "query": query,
            "day": item.get("day"),
            **output,
        })

    results = []
    for user, query_results in zip(users, per_user):
        agg = aggregate_votes(query_results, args.vote_threshold, args.ratio_threshold)
        user_info = user.get("user_info", {})
        results.append({
            "user_id": user_info.get("user_id") or user_info.get("mobile_md5"),
            "mobile_md5": user_info.get("mobile_md5") or user_info.get("user_id"),
            "label": int(user.get("label", 0)),
            "query_results": query_results,
            **agg,
        })
    evaluate(results, args.output)


if __name__ == "__main__":
    main()
