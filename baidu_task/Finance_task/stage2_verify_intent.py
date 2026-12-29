#!/usr/bin/env python
# -*- coding: utf-8 -*-

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List

from transformers import AutoTokenizer
from vllm import LLM

from stock_recommend_eval import (
    TARGET_LABEL_KEY,
    TARGET_REASON_KEY,
    build_query_block,
    load_data,
    parse_model_json,
    preprocess_queries,
    safe_generate_batch,
)


FUNNEL_STAGE_KEY = "漏斗阶段"
FUNNEL_REASON_KEY = "总体判断理由"


def normalize_funnel_stage(value: Any) -> str:
    text = str(value or "").strip().upper()
    mapping = {
        "0": "0",
        "机会人群": "0",
        "0机会人群": "0",
        "A1": "A1",
        "意识唤醒": "A1",
        "A2": "A2",
        "寻求方案": "A2",
        "A3": "A3",
        "决策验证": "A3",
        "A4": "A4",
        "购买行动": "A4",
        "A5": "A5",
        "售后阶段": "A5",
    }
    if text in mapping:
        return mapping[text]
    for k, v in mapping.items():
        if k and k in text:
            return v
    return "0"


def funnel_stage_to_binary(stage: str) -> int:
    return 1 if stage in {"A2", "A3", "A4"} else 0


def build_verifier_prompt(queries: List[Dict[str, Any]], mode: str = "strict") -> str:
    query_block = build_query_block(queries)
    if mode == "funnel":
        return f"""任务：你是投顾服务转化漏斗阶段识别器。给定同一个用户最近的多条检索记录，请判断该用户当前更接近以下哪个阶段：

0 机会人群：
- 仅关注股票、基金、指数、财报、个股、走势、公告、股吧等广泛金融信息
- 能被触达，但尚未进入投顾服务决策链路

A1 意识唤醒：
- 用户刚感到亏损、困惑、不会选股、需要帮助
- 仍处于泛求助阶段，尚未明确搜索投顾解决方案
- 例如：被套了怎么办、怎么选股票、散户为什么总亏、股票老师靠谱吗

A2 寻求方案：
- 开始搜索“股票推荐服务 / 投资顾问 / 股票老师 / 带炒股的专业人士 / 收费 / 平台”等方案
- 尚未深度比较，但已进入服务方案选择

A3 决策验证：
- 开始搜索投诉、骗局、资质、合法性、证监会、案例、口碑等
- 说明用户已进入购买前风险验证阶段

A4 购买行动：
- 开始对比服务商、收费、哪个好、购买流程、资格编号等
- 是最接近转化的阶段

A5 售后阶段：
- 已购买后，在验证服务效果、自动续费、取消服务、推荐股票效果等
- 若目标是拉新获客，这一类不算当前正类

判断原则：
- 你的任务不是判断“有没有股票兴趣”，而是判断“投顾服务转化阶段”
- 0 / A1 / A5 都不算销售正类
- A2 / A3 / A4 才算销售正类
- 若证据不足，优先判更早阶段，不要轻易判 A2/A3/A4

只输出一个单行 JSON：
{{"{FUNNEL_STAGE_KEY}": "0/A1/A2/A3/A4/A5", "{FUNNEL_REASON_KEY}": "不超过18个字"}}

检索记录：
{query_block}"""

    if mode == "balanced":
        return f"""任务：你是第二阶段复核器。第一阶段已经把该用户判为“可能有股票投资意向”，你现在需要判断这个用户是否应保留为正样本。

这一步仍然以提高精确率为目标，但不要过度保守。对于存在较明显股票研究/交易链路的用户，应当保留为正样本。

保留为正样本（判 1）的常见情况：
- 明确证券交易行为：开户、证券账户、券商、交易权限、打新、申购、中签
- 明确买卖/选股/投顾诉求：买什么股票、哪只值得买、能买吗、可以买入吗、股票池、荐股、投顾
- 多条 query 连续围绕同一股票、同一板块、同一投资决策展开，例如目标价、走势、前景、利好利空、长期持有、重组概率等
- 多条 query 体现明显递进链路，例如“开户/券商/平台 -> 股票/基金选择 -> 买卖或持有判断”
- 虽然没有直接说“买”，但多条 query 明显在做股票投资研究，而不是单纯看资讯

判 0 的典型情况：
- 只是常识、基础知识、开盘时间、交易时间、名词解释
- 只是资讯、公告、股吧、股票代码、最新消息
- 只有单条孤立弱信号，且上下文不聚焦
- 只是泛财经、泛投资、黄金/白银/基金闲聊，没有明显股票交易或研究目的

判断原则：
- 若只有一条弱股票信号，优先判 0
- 若存在多条相互关联的股票研究或交易 query，即使措辞不强，也可以判 1
- 不要因为“股吧/代码/公告”单独出现就判 1
- 相比 strict 模式，这里允许“多条股票研究链路”保留为正样本

只输出一个单行 JSON：
{{"{TARGET_LABEL_KEY}": 0或1, "{TARGET_REASON_KEY}": "不超过18个字"}}

检索记录：
{query_block}"""

    return f"""任务：你是第二阶段复核器。第一阶段已经把该用户判为“可能有股票投资意向”，你现在只做一件事：

判断这个用户是否值得“保留为正样本”。

保留为正样本（判 1）的条件必须比较严格，至少满足以下之一：
- 明确证券交易行为：开户、证券账户、券商、交易权限、打新、申购、中签
- 明确买卖/选股/投顾诉求：买什么股票、哪只值得买、能买吗、可以买入吗、股票池、荐股、投顾
- 多条 query 呈现明显递进关系，例如“开户/券商/交易规则 -> 选股/行情 -> 买卖决策”
- 多条 query 连续围绕同一股票或同一投资决策展开，体现较强交易/研究目的

以下情况即使和股票有关，也默认不保留为正样本（判 0）：
- 只是常识、基础知识、名词解释、开盘时间、交易时间、涨停规则等
- 只是资讯、公告、股吧、股票代码、最新消息
- 只有一条孤立的弱信号，如单条“目标价”“龙头股”“股票一览表”“值得长期投资吗”，且上下文不聚焦
- query 很发散，中间只有一条和买股票弱相关
- 泛投资、泛财经、基金/黄金/白银讨论，但缺少明确股票交易或选股决策

特别强调：
- 你现在的目标是提高精确率，证据不充分时优先判 0
- 不要因为出现“股票”“股价”“走势”等词就判 1
- 只有当“明确交易动作/选股诉求”或“明显递进链路”存在时才判 1

只输出一个单行 JSON：
{{"{TARGET_LABEL_KEY}": 0或1, "{TARGET_REASON_KEY}": "不超过18个字"}}

检索记录：
{query_block}"""


def build_verifier_chat_prompt(tokenizer: Any, queries: List[Dict[str, Any]], mode: str = "strict") -> str:
    messages = [
        {
            "role": "system",
            "content": "你是第二阶段分类器。禁止输出思考过程、解释、列表、代码块或额外文字。只输出一个单行 JSON 对象。",
        },
        {
            "role": "user",
            "content": build_verifier_prompt(queries, mode=mode),
        },
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def compute_metrics(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    total = len(results)
    tp = fp = fn = tn = 0
    for r in results:
        label = r["label"]
        pred = r["prediction"]
        if label == 1 and pred == 1:
            tp += 1
        elif label == 0 and pred == 1:
            fp += 1
        elif label == 1 and pred == 0:
            fn += 1
        else:
            tn += 1
    accuracy = (tp + tn) / total if total > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--stage1", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model-path", default="/ssd3/qianxiyu/Qwen3-30B-A3B-Instruct-2507")
    parser.add_argument("--tp-size", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--top-n", type=int, default=20)
    parser.add_argument("--top-days", type=int, default=7)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.7)
    parser.add_argument("--verifier-mode", choices=["strict", "balanced", "funnel"], default="strict")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    users = load_data(args.input)
    with open(args.stage1, "r", encoding="utf-8") as f:
        stage1 = json.load(f)

    stage1_by_uid = {str(x["user_id"]): x for x in stage1["all_results"]}
    candidate_users = []
    base_results = []
    for user in users:
        uid = str(user["user_info"].get("user_id", ""))
        stage1_item = stage1_by_uid[uid]
        processed = preprocess_queries(
            user["query_info"],
            top_n=args.top_n,
            top_days=args.top_days,
            dedup_key="query",
            equity_only=False,
            log_source_filter=None,
        )
        base_record = {
            "user_id": uid,
            "label": user["label"],
            "stage1_prediction": stage1_item["prediction"],
            "stage1_reason": stage1_item["reason"],
            "prediction": stage1_item["prediction"],
            "reason": stage1_item["reason"],
            "finance_query_count": len(processed),
            "finance_queries": [
                {
                    "query": q.get("query", ""),
                    "query_type": q.get("query_type", ""),
                    "date": q.get("date", ""),
                }
                for q in processed[:10]
            ],
            "_processed_queries_full": processed,
        }
        base_results.append(base_record)
        if stage1_item["prediction"] == 1:
            candidate_users.append(base_record)

    print(f"stage1 positive candidates: {len(candidate_users)} / {len(base_results)}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    stop_token_ids = [im_end_id] if isinstance(im_end_id, int) and im_end_id >= 0 else None

    llm = LLM(
        model=args.model_path,
        trust_remote_code=True,
        dtype="bfloat16",
        device="cuda",
        enforce_eager=True,
        gpu_memory_utilization=args.gpu_memory_utilization,
        tensor_parallel_size=args.tp_size,
        disable_async_output_proc=True,
        enable_prefix_caching=True,
        max_model_len=8192,
        max_num_seqs=args.batch_size,
    )

    start = time.time()
    for batch_start in range(0, len(candidate_users), args.batch_size):
        batch = candidate_users[batch_start: batch_start + args.batch_size]
        prompts = [build_verifier_chat_prompt(tokenizer, x["_processed_queries_full"], mode=args.verifier_mode) for x in batch]
        texts = safe_generate_batch(
            llm,
            prompts,
            init_max_tokens=96,
            temperature=0.0,
            top_p=1.0,
            max_limit=256,
            stop_token_ids=stop_token_ids,
        )
        for item, raw in zip(batch, texts):
            parsed = parse_model_json(raw)
            if args.verifier_mode == "funnel":
                stage = normalize_funnel_stage(
                    parsed.get(FUNNEL_STAGE_KEY, parsed.get("stage", parsed.get("阶段", "0")))
                )
                pred = funnel_stage_to_binary(stage)
                reason = str(
                    parsed.get(FUNNEL_REASON_KEY, parsed.get(TARGET_REASON_KEY, parsed.get("reason", ""))) or ""
                ).strip()[:18]
                item["stage2_stage"] = stage
            else:
                pred = parsed.get(TARGET_LABEL_KEY, parsed.get("prediction", parsed.get("label", 0)))
                pred = 1 if str(pred).strip() in {"1", "是", "true", "True"} else 0
                reason = str(parsed.get(TARGET_REASON_KEY, parsed.get("reason", "")) or "").strip()[:18]
            item["prediction"] = pred
            item["reason"] = reason or item["stage1_reason"]
        print(f"[stage2 progress] {min(batch_start + args.batch_size, len(candidate_users))}/{len(candidate_users)}")

    elapsed = time.time() - start
    metrics = compute_metrics(base_results)

    output = {
        "metrics": metrics,
        "stage1_metrics": stage1["metrics"],
        "stage2_candidate_count": len(candidate_users),
        "verifier_mode": args.verifier_mode,
        "runtime_seconds": round(elapsed, 2),
        "all_results": [
            {
                "user_id": r["user_id"],
                "label": r["label"],
                "stage1_prediction": r["stage1_prediction"],
                "stage1_reason": r["stage1_reason"],
                "stage2_stage": r.get("stage2_stage", ""),
                "prediction": r["prediction"],
                "reason": r["reason"],
                "finance_query_count": r["finance_query_count"],
            }
            for r in base_results
        ],
    }

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"output: {args.output}")


if __name__ == "__main__":
    main()
