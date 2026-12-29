#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""基于正负向人群画像生成用户级规则，并在样本上评估效果。"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from stock_recommend_eval import load_data, normalize_query_text, preprocess_queries


POSITIVE_RULES: Dict[str, List[re.Pattern]] = {
    "explicit_recommend": [
        re.compile(r"(股票推荐|推荐.*股|荐股|投顾|股票老师|投资顾问|选股服务|选股平台)"),
        re.compile(r"(买什么股|买哪(只|个|些)股|哪(只|个|些)股.*(好|强|值得买)|哪个股比较好)"),
    ],
    "buy_hold_decision": [
        re.compile(r"(值得买|值不值得买|能买吗|能不能买|可以买入|买入时机|合理买入价)"),
        re.compile(r"(值得长期持有|可以长期持有|适合长期持有|还能持有|能否持有|要不要卖|该不该卖|止损)"),
    ],
    "anxiety_help": [
        re.compile(r"(被套|套牢|高位接盘|亏了|大跌|跌停|退市|监管函).{0,8}(怎么办|还有希望|怎么处理|会涨吗|还能涨吗)"),
        re.compile(r"(怎么办|还有希望|怎么处理).{0,8}(被套|套牢|大跌|跌停|退市|监管函|亏了)"),
    ],
    "main_force_technical": [
        re.compile(r"(主力|庄家).{0,10}(净流入|吸筹|洗盘|拉升|出货|封仓|压盘|控盘)"),
        re.compile(r"(吸筹|洗盘|拉升|出货|封仓|压盘|控盘).{0,10}(主力|庄家)"),
    ],
    "target_valuation": [
        re.compile(r"(目标价|合理估值|未来估值|估值多少|能涨到\d+|涨到\d+元|看到\d+元)"),
        re.compile(r"(2026|2027|五年|5年|十年|10年).{0,8}(目标|目标价|估值|股价)"),
    ],
    "stock_pool": [
        re.compile(r"(十大龙头|龙头股|概念股|潜力股|牛股|黑马股|妖股|受益股|最受益|重大利好)"),
        re.compile(r"(一览表|排名|排行榜|有哪些).{0,8}(股|股票|概念|龙头|上市公司)"),
    ],
    "community": [
        re.compile(r"(股吧|最新股吧|股吧讨论)"),
    ],
}

NEGATIVE_RULES: Dict[str, List[re.Pattern]] = {
    "loan_credit_bank": [
        re.compile(r"(贷款|房贷|车贷|信用卡|公积金|征信|银行|还款|逾期|客服电话|人工服务)")
    ],
    "gold_fx_price": [
        re.compile(r"(金价|黄金价格|白银价格|汇率|人民币兑换|美元兑|今日.*多少钱|多少钱一克)")
    ],
    "tool_platform": [
        re.compile(r"(官网|下载|官方下载|app|软件|客户端|电话|地址|开户链接|开户网址|手续费|费率)")
    ],
    "knowledge": [
        re.compile(r"(是什么|什么意思|区别|定义|怎么理解|入门|基础知识|规则|计算公式|指什么)")
    ],
    "chart_data": [
        re.compile(r"(k线图|走势图|实时行情|行情走势|价格走势|净值查询|今日净值|基金净值)")
    ],
    "static_info": [
        re.compile(r"(代码|名单|十大股东|公告|财报|三季报|年报|市值|开盘时间|休市|交易时间)")
    ],
}

WEIGHTS = {
    "explicit_recommend": 4,
    "buy_hold_decision": 3,
    "anxiety_help": 3,
    "main_force_technical": 2,
    "target_valuation": 2,
    "stock_pool": 1,
    "community": 1,
}


def match_categories(text: str, rules: Dict[str, List[re.Pattern]]) -> List[str]:
    matched = []
    for category, patterns in rules.items():
        if any(pattern.search(text) for pattern in patterns):
            matched.append(category)
    return matched


def score_user(queries: Sequence[Dict[str, Any]]) -> Tuple[int, str, Dict[str, Any]]:
    if not queries:
        return 0, "无有效金融query", {"pos_score": 0, "neg_score": 0, "signals": []}

    pos_score = 0
    neg_score = 0
    pos_hits: Counter = Counter()
    neg_hits: Counter = Counter()
    positive_query_count = 0
    negative_query_count = 0
    stock_query_count = 0
    signals = []

    ordered = list(reversed(list(queries)))
    for idx, query in enumerate(ordered, start=1):
        text = normalize_query_text(query.get("query", ""))
        if not text:
            continue
        recency_boost = 1.25 if idx > max(1, len(ordered) * 0.6) else 1.0
        has_stock_context = bool(re.search(r"(股|股票|a股|港股|美股|证券|券商|板块|概念|龙头|主力|股吧|持仓|买入|卖出|目标价|估值|跌停|涨停|退市|监管函|基金|etf)", text))
        if has_stock_context:
            stock_query_count += 1

        pos_categories = match_categories(text, POSITIVE_RULES)
        neg_categories = match_categories(text, NEGATIVE_RULES)

        if pos_categories:
            positive_query_count += 1
            for category in pos_categories:
                score = WEIGHTS.get(category, 1) * recency_boost
                pos_score += score
                pos_hits[category] += 1
            signals.append({"query": query.get("query", ""), "pos": pos_categories, "neg": neg_categories})

        if neg_categories:
            negative_query_count += 1
            for category in neg_categories:
                penalty = 2 if category in {"loan_credit_bank", "tool_platform", "gold_fx_price"} else 1
                neg_score += penalty
                neg_hits[category] += 1

    strong_positive = pos_hits["explicit_recommend"] >= 1 or pos_hits["buy_hold_decision"] >= 1
    decision_chain = positive_query_count >= 2 and len(pos_hits) >= 2
    dense_stock_pool = pos_hits["stock_pool"] >= 3 and stock_query_count >= 3
    negative_dominant = neg_score >= max(3, pos_score) and not strong_positive
    only_weak_positive = pos_score <= 2 and not strong_positive and not decision_chain

    pred = 0
    reason = "负向/弱信号为主"
    if not negative_dominant:
        if strong_positive and pos_score >= 3:
            pred = 1
            reason = "明确决策信号"
        elif decision_chain and pos_score >= 4:
            pred = 1
            reason = "多类正向信号"
        elif dense_stock_pool and neg_score <= 1:
            pred = 1
            reason = "连续选股浏览"

    if pred == 1 and only_weak_positive:
        pred = 0
        reason = "单条弱正向"

    detail = {
        "pos_score": round(pos_score, 3),
        "neg_score": round(neg_score, 3),
        "positive_query_count": positive_query_count,
        "negative_query_count": negative_query_count,
        "stock_query_count": stock_query_count,
        "pos_hits": dict(pos_hits),
        "neg_hits": dict(neg_hits),
        "signals": signals[:8],
    }
    return pred, reason, detail


def evaluate(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    tp = fp = fn = tn = 0
    fp_samples = []
    fn_samples = []
    for row in results:
        label = int(row["label"])
        pred = int(row["prediction"])
        if label == 1 and pred == 1:
            tp += 1
        elif label == 0 and pred == 1:
            fp += 1
            fp_samples.append(row)
        elif label == 1 and pred == 0:
            fn += 1
            fn_samples.append(row)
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
        "FP_samples": fp_samples[:50],
        "FN_samples": fn_samples[:50],
    }


def run(args: argparse.Namespace) -> Dict[str, Any]:
    users = load_data(args.input)
    results: List[Dict[str, Any]] = []
    reason_counter: Counter = Counter()
    pos_hit_counter: Counter = Counter()
    neg_hit_counter: Counter = Counter()

    for user in users:
        queries = preprocess_queries(
            user["query_info"],
            top_n=args.top_n,
            top_days=args.top_days,
            dedup_key=args.dedup_key,
            equity_only=False,
            log_source_filter=args.log_source,
        )
        pred, reason, detail = score_user(queries)
        reason_counter[reason] += 1
        pos_hit_counter.update(detail.get("pos_hits", {}))
        neg_hit_counter.update(detail.get("neg_hits", {}))
        results.append(
            {
                "user_id": user["user_info"].get("user_id", ""),
                "label": int(user.get("label", 0)),
                "prediction": pred,
                "reason": reason,
                "finance_query_count": len(queries),
                "finance_queries": [
                    {"query": q.get("query", ""), "query_type": q.get("query_type", ""), "date": q.get("date", "")}
                    for q in queries[:10]
                ],
                "detail": detail,
            }
        )

    metrics = evaluate(results)
    return {
        "config": {
            "input": args.input,
            "top_n": args.top_n,
            "top_days": args.top_days,
            "dedup_key": args.dedup_key,
            "log_source": args.log_source,
        },
        "metrics": {k: v for k, v in metrics.items() if not k.endswith("_samples")},
        "reason_distribution": dict(reason_counter),
        "positive_rule_hit_distribution": dict(pos_hit_counter),
        "negative_rule_hit_distribution": dict(neg_hit_counter),
        "error_analysis": {
            "FP_samples": metrics["FP_samples"],
            "FN_samples": metrics["FN_samples"],
        },
        "all_results": results,
    }


def write_report(output: Dict[str, Any], report_path: str) -> None:
    m = output["metrics"]
    lines = [
        "# 正负画像规则用户级评估",
        "",
        "## 评估配置",
        f"- 输入样本：`{output['config']['input']}`",
        f"- 用户近期 query：最近 `{output['config']['top_days']}` 天、最多 `{output['config']['top_n']}` 条金融 query",
        "- 规则来源：正向整体画像 + 负向画像对比总结",
        "",
        "## 效果指标",
        f"- 总样本：{m['total']}，正样本：{m['positive_count']}，负样本：{m['negative_count']}",
        f"- Accuracy：{m['accuracy']}",
        f"- Precision：{m['precision']}",
        f"- Recall：{m['recall']}",
        f"- F1：{m['f1']}",
        f"- 混淆矩阵：TP={m['confusion_matrix']['TP']}，FP={m['confusion_matrix']['FP']}，FN={m['confusion_matrix']['FN']}，TN={m['confusion_matrix']['TN']}",
        "",
        "## 规则命中分布",
        "### 正向规则",
    ]
    for key, value in sorted(output["positive_rule_hit_distribution"].items(), key=lambda x: -x[1]):
        lines.append(f"- `{key}`：{value}")
    lines.extend(["", "### 负向规则"])
    for key, value in sorted(output["negative_rule_hit_distribution"].items(), key=lambda x: -x[1]):
        lines.append(f"- `{key}`：{value}")
    lines.extend([
        "",
        "## 初步结论",
        "- 该规则是基于画像抽象出的用户级启发式规则，可解释性较强。",
        "- 当前规则主要验证画像信号是否能区分正负人群，不等同于最终上线规则。",
        "- 后续可重点看 FP/FN 样本，继续调整弱正向词和负向排除词。",
    ])
    Path(report_path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="正负画像规则用户级评估")
    parser.add_argument("--input", default="/ssd3/qianxiyu/task/Finance_task/test_sample.json")
    parser.add_argument("--output", default="/ssd3/qianxiyu/task/Finance_task/query_cluster_mining/persona_rule_eval.json")
    parser.add_argument("--report", default="/ssd3/qianxiyu/task/Finance_task/query_cluster_mining/persona_rule_eval.md")
    parser.add_argument("--top-n", type=int, default=15)
    parser.add_argument("--top-days", type=int, default=30)
    parser.add_argument("--dedup-key", default="query", choices=["query", "query_type_query"])
    parser.add_argument("--log-source", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = run(args)
    Path(args.output).write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    write_report(output, args.report)
    print(json.dumps(output["metrics"], ensure_ascii=False, indent=2))
    print(f"结果已写入：{args.output}")
    print(f"报告已写入：{args.report}")


if __name__ == "__main__":
    main()
