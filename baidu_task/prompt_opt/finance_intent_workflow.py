#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Finance intent workflow: P1 source -> patch -> P2 holdout.

This script keeps the loop compact and auditable:
1. Use P1-side source artifacts to mine representative hard negatives / regressions.
2. Build a small rule patch draft from the source buckets.
3. Attach P2 holdout metrics and guardrail clusters so the next iteration can be checked.

It does not call an LLM and does not run model evaluation.
"""

import argparse
import hashlib
import json
import os
import re
from collections import Counter, defaultdict
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

Record = Dict[str, Any]

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_SOURCE_DIR = os.path.join(CURRENT_DIR, "finance_prompt_opt_free_f1_eager_out")
DEFAULT_HOLDOUT_DIR = os.path.join(CURRENT_DIR, "finance_p2_eval_best_rules_only_bs512_out")
DEFAULT_OUT_DIR = os.path.join(CURRENT_DIR, "finance_intent_p1_p2_workflow_out")
DEFAULT_RULES = os.path.join(DEFAULT_SOURCE_DIR, "best_rules.txt")

CATEGORY_PATTERNS: Sequence[Tuple[str, str, Sequence[str]]] = [
    (
        "broad_prediction_or_operation",
        "宽泛预测/买卖操作问句",
        ["明天", "下周", "大涨", "暴涨", "还能涨", "还能上涨", "会涨", "会跌", "买入", "卖出", "长期持有", "怎么操作", "值得买吗", "值得买入", "可以长期持有"],
    ),
    (
        "stock_news_fundamental",
        "个股资讯/公告/基本面研究",
        ["公告", "业绩", "预告", "财报", "利好", "利空", "重组", "退市", "目标价", "股价", "消息", "股吧", "走势图", "板块", "龙头", "概念股", "估值"],
    ),
    (
        "trading_knowledge_rule",
        "交易知识/指标/规则/计算",
        ["量比", "换手率", "成本价", "总股本", "流通", "rsi", "k线", "打新", "申购", "中签", "交易时间", "开户", "门槛", "规则", "是什么意思", "怎么算"],
    ),
    (
        "fund_etf_or_macro",
        "基金ETF/指数/宏观泛金融",
        ["基金", "etf", "指数", "标普", "纳斯达克", "道琼斯", "港股", "美股", "黄金", "白银", "汇率", "债券"],
    ),
    (
        "service_like_terms",
        "服务/投顾疑似词",
        ["老师", "荐股", "推荐股票", "股票推荐", "投顾", "诊股", "带单", "交流群", "微信群", "直播", "课程", "服务", "靠谱吗", "正规"],
    ),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a compact P1->P2 finance intent workflow bundle")
    parser.add_argument("--source-summary", default=os.path.join(DEFAULT_SOURCE_DIR, "final_summary.json"))
    parser.add_argument("--source-history-log", default=os.path.join(DEFAULT_SOURCE_DIR, "history_log.json"))
    parser.add_argument("--source-badcases", default="", help="Optional source badcase file, JSON or JSONL")
    parser.add_argument("--source-candidates", default="", help="Optional source candidate JSONL")
    parser.add_argument("--holdout-summary", default=os.path.join(DEFAULT_HOLDOUT_DIR, "p2_full_summary.json"))
    parser.add_argument("--holdout-badcases", default=os.path.join(DEFAULT_HOLDOUT_DIR, "p2_badcases.json"))
    parser.add_argument("--holdout-candidates", default=os.path.join(DEFAULT_HOLDOUT_DIR, "p2_hard_negative_candidates.jsonl"))
    parser.add_argument("--rules", default=DEFAULT_RULES)
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--max-per-category", type=int, default=8)
    parser.add_argument("--max-fn-samples", type=int, default=16)
    parser.add_argument("--max-holdout-guardrails", type=int, default=12)
    return parser.parse_args()


def read_json(path: str, default: Any) -> Any:
    if not path or not os.path.exists(path):
        return default
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def read_jsonl(path: str) -> List[Record]:
    if not path or not os.path.exists(path):
        return []
    rows: List[Record] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                rows.append(obj)
    return rows


def read_text(path: str) -> str:
    if not path or not os.path.exists(path):
        return ""
    with open(path, "r", encoding="utf-8") as f:
        return f.read().strip()


def write_json(path: str, obj: Any) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def write_jsonl(path: str, rows: Sequence[Record]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def normalize_text(value: Any) -> str:
    return str(value or "").strip()


def sample_hash(query: str, gold: str, pred: str) -> str:
    raw = f"{gold}\t{pred}\t{query}"
    return hashlib.md5(raw.encode("utf-8")).hexdigest()[:12]


def normalize_badcase(raw: Record, stage: str, source_path: str) -> Optional[Record]:
    query = normalize_text(raw.get("query") or raw.get("q") or raw.get("text"))
    gold = normalize_text(raw.get("gold") or raw.get("gt") or raw.get("gold_l1") or raw.get("label"))
    pred = normalize_text(raw.get("pred") or raw.get("prediction") or raw.get("prediction_l1") or raw.get("prev_pred"))
    gold_l2 = normalize_text(raw.get("gold_l2") or raw.get("gold_l2_label"))
    pred_l2 = normalize_text(raw.get("pred_l2") or raw.get("prediction_l2"))
    if not query or not gold or not pred or gold == pred:
        return None
    return {
        "query": query,
        "gold": gold,
        "pred": pred,
        "gold_l2": gold_l2,
        "pred_l2": pred_l2,
        "type": normalize_text(raw.get("type") or raw.get("err_type") or raw.get("error_type") or "分类错误"),
        "trigger_tags": raw.get("trigger_tags") if isinstance(raw.get("trigger_tags"), list) else [],
        "raw_snippet": normalize_text(raw.get("raw_snippet") or raw.get("raw_output") or raw.get("reason")),
        "stage": stage,
        "source_path": source_path,
        "sample_id": raw.get("sample_id") or sample_hash(query, gold, pred),
    }


def load_json_or_jsonl(path: str) -> Any:
    if not path or not os.path.exists(path):
        return None
    if path.endswith(".jsonl"):
        return read_jsonl(path)
    return read_json(path, None)


def ensure_list(value: Any) -> List[Any]:
    if isinstance(value, list):
        return value
    if isinstance(value, dict):
        for key in ("errors", "badcases", "items", "data", "regression_badcases"):
            if isinstance(value.get(key), list):
                return value[key]
    return []


def load_history_badcases(path: str, stage: str) -> List[Record]:
    data = load_json_or_jsonl(path)
    if not isinstance(data, list):
        return []
    out: List[Record] = []
    for event in data:
        if not isinstance(event, dict):
            continue
        for key in ("regression_badcases", "badcases", "recent_badcases"):
            for item in ensure_list(event.get(key)):
                if not isinstance(item, dict):
                    continue
                row = normalize_badcase(item, stage, path)
                if row:
                    out.append(row)
    return out


def load_flat_badcases(path: str, stage: str) -> List[Record]:
    data = load_json_or_jsonl(path)
    rows = ensure_list(data)
    out: List[Record] = []
    for item in rows:
        if not isinstance(item, dict):
            continue
        row = normalize_badcase(item, stage, path)
        if row:
            out.append(row)
    return out


def dedupe_rows(rows: Iterable[Record]) -> List[Record]:
    seen = set()
    out: List[Record] = []
    for x in rows:
        sig = (normalize_text(x.get("query")), normalize_text(x.get("gold")), normalize_text(x.get("pred")), normalize_text(x.get("gold_l2")), normalize_text(x.get("pred_l2")))
        if sig in seen:
            continue
        seen.add(sig)
        out.append(x)
    return out


def classify_category(query: str, trigger_tags: Any) -> Tuple[str, str, List[str]]:
    q = normalize_text(query).lower()
    for category, title, terms in CATEGORY_PATTERNS:
        hits = [term for term in terms if term.lower() in q]
        if hits:
            return category, title, hits[:8]
    tag_text = "/".join(normalize_text(x) for x in (trigger_tags or []) if normalize_text(x))
    if "决策" in tag_text:
        return "decision_signal_other", "其他决策信号", []
    if "资讯" in tag_text:
        return "info_signal_other", "其他资讯信号", []
    if "服务" in tag_text:
        return "service_signal_other", "其他服务信号", []
    return "other", "其他", []


def rank_sample(x: Record) -> Tuple[int, int, str]:
    query = normalize_text(x.get("query"))
    reason = normalize_text(x.get("raw_snippet") or x.get("raw_output"))
    return (-len(reason), -len(query), query)


def collect_evidence(candidates: Sequence[Record], stage: str) -> List[Record]:
    out: List[Record] = []
    for cand in candidates:
        for item in cand.get("evidence") or []:
            if not isinstance(item, dict):
                continue
            query = normalize_text(item.get("query"))
            gold = normalize_text(item.get("gold"))
            pred = normalize_text(item.get("pred"))
            if not query or not gold or not pred or gold == pred:
                continue
            out.append({
                "query": query,
                "gold": gold,
                "pred": pred,
                "gold_l2": normalize_text(item.get("gold_l2")),
                "pred_l2": normalize_text(item.get("pred_l2")),
                "type": normalize_text(item.get("type") or "分类错误"),
                "trigger_tags": item.get("trigger_tags") if isinstance(item.get("trigger_tags"), list) else [],
                "raw_snippet": normalize_text(cand.get("question") or cand.get("answer") or ""),
                "stage": stage,
                "source_path": "candidate_evidence",
                "sample_id": sample_hash(query, gold, pred),
            })
    return out


def collect_source_records(args: argparse.Namespace) -> List[Record]:
    rows: List[Record] = []
    rows.extend(load_history_badcases(args.source_history_log, "source_history"))
    rows.extend(load_flat_badcases(args.source_badcases, "source_badcases"))
    source_candidates = read_jsonl(args.source_candidates)
    rows.extend(collect_evidence(source_candidates, "source_candidate_evidence"))
    return dedupe_rows(rows)


def collect_holdout_records(args: argparse.Namespace) -> List[Record]:
    rows: List[Record] = []
    rows.extend(load_flat_badcases(args.holdout_badcases, "holdout_badcases"))
    holdout_candidates = read_jsonl(args.holdout_candidates)
    rows.extend(collect_evidence(holdout_candidates, "holdout_candidate_evidence"))
    return dedupe_rows(rows)


def summarize_buckets(rows: Sequence[Record], top_k: int = 8) -> List[Record]:
    buckets: Dict[str, List[Record]] = defaultdict(list)
    for row in rows:
        category, title, hits = classify_category(row.get("query", ""), row.get("trigger_tags"))
        enriched = dict(row)
        enriched["category"] = category
        enriched["category_title"] = title
        enriched["matched_terms"] = hits
        buckets[category].append(enriched)

    out: List[Record] = []
    for category, items in sorted(buckets.items(), key=lambda kv: (-len(kv[1]), kv[0]))[:top_k]:
        top_terms = Counter(term for item in items for term in item.get("matched_terms", [])).most_common(12)
        out.append({
            "category": category,
            "category_title": items[0]["category_title"] if items else category,
            "count": len(items),
            "top_terms": dict(top_terms),
            "sample_queries": [item["query"] for item in sorted(items, key=rank_sample)[:3]],
        })
    return out


def select_source_samples(rows: Sequence[Record], max_per_category: int, max_fn_samples: int) -> Tuple[List[Record], List[Record]]:
    fp_buckets: Dict[str, List[Record]] = defaultdict(list)
    fn_items: List[Record] = []
    for row in rows:
        category, title, hits = classify_category(row.get("query", ""), row.get("trigger_tags"))
        enriched = dict(row)
        enriched["category"] = category
        enriched["category_title"] = title
        enriched["matched_terms"] = hits
        if normalize_text(row.get("gold")) == "0" and normalize_text(row.get("pred")) == "1":
            enriched["bucket"] = "hard_negative_fp"
            fp_buckets[category].append(enriched)
        elif normalize_text(row.get("gold")) == "1" and normalize_text(row.get("pred")) == "0":
            enriched["bucket"] = "missed_positive_fn"
            fn_items.append(enriched)

    curated: List[Record] = []
    cluster_summary: List[Record] = []
    for category, items in sorted(fp_buckets.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        selected = sorted(items, key=rank_sample)[:max_per_category]
        curated.extend(selected)
        cluster_summary.append({
            "bucket": "hard_negative_fp",
            "category": category,
            "category_title": selected[0]["category_title"] if selected else category,
            "count": len(items),
            "selected": len(selected),
            "top_terms": dict(Counter(term for item in items for term in item.get("matched_terms", [])).most_common(12)),
        })

    fn_selected = sorted(fn_items, key=rank_sample)[:max_fn_samples]
    curated.extend(fn_selected)
    if fn_items:
        cluster_summary.append({
            "bucket": "missed_positive_fn",
            "category": "positive_recall_guard",
            "category_title": "正例召回保护样本",
            "count": len(fn_items),
            "selected": len(fn_selected),
            "top_terms": dict(Counter(term for item in fn_items for term in item.get("matched_terms", [])).most_common(12)),
        })

    cleaned: List[Record] = []
    for row in curated:
        cleaned.append({
            "sample_id": row.get("sample_id") or sample_hash(row.get("query", ""), row.get("gold", ""), row.get("pred", "")),
            "stage": row.get("stage", "source"),
            "bucket": row.get("bucket", ""),
            "category": row.get("category", ""),
            "category_title": row.get("category_title", ""),
            "gold": row.get("gold", ""),
            "pred": row.get("pred", ""),
            "trigger_tags": row.get("trigger_tags", []),
            "matched_terms": row.get("matched_terms", []),
            "query": row.get("query", ""),
            "model_reason": row.get("raw_snippet", ""),
            "source_path": row.get("source_path", ""),
        })
    return cleaned, cluster_summary


def make_rule_patch(source_clusters: Sequence[Record], source_summary: Record, holdout_summary: Record, holdout_guardrails: Sequence[Record]) -> str:
    source_metrics = source_summary.get("best_valid_metrics") or source_summary.get("metrics") or {}
    holdout_metrics = holdout_summary.get("metrics", {}) if isinstance(holdout_summary, dict) else {}

    def _metric_text(metrics: Dict[str, Any]) -> List[str]:
        return [
            f"- precision={metrics.get('binary_precision', 0.0)}",
            f"- recall={metrics.get('binary_recall', 0.0)}",
            f"- f1={metrics.get('binary_f1', 0.0)}",
            f"- total={metrics.get('total', 0)}",
            f"- tp={metrics.get('tp', 0)} fp={metrics.get('fp', 0)} fn={metrics.get('fn', 0)} tn={metrics.get('tn', 0)}",
        ]

    lines = [
        "[Finance Intent Rule Patch Draft v2]",
        "",
        "目标：联合 P1/source 与 P2-dev 错例优化用户级投顾/投教转化边界，P2-holdout 只做最终验证。",
        "",
        "Source 侧指标：",
        *_metric_text(source_metrics),
        "",
        "Holdout 侧指标：",
        *_metric_text(holdout_metrics),
        f"- holdout_positive_base_rate={holdout_summary.get('positive_base_rate', 0.0)}",
        f"- holdout_lift={holdout_summary.get('lift', 0.0)}",
        "",
        "建议补丁（只动边界，不重写整套规则）：",
        "1. 先按搜索间隔划分会话，联合判断短时密度、跨天持续、主题连贯性和从早到晚的意图演进。",
        "2. 正类是较高投顾/投教转化可能，不是普通股票决策意图；长期持有、目标价、能买吗或高频看盘都不能单独判1。",
        "3. 对“靠谱/正规的吗/开户/公司/岗位/投诉”类词，默认按资讯或资质验证处理，除非上下文明确是要找投资建议服务。",
        "4. 无显式服务词时，持续决策困难、持仓痛点、外部建议依赖和系统学习路径可以组合支持正类，避免召回只依赖关键词。",
        "5. reason 必须概括决定标签的时序与内容组合证据；证据孤立、主题无关或仍属自主研究时保持0。",
        "",
        "Source 侧主要误报簇：",
    ]
    for idx, item in enumerate(source_clusters[:5], start=1):
        lines.append(
            f"{idx}. {item.get('category_title')} | count={item.get('count')} | selected={item.get('selected')} | top_terms={item.get('top_terms')}"
        )
    if holdout_guardrails:
        lines.extend(["", "Holdout 侧守卫样本："])
        for idx, item in enumerate(holdout_guardrails[:6], start=1):
            lines.append(
                f"{idx}. {item.get('category_title')} | count={item.get('count')} | sample_queries={item.get('sample_queries')}"
            )
    lines.extend([
        "",
        "验收条件：",
        "- P2 precision 必须回升；",
        "- P2 pred_positive_rate 需要向真实基率靠拢；",
        "- source 上 recall 不可断崖式下降；",
        "- source/P2 的高频误报类别必须被明显压制。",
    ])
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    source_summary = read_json(args.source_summary, {})
    holdout_summary = read_json(args.holdout_summary, {})
    rules_text = read_text(args.rules)

    source_rows = collect_source_records(args)
    if not source_rows:
        # Backward-compatible fallback: if source inputs are missing, fall back to the old single-stage badcase files.
        source_rows = dedupe_rows(load_flat_badcases(args.holdout_badcases, "fallback_holdout_as_source"))

    holdout_rows = collect_holdout_records(args)
    source_samples, source_clusters = select_source_samples(source_rows, args.max_per_category, args.max_fn_samples)
    holdout_guardrails = summarize_buckets(holdout_rows, top_k=args.max_holdout_guardrails)

    curated_path = os.path.join(args.out_dir, "source_curated_samples.jsonl")
    patch_path = os.path.join(args.out_dir, "rule_patch_draft.txt")
    manifest_path = os.path.join(args.out_dir, "workflow_manifest.json")

    write_jsonl(curated_path, source_samples)
    with open(patch_path, "w", encoding="utf-8") as f:
        f.write(make_rule_patch(source_clusters, source_summary, holdout_summary, holdout_guardrails))

    source_metrics = source_summary.get("best_valid_metrics") or source_summary.get("metrics") or {}
    holdout_metrics = holdout_summary.get("metrics", {}) if isinstance(holdout_summary, dict) else {}

    manifest = {
        "workflow": "finance_intent_p1_to_p2_hard_negative_patch",
        "version": "v2",
        "inputs": {
            "source_summary": os.path.abspath(args.source_summary),
            "source_history_log": os.path.abspath(args.source_history_log),
            "source_badcases": os.path.abspath(args.source_badcases) if args.source_badcases else "",
            "source_candidates": os.path.abspath(args.source_candidates) if args.source_candidates else "",
            "holdout_summary": os.path.abspath(args.holdout_summary),
            "holdout_badcases": os.path.abspath(args.holdout_badcases),
            "holdout_candidates": os.path.abspath(args.holdout_candidates),
            "rules": os.path.abspath(args.rules),
        },
        "outputs": {
            "manifest": os.path.abspath(manifest_path),
            "source_curated_samples": os.path.abspath(curated_path),
            "rule_patch_draft": os.path.abspath(patch_path),
        },
        "source_metrics": {
            "total": source_metrics.get("total"),
            "binary_precision": source_metrics.get("binary_precision"),
            "binary_recall": source_metrics.get("binary_recall"),
            "binary_f1": source_metrics.get("binary_f1"),
            "tp": source_metrics.get("tp"),
            "fp": source_metrics.get("fp"),
            "fn": source_metrics.get("fn"),
            "tn": source_metrics.get("tn"),
        },
        "holdout_metrics": {
            "total": holdout_metrics.get("total"),
            "binary_precision": holdout_metrics.get("binary_precision"),
            "binary_recall": holdout_metrics.get("binary_recall"),
            "binary_f1": holdout_metrics.get("binary_f1"),
            "tp": holdout_metrics.get("tp"),
            "fp": holdout_metrics.get("fp"),
            "fn": holdout_metrics.get("fn"),
            "tn": holdout_metrics.get("tn"),
            "positive_base_rate": holdout_summary.get("positive_base_rate"),
            "lift": holdout_summary.get("lift"),
        },
        "source_counts": {
            "source_rows": len(source_rows),
            "source_curated_samples": len(source_samples),
            "source_rule_chars": len(rules_text),
        },
        "holdout_counts": {
            "holdout_rows": len(holdout_rows),
            "holdout_guardrail_categories": len(holdout_guardrails),
        },
        "source_clusters": source_clusters,
        "holdout_guardrails": holdout_guardrails,
        "stages": [
            {"id": "01", "name": "source_badcase_bucketing", "output": "source_curated_samples.jsonl"},
            {"id": "02", "name": "source_to_patch_draft", "output": "rule_patch_draft.txt"},
            {"id": "03", "name": "p2_holdout_guardrails", "output": "workflow_manifest.json.holdout_guardrails"},
            {"id": "04", "name": "next_model_run", "output": "pending"},
        ],
    }
    write_json(manifest_path, manifest)
    print(json.dumps({
        "out_dir": os.path.abspath(args.out_dir),
        "source_rows": len(source_rows),
        "source_curated_samples": len(source_samples),
        "holdout_rows": len(holdout_rows),
        "holdout_guardrail_categories": len(holdout_guardrails),
        "files": manifest["outputs"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
