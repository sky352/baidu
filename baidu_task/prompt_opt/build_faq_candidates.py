#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build draft FAQ candidates from existing badcases.

This script does not call an LLM. It clusters existing badcases by confusion
pattern and trigger tags, then emits auditable FAQ drafts as JSONL.
"""

import argparse
import hashlib
import json
import os
import re
import sys
from collections import Counter, defaultdict
from typing import Any, Dict, Iterable, List, Sequence, Tuple

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from prompt_optimizer import normalize_text
from task_config import load_prompt_task, load_runtime_defaults


Record = Dict[str, Any]
ClusterKey = Tuple[str, str, str, str]


DEFAULT_TASK_CONFIG = os.path.join(CURRENT_DIR, "configs", "yangsheng_intent.json")
DEFAULT_OUT_PATH = os.path.join(CURRENT_DIR, "faq", "yangsheng_faq_candidates.jsonl")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="从已有 badcase 自动抽取 FAQ 候选草稿")
    parser.add_argument("--task-config", default=DEFAULT_TASK_CONFIG, help="任务 JSON 配置路径")
    parser.add_argument("--prior-errors", default="", help="已有模型输出文件，通常包含 errors 字段")
    parser.add_argument("--history-log", default="", help="优化器 history_log.json，可抽取 regression_badcases")
    parser.add_argument("--badcase-file", action="append", default=[], help="额外 badcase 文件，支持 JSON/JSONL，可传多次")
    parser.add_argument("--out", default=DEFAULT_OUT_PATH, help="输出 FAQ candidates JSONL 路径")
    parser.add_argument("--min-cluster-size", type=int, default=2, help="至少多少条 badcase 才生成 FAQ 候选")
    parser.add_argument("--max-examples", type=int, default=8, help="每个 FAQ 候选保留的代表样本数")
    parser.add_argument("--top-k", type=int, default=80, help="最多输出多少个 FAQ 候选")
    return parser.parse_args()


def load_json_or_jsonl(path: str) -> Any:
    if not path or not os.path.exists(path):
        return None
    if path.endswith(".jsonl"):
        rows = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return rows
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def ensure_list(value: Any) -> List[Any]:
    if isinstance(value, list):
        return value
    if isinstance(value, dict):
        for key in ("errors", "badcases", "items", "data"):
            if isinstance(value.get(key), list):
                return value[key]
    return []


def normalize_trigger_tags(value: Any, query: str, task: Any) -> List[str]:
    tags: List[str] = []
    if isinstance(value, list):
        tags = [normalize_text(x) for x in value if normalize_text(x)]
    elif isinstance(value, str) and value.strip():
        tags = [normalize_text(x) for x in re.split(r"[,，/|\s]+", value) if normalize_text(x)]
    if not tags:
        tags = task.label_schema.detect_triggers(query)
    return tags or ["其他"]


def normalize_badcase(raw: Record, source_type: str, source_path: str, task: Any) -> Record:
    query = normalize_text(raw.get("query") or raw.get("q") or raw.get(task.query_field))
    gold = task.label_schema.normalize_l1(raw.get("gold") or raw.get("gt") or raw.get("gold_l1") or raw.get(task.gold_l1_field))
    pred = task.label_schema.normalize_l1(raw.get("pred") or raw.get("prediction") or raw.get("prediction_l1") or raw.get("model_pred"))
    gold_l2 = normalize_text(raw.get("gold_l2") or raw.get(task.gold_l2_field))
    pred_l2 = normalize_text(raw.get("pred_l2") or raw.get("prediction_l2"))
    if gold_l2:
        gold_l2 = task.label_schema.normalize_l2(gold_l2, gold)
    if pred_l2:
        pred_l2 = task.label_schema.normalize_l2(pred_l2, pred)
    err_type = normalize_text(raw.get("type") or raw.get("err_type") or "分类错误")
    tags = normalize_trigger_tags(raw.get("trigger_tags"), query, task)

    return {
        "query": query,
        "gold": gold,
        "pred": pred,
        "gold_l2": gold_l2,
        "pred_l2": pred_l2,
        "type": err_type,
        "trigger_tags": tags,
        "source_type": source_type,
        "source_path": source_path,
    }


def load_prior_errors(path: str, task: Any) -> List[Record]:
    data = load_json_or_jsonl(path)
    out: List[Record] = []
    for item in ensure_list(data):
        if not isinstance(item, dict):
            continue
        badcase = normalize_badcase(item, "prior_errors", path, task)
        if is_valid_badcase(badcase):
            out.append(badcase)
    return out


def load_history_badcases(path: str, task: Any) -> List[Record]:
    data = load_json_or_jsonl(path)
    out: List[Record] = []
    for event in ensure_list(data):
        if not isinstance(event, dict):
            continue
        for key in ("regression_badcases", "badcases", "recent_badcases"):
            for item in ensure_list(event.get(key)):
                if not isinstance(item, dict):
                    continue
                badcase = normalize_badcase(item, f"history_log.{key}", path, task)
                if is_valid_badcase(badcase):
                    out.append(badcase)
    return out


def load_extra_badcases(paths: Sequence[str], task: Any) -> List[Record]:
    out: List[Record] = []
    for path in paths:
        data = load_json_or_jsonl(path)
        for item in ensure_list(data):
            if not isinstance(item, dict):
                continue
            badcase = normalize_badcase(item, "badcase_file", path, task)
            if is_valid_badcase(badcase):
                out.append(badcase)
    return out


def is_valid_badcase(x: Record) -> bool:
    query = normalize_text(x.get("query"))
    gold = normalize_text(x.get("gold"))
    pred = normalize_text(x.get("pred"))
    gold_l2 = normalize_text(x.get("gold_l2"))
    pred_l2 = normalize_text(x.get("pred_l2"))
    return bool(query and gold and pred and (gold != pred or (gold_l2 and gold_l2 != pred_l2)))


def dedupe_badcases(items: Iterable[Record]) -> List[Record]:
    seen = set()
    out: List[Record] = []
    for x in items:
        sig = (
            normalize_text(x.get("query")),
            normalize_text(x.get("gold")),
            normalize_text(x.get("pred")),
            normalize_text(x.get("gold_l2")),
            normalize_text(x.get("pred_l2")),
        )
        if sig in seen:
            continue
        seen.add(sig)
        out.append(x)
    return out


def top_trigger(tags: Sequence[str]) -> str:
    filtered = [normalize_text(x) for x in tags if normalize_text(x) and normalize_text(x) != "其他"]
    return filtered[0] if filtered else "其他"


def cluster_key(x: Record) -> ClusterKey:
    gold = normalize_text(x.get("gold"))
    pred = normalize_text(x.get("pred"))
    gold_l2 = normalize_text(x.get("gold_l2"))
    pred_l2 = normalize_text(x.get("pred_l2"))
    err_type = normalize_text(x.get("type"))
    tag = top_trigger(x.get("trigger_tags") or [])
    if gold == pred and gold_l2 and gold_l2 != pred_l2:
        return (gold, f"{pred}/{pred_l2 or '空'}", f"L2:{gold_l2}->{pred_l2 or '空'}", tag)
    return (gold, pred or "空", err_type or "L1错分", tag)


def label_phrase(gold: str, pred: str, detail: str) -> str:
    if detail.startswith("L2:"):
        return f"{gold} 二级标签边界"
    return f"{gold} 与 {pred} 的边界"


def build_question(gold: str, pred: str, detail: str, tag: str) -> str:
    boundary = label_phrase(gold, pred, detail)
    if tag and tag != "其他":
        return f"出现“{tag}”相关信号时，如何判断{boundary}？"
    return f"如何判断{boundary}？"


def build_answer(gold: str, pred: str, detail: str, tag: str, examples: Sequence[Record]) -> str:
    if detail.startswith("L2:"):
        l2_from_to = detail.replace("L2:", "")
        return (
            f"这类样本在一级标签 {gold} 下容易发生二级混淆（{l2_from_to}）。"
            "审核时应总结真实 gold 二级的必要触发条件，并补充容易被误判二级的排除条件。"
            "该 FAQ 是从 badcase 自动聚类生成的草稿，需要人工确认后再进入 active。"
        )
    if tag and tag != "其他":
        return (
            f"这类样本包含“{tag}”相关信号，但历史预测容易从 {gold} 误判为 {pred}。"
            f"规则应明确：只有满足 {gold} 的核心业务意图时才归 {gold}，同时补充会滑向 {pred} 的排除或收窄条件。"
            "该 FAQ 是从 badcase 自动聚类生成的草稿，需要人工确认具体判定口径。"
        )
    return (
        f"历史样本中存在 {gold} -> {pred} 的稳定混淆。"
        f"规则应补充 {gold} 的必要条件，以及容易误判成 {pred} 的反例边界。"
        "该 FAQ 是从 badcase 自动聚类生成的草稿，需要人工审核后再使用。"
    )


def select_examples(items: Sequence[Record], max_examples: int) -> List[Record]:
    ranked = sorted(
        items,
        key=lambda x: (
            -len(x.get("trigger_tags") or []),
            -len(normalize_text(x.get("query"))),
            normalize_text(x.get("query")),
        ),
    )
    return list(ranked[:max_examples])


def make_faq_id(task_name: str, key: ClusterKey) -> str:
    raw = "\t".join([task_name] + list(key))
    digest = hashlib.md5(raw.encode("utf-8")).hexdigest()[:10]
    safe_task = re.sub(r"[^a-zA-Z0-9_]+", "_", task_name).strip("_") or "task"
    return f"faq_{safe_task}_{digest}"


def build_candidate(task: Any, key: ClusterKey, items: Sequence[Record], max_examples: int) -> Record:
    gold, pred, detail, tag = key
    examples = select_examples(items, max_examples=max_examples)
    trigger_counts = Counter(tag for x in items for tag in (x.get("trigger_tags") or []))
    source_counts = Counter(normalize_text(x.get("source_type")) for x in items)
    related_labels = [x for x in [gold, pred.split("/")[0] if pred else pred] if x and x != "空"]
    related_labels = list(dict.fromkeys(related_labels))
    example_payload = [
        {
            "query": x.get("query", ""),
            "gold": x.get("gold", ""),
            "pred": x.get("pred", ""),
            "gold_l2": x.get("gold_l2", ""),
            "pred_l2": x.get("pred_l2", ""),
            "type": x.get("type", ""),
            "trigger_tags": x.get("trigger_tags", []),
        }
        for x in examples
    ]
    pred_base = pred.split("/")[0]
    return {
        "id": make_faq_id(task.name, key),
        "status": "draft",
        "question": build_question(gold, pred, detail, tag),
        "answer": build_answer(gold, pred, detail, tag, examples),
        "related_labels": related_labels,
        "tags": [x for x, _ in trigger_counts.most_common(8)],
        "positive_examples": [
            {"query": x["query"], "should_label": x.get("gold", ""), "should_l2": x.get("gold_l2", "")}
            for x in example_payload
        ],
        "negative_examples": [
            {"query": x["query"], "wrong_label_to_avoid": pred_base, "wrong_l2_to_avoid": x.get("pred_l2", "")}
            for x in example_payload
            if pred_base and pred_base != "空"
        ],
        "source": {
            "type": "badcase_cluster",
            "confusion": f"{gold} -> {pred}",
            "detail": detail,
            "cluster_size": len(items),
            "source_counts": dict(source_counts),
        },
        "evidence": example_payload,
    }


def write_jsonl(path: str, rows: Sequence[Record]) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def main() -> None:
    args = parse_args()
    task = load_prompt_task(args.task_config)
    defaults = load_runtime_defaults(args.task_config)
    prior_errors_path = args.prior_errors or str(defaults.get("prior_errors", ""))

    badcases: List[Record] = []
    if prior_errors_path:
        badcases.extend(load_prior_errors(prior_errors_path, task))
    if args.history_log:
        badcases.extend(load_history_badcases(args.history_log, task))
    if args.badcase_file:
        badcases.extend(load_extra_badcases(args.badcase_file, task))

    badcases = dedupe_badcases(badcases)
    clusters: Dict[ClusterKey, List[Record]] = defaultdict(list)
    for item in badcases:
        clusters[cluster_key(item)].append(item)

    ranked_clusters = sorted(
        clusters.items(),
        key=lambda kv: (-len(kv[1]), kv[0][0], kv[0][1], kv[0][2], kv[0][3]),
    )
    candidates = [
        build_candidate(task, key, items, max_examples=args.max_examples)
        for key, items in ranked_clusters
        if len(items) >= args.min_cluster_size
    ][: args.top_k]

    write_jsonl(args.out, candidates)
    print(json.dumps({
        "task": task.name,
        "badcases": len(badcases),
        "clusters": len(clusters),
        "faq_candidates": len(candidates),
        "out": os.path.abspath(args.out),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
