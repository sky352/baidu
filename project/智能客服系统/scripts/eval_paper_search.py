#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Paper Assistant 检索评测脚本

支持两种模式：
1. run   : 调用当前项目的 paper_search Agent 生成预测并计算检索指标
2. score : 对已有预测文件打分
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, 1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no} 不是合法 JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_no} 必须是 JSON object")
            rows.append(row)
    return rows


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def unique_preserve_order(items: Sequence[str]) -> List[str]:
    seen = set()
    output: List[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            output.append(item)
    return output


def normalize_gold_sample(sample: Dict[str, Any]) -> Dict[str, Any]:
    sample_id = str(sample.get("id", "")).strip()
    query = str(sample.get("query", "")).strip()
    if not sample_id:
        raise ValueError("检索评测样本缺少 id")
    if not query:
        raise ValueError(f"检索评测样本 {sample_id} 缺少 query")

    primary = str(sample.get("gold_primary_paper_id", "")).strip()
    if not primary:
        raise ValueError(f"检索评测样本 {sample_id} 缺少 gold_primary_paper_id")

    relevant = sample.get("gold_relevant_paper_ids", [])
    if not isinstance(relevant, list):
        raise ValueError(f"检索评测样本 {sample_id} 的 gold_relevant_paper_ids 必须是数组")

    relevant_ids = unique_preserve_order([str(item).strip() for item in relevant if str(item).strip()])
    if primary not in relevant_ids:
        relevant_ids.insert(0, primary)

    return {
        "id": sample_id,
        "query": query,
        "gold_primary_paper_id": primary,
        "gold_relevant_paper_ids": tuple(relevant_ids),
        "notes": str(sample.get("notes", "")),
    }


def extract_prediction_payload(row: Dict[str, Any]) -> Dict[str, Any]:
    if isinstance(row.get("raw_prediction"), dict):
        return row["raw_prediction"]
    if isinstance(row.get("prediction"), dict):
        return row["prediction"]
    return row


def extract_prediction_view(prediction: Dict[str, Any]) -> Dict[str, Any]:
    papers = prediction.get("papers", [])
    if not isinstance(papers, list):
        papers = []

    ranked_ids: List[str] = []
    for paper in papers:
        if not isinstance(paper, dict):
            continue
        paper_id = str(paper.get("paper_id", "")).strip()
        if paper_id:
            ranked_ids.append(paper_id)

    ranked_ids = unique_preserve_order(ranked_ids)
    return {
        "ranked_paper_ids": tuple(ranked_ids),
        "total_hits": int(prediction.get("total_hits", len(ranked_ids)) or 0),
    }


def recall_at_k(ranked_ids: Sequence[str], relevant_ids: Sequence[str], k: int) -> float:
    relevant = set(relevant_ids)
    if not relevant:
        return 0.0
    return 1.0 if any(item in relevant for item in ranked_ids[:k]) else 0.0


def mrr_score(ranked_ids: Sequence[str], primary_paper_id: str) -> float:
    for idx, paper_id in enumerate(ranked_ids, 1):
        if paper_id == primary_paper_id:
            return 1.0 / idx
    return 0.0


def ndcg_at_k(ranked_ids: Sequence[str], relevant_ids: Sequence[str], k: int) -> float:
    relevant = set(relevant_ids)
    if not relevant:
        return 0.0

    dcg = 0.0
    for idx, paper_id in enumerate(ranked_ids[:k], 1):
        if paper_id in relevant:
            dcg += 1.0 / _log2(idx + 1)

    ideal_hits = min(len(relevant), k)
    if ideal_hits == 0:
        return 0.0
    idcg = sum(1.0 / _log2(idx + 1) for idx in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def _log2(value: int) -> float:
    import math
    return math.log2(value)


def build_metrics(gold_rows: List[Dict[str, Any]], prediction_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    gold_map = {}
    for row in gold_rows:
        normalized = normalize_gold_sample(row)
        gold_map[normalized["id"]] = normalized

    prediction_map = {}
    for row in prediction_rows:
        row_id = str(row.get("id", "")).strip()
        if row_id:
            prediction_map[row_id] = row

    missing = [sample_id for sample_id in gold_map if sample_id not in prediction_map]
    if missing:
        missing_display = ", ".join(missing[:10])
        raise ValueError(f"预测文件缺少样本: {missing_display}")

    total = len(gold_map)
    top1_correct = 0
    recall1_sum = 0.0
    recall3_sum = 0.0
    recall5_sum = 0.0
    mrr_sum = 0.0
    ndcg5_sum = 0.0
    avg_returned = 0.0
    misses: List[Dict[str, Any]] = []

    for sample_id, gold in gold_map.items():
        payload = extract_prediction_payload(prediction_map[sample_id])
        pred = extract_prediction_view(payload)

        ranked_ids = pred["ranked_paper_ids"]
        avg_returned += len(ranked_ids)

        if ranked_ids and ranked_ids[0] == gold["gold_primary_paper_id"]:
            top1_correct += 1

        recall1_sum += recall_at_k(ranked_ids, gold["gold_relevant_paper_ids"], 1)
        recall3_sum += recall_at_k(ranked_ids, gold["gold_relevant_paper_ids"], 3)
        recall5_sum += recall_at_k(ranked_ids, gold["gold_relevant_paper_ids"], 5)
        mrr_sum += mrr_score(ranked_ids, gold["gold_primary_paper_id"])
        ndcg5_sum += ndcg_at_k(ranked_ids, gold["gold_relevant_paper_ids"], 5)

        if gold["gold_primary_paper_id"] not in ranked_ids[:5]:
            misses.append(
                {
                    "id": sample_id,
                    "query": gold["query"],
                    "gold_primary_paper_id": gold["gold_primary_paper_id"],
                    "gold_relevant_paper_ids": list(gold["gold_relevant_paper_ids"]),
                    "pred_ranked_paper_ids": list(ranked_ids[:5]),
                    "notes": gold["notes"],
                }
            )

    return {
        "total_samples": total,
        "top1_accuracy": round(top1_correct / total, 4) if total else 0.0,
        "recall_at_1": round(recall1_sum / total, 4) if total else 0.0,
        "recall_at_3": round(recall3_sum / total, 4) if total else 0.0,
        "recall_at_5": round(recall5_sum / total, 4) if total else 0.0,
        "mrr": round(mrr_sum / total, 4) if total else 0.0,
        "ndcg_at_5": round(ndcg5_sum / total, 4) if total else 0.0,
        "avg_returned_candidates": round(avg_returned / total, 4) if total else 0.0,
        "miss_count_top5": len(misses),
        "misses_top5": misses,
    }


def print_report(report: Dict[str, Any]) -> None:
    print("=== Paper Assistant Search Evaluation ===")
    print(f"样本数: {report['total_samples']}")
    print(f"Top1 Accuracy        : {report['top1_accuracy']:.4f}")
    print(f"Recall@1 / @3 / @5   : {report['recall_at_1']:.4f} / {report['recall_at_3']:.4f} / {report['recall_at_5']:.4f}")
    print(f"MRR                  : {report['mrr']:.4f}")
    print(f"nDCG@5               : {report['ndcg_at_5']:.4f}")
    print(f"平均返回候选数         : {report['avg_returned_candidates']:.2f}")
    print(f"Top5 未命中样本数      : {report['miss_count_top5']}")


def save_report(path: Optional[Path], report: Dict[str, Any]) -> None:
    if not path:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)


async def run_live_predictions(dataset_rows: List[Dict[str, Any]], disable_external_search: bool) -> List[Dict[str, Any]]:
    if disable_external_search:
        os.environ["PAPER_EXTERNAL_SEARCH"] = "false"

    from agentscope.message import Msg
    from agents.lazy_agent_registry import LazyAgentRegistry

    registry = LazyAgentRegistry(model=None, cache={}, memory_manager=None)
    agent = registry["paper_search"]

    outputs: List[Dict[str, Any]] = []
    for index, raw_sample in enumerate(dataset_rows, 1):
        sample = normalize_gold_sample(raw_sample)
        print(f"[{index}/{len(dataset_rows)}] evaluating {sample['id']} ...", file=sys.stderr)

        payload = {
            "context": {
                "rewritten_query": sample["query"],
                "recent_dialogue": [],
            }
        }
        response = await agent.reply(Msg(name="user", content=json.dumps(payload, ensure_ascii=False), role="user"))
        raw_prediction = json.loads(response.content) if isinstance(response.content, str) else response.content
        outputs.append(
            {
                "id": sample["id"],
                "query": sample["query"],
                "raw_prediction": raw_prediction,
            }
        )
    return outputs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Paper Assistant 检索评测脚本")
    subparsers = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--dataset", required=True, help="Gold dataset jsonl 路径")
    common.add_argument("--report-out", help="评测报告 JSON 输出路径")

    run_parser = subparsers.add_parser("run", parents=[common], help="直接调用当前 paper_search Agent 评测")
    run_parser.add_argument("--predictions-out", help="预测结果 jsonl 输出路径")
    run_parser.add_argument("--disable-external-search", action="store_true", help="仅评测本地 PaperDB 检索")

    score_parser = subparsers.add_parser("score", parents=[common], help="对已有预测文件打分")
    score_parser.add_argument("--predictions-in", required=True, help="预测结果 jsonl 路径")

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    dataset_rows = load_jsonl(Path(args.dataset).resolve())

    if args.command == "run":
        predictions = asyncio.run(
            run_live_predictions(
                dataset_rows=dataset_rows,
                disable_external_search=args.disable_external_search,
            )
        )
        if args.predictions_out:
            write_jsonl(Path(args.predictions_out).resolve(), predictions)
    else:
        predictions = load_jsonl(Path(args.predictions_in).resolve())

    report = build_metrics(dataset_rows, predictions)
    print_report(report)
    save_report(Path(args.report_out).resolve() if args.report_out else None, report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
