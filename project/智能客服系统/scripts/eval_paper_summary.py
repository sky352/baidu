#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Paper Assistant 论文摘要评测脚本

支持两种模式：
1. run   : 调用当前项目的 paper_summary Agent 生成预测并计算摘要指标
2. score : 对已有预测文件打分
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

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


def normalize_text(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip().lower()


def normalize_gold_sample(sample: Dict[str, Any]) -> Dict[str, Any]:
    sample_id = str(sample.get("id", "")).strip()
    query = str(sample.get("query", "")).strip()
    if not sample_id:
        raise ValueError("论文摘要评测样本缺少 id")
    if not query:
        raise ValueError(f"论文摘要评测样本 {sample_id} 缺少 query")

    summary_keywords = sample.get("gold_summary_keywords", [])
    evidence_keywords = sample.get("gold_evidence_keywords", [])
    if not isinstance(summary_keywords, list) or not isinstance(evidence_keywords, list):
        raise ValueError(f"论文摘要评测样本 {sample_id} 的关键词字段必须是数组")

    return {
        "id": sample_id,
        "paper_id": str(sample.get("paper_id", "")).strip(),
        "paper_title": str(sample.get("paper_title", "")).strip(),
        "query": query,
        "history": sample.get("history", []) if isinstance(sample.get("history", []), list) else [],
        "paper_pdf_path": str(sample.get("paper_pdf_path", "")).strip(),
        "gold_summary_keywords": [str(item).strip() for item in summary_keywords if str(item).strip()],
        "gold_evidence_keywords": [str(item).strip() for item in evidence_keywords if str(item).strip()],
        "gold_expected_basis": str(sample.get("gold_expected_basis", "")).strip(),
        "gold_short_answer": str(sample.get("gold_short_answer", "")).strip(),
        "notes": str(sample.get("notes", "")),
    }


def extract_prediction_payload(row: Dict[str, Any]) -> Dict[str, Any]:
    if isinstance(row.get("raw_prediction"), dict):
        return row["raw_prediction"]
    if isinstance(row.get("prediction"), dict):
        return row["prediction"]
    return row


def keyword_recall(text: str, keywords: List[str]) -> float:
    if not keywords:
        return 0.0
    normalized = normalize_text(text)
    hits = 0
    for keyword in keywords:
        if normalize_text(keyword) in normalized:
            hits += 1
    return hits / len(keywords)


def exact_match(text: str, gold: str) -> bool:
    if not gold:
        return False
    return normalize_text(text) == normalize_text(gold)


def extract_prediction_view(prediction: Dict[str, Any]) -> Dict[str, Any]:
    summary_points = prediction.get("summary_points", [])
    if not isinstance(summary_points, list):
        summary_points = []
    structured = prediction.get("structured_summary", {})
    if not isinstance(structured, dict):
        structured = {}

    return {
        "paper_id": str(prediction.get("paper_id", "")).strip(),
        "title": str(prediction.get("title", "")).strip(),
        "answer": str(prediction.get("answer", "")).strip(),
        "summary_basis": str(prediction.get("summary_basis", "")).strip(),
        "pdf_path": str(prediction.get("pdf_path", "")).strip(),
        "pdf_excerpt_preview": str(prediction.get("pdf_excerpt_preview", "")).strip(),
        "summary_points": [str(item).strip() for item in summary_points if str(item).strip()],
        "structured_summary": {
            "problem": str(structured.get("problem", "")).strip(),
            "method": str(structured.get("method", "")).strip(),
            "results": str(structured.get("results", "")).strip(),
            "use_cases": str(structured.get("use_cases", "")).strip(),
        },
    }


def build_metrics(gold_rows: List[Dict[str, Any]], prediction_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    gold_map = {normalize_gold_sample(row)["id"]: normalize_gold_sample(row) for row in gold_rows}
    prediction_map = {str(row.get("id", "")).strip(): row for row in prediction_rows if str(row.get("id", "")).strip()}

    missing = [sample_id for sample_id in gold_map if sample_id not in prediction_map]
    if missing:
        missing_display = ", ".join(missing[:10])
        raise ValueError(f"预测文件缺少样本: {missing_display}")

    total = len(gold_map)
    paper_match_count = 0
    basis_eval_count = 0
    basis_correct = 0
    exact_eval_count = 0
    exact_correct = 0
    summary_keyword_recall_sum = 0.0
    evidence_keyword_recall_sum = 0.0
    avg_summary_points = 0.0
    structured_field_coverage_sum = 0.0
    failures: List[Dict[str, Any]] = []

    for sample_id, gold in gold_map.items():
        payload = extract_prediction_payload(prediction_map[sample_id])
        pred = extract_prediction_view(payload)

        if gold["paper_id"] and pred["paper_id"] == gold["paper_id"]:
            paper_match_count += 1

        summary_recall = keyword_recall(pred["answer"], gold["gold_summary_keywords"])
        evidence_text = pred["pdf_excerpt_preview"] or pred["answer"]
        evidence_recall = keyword_recall(evidence_text, gold["gold_evidence_keywords"])
        summary_keyword_recall_sum += summary_recall
        evidence_keyword_recall_sum += evidence_recall
        avg_summary_points += len(pred["summary_points"])
        structured_values = [value for value in pred["structured_summary"].values() if value]
        structured_field_coverage_sum += len(structured_values) / 4.0

        if gold["gold_expected_basis"]:
            basis_eval_count += 1
            if pred["summary_basis"] == gold["gold_expected_basis"]:
                basis_correct += 1

        if gold["gold_short_answer"]:
            exact_eval_count += 1
            if exact_match(pred["answer"], gold["gold_short_answer"]):
                exact_correct += 1

        if summary_recall < 1.0 or evidence_recall < 1.0:
            failures.append(
                {
                    "id": sample_id,
                    "query": gold["query"],
                    "paper_id": gold["paper_id"],
                    "pred_paper_id": pred["paper_id"],
                    "summary_basis": pred["summary_basis"],
                    "summary_keyword_recall": round(summary_recall, 4),
                    "evidence_keyword_recall": round(evidence_recall, 4),
                    "notes": gold["notes"],
                }
            )

    return {
        "total_samples": total,
        "paper_match_accuracy": round(paper_match_count / total, 4) if total else 0.0,
        "avg_summary_keyword_recall": round(summary_keyword_recall_sum / total, 4) if total else 0.0,
        "avg_evidence_keyword_recall": round(evidence_keyword_recall_sum / total, 4) if total else 0.0,
        "basis_accuracy": round(basis_correct / basis_eval_count, 4) if basis_eval_count else None,
        "exact_match_accuracy": round(exact_correct / exact_eval_count, 4) if exact_eval_count else None,
        "avg_summary_points": round(avg_summary_points / total, 4) if total else 0.0,
        "structured_field_coverage": round(structured_field_coverage_sum / total, 4) if total else 0.0,
        "failure_count": len(failures),
        "failures": failures,
    }


def print_report(report: Dict[str, Any]) -> None:
    print("=== Paper Assistant Summary Evaluation ===")
    print(f"样本数: {report['total_samples']}")
    print(f"Paper Match Accuracy      : {report['paper_match_accuracy']:.4f}")
    print(f"Avg Summary Keyword Recall: {report['avg_summary_keyword_recall']:.4f}")
    print(f"Avg Evidence Keyword Rec. : {report['avg_evidence_keyword_recall']:.4f}")
    if report["basis_accuracy"] is not None:
        print(f"Basis Accuracy            : {report['basis_accuracy']:.4f}")
    if report["exact_match_accuracy"] is not None:
        print(f"Exact Match Accuracy      : {report['exact_match_accuracy']:.4f}")
    print(f"平均摘要要点数               : {report['avg_summary_points']:.2f}")
    print(f"Structured Field Coverage : {report['structured_field_coverage']:.4f}")
    print(f"失败样本数                  : {report['failure_count']}")


def save_report(path: Optional[Path], report: Dict[str, Any]) -> None:
    if not path:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)


async def run_live_predictions(dataset_rows: List[Dict[str, Any]], paper_db_path: str) -> List[Dict[str, Any]]:
    os.environ["PAPER_DB_PATH"] = paper_db_path

    from agentscope.message import Msg
    from agents.lazy_agent_registry import LazyAgentRegistry
    from models.paper_db import PaperDB

    paper_db = PaperDB(paper_db_path)
    paper_db.seed_demo_data()
    registry = LazyAgentRegistry(model=None, cache={}, memory_manager=None)
    agent = registry["paper_summary"]

    outputs: List[Dict[str, Any]] = []
    for index, raw_sample in enumerate(dataset_rows, 1):
        sample = normalize_gold_sample(raw_sample)
        print(f"[{index}/{len(dataset_rows)}] evaluating {sample['id']} ...", file=sys.stderr)

        if sample["paper_id"] and sample["paper_pdf_path"]:
            paper_db.update_paper_metadata(
                sample["paper_id"],
                pdf_path=sample["paper_pdf_path"],
                pdf_available=True,
                download_status="completed",
            )

        payload = {
            "context": {
                "rewritten_query": sample["query"],
                "key_entities": {
                    "paper_id": sample["paper_id"],
                    "paper_title": sample["paper_title"],
                },
                "recent_dialogue": sample["history"],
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

    paper_db.close()
    return outputs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Paper Assistant 论文摘要评测脚本")
    subparsers = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--dataset", required=True, help="Gold dataset jsonl 路径")
    common.add_argument("--report-out", help="评测报告 JSON 输出路径")

    run_parser = subparsers.add_parser("run", parents=[common], help="直接调用当前 paper_summary Agent 评测")
    run_parser.add_argument("--predictions-out", help="预测结果 jsonl 输出路径")
    run_parser.add_argument("--paper-db-path", help="评测时使用的临时 papers.db 路径")

    score_parser = subparsers.add_parser("score", parents=[common], help="对已有预测文件打分")
    score_parser.add_argument("--predictions-in", required=True, help="预测结果 jsonl 路径")

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    dataset_rows = load_jsonl(Path(args.dataset).resolve())

    if args.command == "run":
        paper_db_path = args.paper_db_path
        if not paper_db_path:
            tmp_dir = tempfile.mkdtemp(prefix="paper_summary_eval_")
            paper_db_path = str(Path(tmp_dir) / "papers.db")
        predictions = asyncio.run(run_live_predictions(dataset_rows, paper_db_path=paper_db_path))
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
