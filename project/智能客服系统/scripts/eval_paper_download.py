#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Paper Assistant 论文下载评测脚本

支持两种模式：
1. run   : 调用当前项目的 paper_download Agent 生成预测并计算下载指标
2. score : 对已有预测文件打分
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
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


def normalize_gold_sample(sample: Dict[str, Any]) -> Dict[str, Any]:
    sample_id = str(sample.get("id", "")).strip()
    query = str(sample.get("query", "")).strip()
    if not sample_id:
        raise ValueError("论文下载评测样本缺少 id")
    if not query:
        raise ValueError(f"论文下载评测样本 {sample_id} 缺少 query")

    source_names = sample.get("gold_expected_source_names", [])
    if not isinstance(source_names, list):
        raise ValueError(f"论文下载评测样本 {sample_id} 的 gold_expected_source_names 必须是数组")

    seed_paper = sample.get("seed_paper", {})
    if seed_paper and not isinstance(seed_paper, dict):
        raise ValueError(f"论文下载评测样本 {sample_id} 的 seed_paper 必须是对象")

    return {
        "id": sample_id,
        "paper_id": str(sample.get("paper_id", "")).strip(),
        "paper_title": str(sample.get("paper_title", "")).strip(),
        "query": query,
        "history": sample.get("history", []) if isinstance(sample.get("history", []), list) else [],
        "seed_paper": seed_paper,
        "gold_expected_final_status": str(sample.get("gold_expected_final_status", "")).strip(),
        "gold_expected_source_names": [str(item).strip() for item in source_names if str(item).strip()],
        "gold_should_have_candidates": bool(sample.get("gold_should_have_candidates", False)),
        "gold_require_pdf_exists": bool(sample.get("gold_require_pdf_exists", False)),
        "gold_require_db_pdf_available": bool(sample.get("gold_require_db_pdf_available", False)),
        "notes": str(sample.get("notes", "")),
    }


def extract_prediction_payload(row: Dict[str, Any]) -> Dict[str, Any]:
    if isinstance(row.get("raw_prediction"), dict):
        return row["raw_prediction"]
    if isinstance(row.get("prediction"), dict):
        return row["prediction"]
    return row


def extract_prediction_view(prediction: Dict[str, Any]) -> Dict[str, Any]:
    candidates = prediction.get("candidates", [])
    if not isinstance(candidates, list):
        candidates = []

    download_task = prediction.get("download_task", {})
    if not isinstance(download_task, dict):
        download_task = {}

    return {
        "status": str(prediction.get("status", "")).strip(),
        "paper_id": str(prediction.get("paper_id", "")).strip(),
        "title": str(prediction.get("title", "")).strip(),
        "task_id": str(prediction.get("task_id", "")).strip(),
        "candidate_source_names": [str(item.get("source_name", "")).strip() for item in candidates if isinstance(item, dict)],
        "candidate_count": len(candidates),
        "task_status": str(download_task.get("status", "")).strip(),
        "task_target_path": str(download_task.get("target_path", "")).strip(),
        "task_source_name": str(download_task.get("source_name", "")).strip(),
    }


def build_metrics(gold_rows: List[Dict[str, Any]], prediction_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    gold_map = {normalize_gold_sample(row)["id"]: normalize_gold_sample(row) for row in gold_rows}
    prediction_map = {str(row.get("id", "")).strip(): row for row in prediction_rows if str(row.get("id", "")).strip()}

    missing = [sample_id for sample_id in gold_map if sample_id not in prediction_map]
    if missing:
        missing_display = ", ".join(missing[:10])
        raise ValueError(f"预测文件缺少样本: {missing_display}")

    total = len(gold_map)
    final_status_correct = 0
    candidate_resolution_correct = 0
    pdf_exists_correct = 0
    db_pdf_flag_correct = 0
    completion_count = 0
    source_eval_count = 0
    source_correct = 0
    avg_candidate_count = 0.0
    failures: List[Dict[str, Any]] = []

    for sample_id, gold in gold_map.items():
        payload = extract_prediction_payload(prediction_map[sample_id])
        pred = extract_prediction_view(payload)

        avg_candidate_count += pred["candidate_count"]
        if pred["task_status"] == "completed":
            completion_count += 1

        if pred["task_status"] == gold["gold_expected_final_status"]:
            final_status_correct += 1

        has_candidates = pred["candidate_count"] > 0
        if has_candidates == gold["gold_should_have_candidates"]:
            candidate_resolution_correct += 1

        if gold["gold_expected_source_names"]:
            source_eval_count += 1
            if pred["task_source_name"] in gold["gold_expected_source_names"]:
                source_correct += 1

        target_exists = bool(pred["task_target_path"]) and os.path.exists(pred["task_target_path"])
        if target_exists == gold["gold_require_pdf_exists"]:
            pdf_exists_correct += 1

        db_pdf_available = bool(payload.get("_db_pdf_available"))
        if db_pdf_available == gold["gold_require_db_pdf_available"]:
            db_pdf_flag_correct += 1

        if (
            pred["task_status"] != gold["gold_expected_final_status"]
            or has_candidates != gold["gold_should_have_candidates"]
            or target_exists != gold["gold_require_pdf_exists"]
            or db_pdf_available != gold["gold_require_db_pdf_available"]
        ):
            failures.append(
                {
                    "id": sample_id,
                    "query": gold["query"],
                    "expected_status": gold["gold_expected_final_status"],
                    "pred_status": pred["task_status"],
                    "candidate_count": pred["candidate_count"],
                    "task_source_name": pred["task_source_name"],
                    "pdf_exists": target_exists,
                    "db_pdf_available": db_pdf_available,
                    "notes": gold["notes"],
                }
            )

    return {
        "total_samples": total,
        "final_status_accuracy": round(final_status_correct / total, 4) if total else 0.0,
        "candidate_resolution_accuracy": round(candidate_resolution_correct / total, 4) if total else 0.0,
        "pdf_exists_accuracy": round(pdf_exists_correct / total, 4) if total else 0.0,
        "db_pdf_flag_accuracy": round(db_pdf_flag_correct / total, 4) if total else 0.0,
        "completion_rate": round(completion_count / total, 4) if total else 0.0,
        "source_match_accuracy": round(source_correct / source_eval_count, 4) if source_eval_count else None,
        "avg_candidate_count": round(avg_candidate_count / total, 4) if total else 0.0,
        "failure_count": len(failures),
        "failures": failures,
    }


def print_report(report: Dict[str, Any]) -> None:
    print("=== Paper Assistant Download Evaluation ===")
    print(f"样本数: {report['total_samples']}")
    print(f"Final Status Accuracy    : {report['final_status_accuracy']:.4f}")
    print(f"Candidate Resolution Acc.: {report['candidate_resolution_accuracy']:.4f}")
    print(f"PDF Exists Accuracy      : {report['pdf_exists_accuracy']:.4f}")
    print(f"DB PDF Flag Accuracy     : {report['db_pdf_flag_accuracy']:.4f}")
    print(f"Completion Rate          : {report['completion_rate']:.4f}")
    if report["source_match_accuracy"] is not None:
        print(f"Source Match Accuracy    : {report['source_match_accuracy']:.4f}")
    print(f"平均候选数                  : {report['avg_candidate_count']:.2f}")
    print(f"失败样本数                  : {report['failure_count']}")


def save_report(path: Optional[Path], report: Dict[str, Any]) -> None:
    if not path:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)


async def run_live_predictions(
    dataset_rows: List[Dict[str, Any]],
    paper_db_path: str,
    task_db_path: str,
    download_dir: str,
) -> List[Dict[str, Any]]:
    os.environ["PAPER_DB_PATH"] = paper_db_path
    os.environ["DOWNLOAD_TASK_DB_PATH"] = task_db_path
    os.environ["PAPER_DOWNLOAD_DIR"] = download_dir

    from agentscope.message import Msg
    from agents.lazy_agent_registry import LazyAgentRegistry
    from models.paper_db import PaperDB

    paper_db = PaperDB(paper_db_path)
    paper_db.seed_demo_data()
    registry = LazyAgentRegistry(model=None, cache={}, memory_manager=None)
    agent = registry["paper_download"]

    outputs: List[Dict[str, Any]] = []
    for index, raw_sample in enumerate(dataset_rows, 1):
        sample = normalize_gold_sample(raw_sample)
        print(f"[{index}/{len(dataset_rows)}] evaluating {sample['id']} ...", file=sys.stderr)

        if sample["seed_paper"]:
            paper_db.upsert_paper(sample["seed_paper"])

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

        paper_id = str(raw_prediction.get("paper_id", "")).strip() or sample["paper_id"]
        db_paper = paper_db.get_paper(paper_id) if paper_id else None
        raw_prediction["_db_pdf_available"] = bool((db_paper or {}).get("pdf_available", False))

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
    parser = argparse.ArgumentParser(description="Paper Assistant 论文下载评测脚本")
    subparsers = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--dataset", required=True, help="Gold dataset jsonl 路径")
    common.add_argument("--report-out", help="评测报告 JSON 输出路径")

    run_parser = subparsers.add_parser("run", parents=[common], help="直接调用当前 paper_download Agent 评测")
    run_parser.add_argument("--predictions-out", help="预测结果 jsonl 输出路径")
    run_parser.add_argument("--paper-db-path", help="评测时使用的临时 papers.db 路径")
    run_parser.add_argument("--task-db-path", help="评测时使用的临时 download_tasks.db 路径")
    run_parser.add_argument("--download-dir", help="评测时使用的下载目录")

    score_parser = subparsers.add_parser("score", parents=[common], help="对已有预测文件打分")
    score_parser.add_argument("--predictions-in", required=True, help="预测结果 jsonl 路径")

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    dataset_rows = load_jsonl(Path(args.dataset).resolve())

    if args.command == "run":
        tmp_dir = Path(tempfile.mkdtemp(prefix="paper_download_eval_"))
        paper_db_path = args.paper_db_path or str(tmp_dir / "papers.db")
        task_db_path = args.task_db_path or str(tmp_dir / "download_tasks.db")
        download_dir = args.download_dir or str(tmp_dir / "downloads")
        predictions = asyncio.run(
            run_live_predictions(
                dataset_rows,
                paper_db_path=paper_db_path,
                task_db_path=task_db_path,
                download_dir=download_dir,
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
