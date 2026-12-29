#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Paper Assistant 论文复现指导评测脚本

支持两种模式：
1. run   : 调用当前项目的 paper_reproduction Agent 生成预测并计算指标
2. score : 对已有预测文件打分
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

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


def normalize_text_list(values: Any) -> List[str]:
    if not isinstance(values, list):
        return []
    output: List[str] = []
    for item in values:
        text = normalize_text(item)
        if text and text not in output:
            output.append(text)
    return output


def normalize_gold_sample(sample: Dict[str, Any]) -> Dict[str, Any]:
    sample_id = str(sample.get("id", "")).strip()
    query = str(sample.get("query", "")).strip()
    if not sample_id:
        raise ValueError("论文复现评测样本缺少 id")
    if not query:
        raise ValueError(f"论文复现评测样本 {sample_id} 缺少 query")

    return {
        "id": sample_id,
        "paper_id": str(sample.get("paper_id", "")).strip(),
        "paper_title": str(sample.get("paper_title", "")).strip(),
        "query": query,
        "history": sample.get("history", []) if isinstance(sample.get("history", []), list) else [],
        "gold_expected_status": str(sample.get("gold_expected_status", "")).strip(),
        "gold_expected_run_commands": normalize_text_list(sample.get("gold_expected_run_commands", [])),
        "gold_expected_entry_modules": normalize_text_list(sample.get("gold_expected_entry_modules", [])),
        "gold_expected_config_classes": normalize_text_list(sample.get("gold_expected_config_classes", [])),
        "gold_expected_datasets": normalize_text_list(sample.get("gold_expected_datasets", [])),
        "gold_expected_dependencies": normalize_text_list(sample.get("gold_expected_dependencies", [])),
        "gold_require_notebook": bool(sample.get("gold_require_notebook", False)),
        "notes": str(sample.get("notes", "")),
    }


def extract_prediction_payload(row: Dict[str, Any]) -> Dict[str, Any]:
    if isinstance(row.get("raw_prediction"), dict):
        return row["raw_prediction"]
    if isinstance(row.get("prediction"), dict):
        return row["prediction"]
    return row


def extract_prediction_view(prediction: Dict[str, Any]) -> Dict[str, Any]:
    hints = prediction.get("reproduction_hints", {})
    if not isinstance(hints, dict):
        hints = {}
    return {
        "status": str(prediction.get("status", "")).strip(),
        "paper_id": str(prediction.get("paper_id", "")).strip(),
        "title": str(prediction.get("title", "")).strip(),
        "answer": str(prediction.get("answer", "")).strip(),
        "run_commands": normalize_text_list(hints.get("run_commands", [])),
        "entry_modules": normalize_text_list(hints.get("entry_modules", [])),
        "config_classes": normalize_text_list(hints.get("config_classes", [])),
        "datasets": normalize_text_list(hints.get("dataset_hints", [])),
        "dependencies": normalize_text_list(hints.get("external_dependencies", [])),
        "notebooks": [str(item).strip() for item in hints.get("notebooks", []) if str(item).strip()],
    }


def list_hit_rate(predicted: Sequence[str], gold: Sequence[str]) -> float:
    if not gold:
        return 1.0
    pred_set = set(predicted)
    hits = sum(1 for item in gold if item in pred_set)
    return hits / len(gold)


def build_metrics(gold_rows: List[Dict[str, Any]], prediction_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    gold_map = {normalize_gold_sample(row)["id"]: normalize_gold_sample(row) for row in gold_rows}
    prediction_map = {str(row.get("id", "")).strip(): row for row in prediction_rows if str(row.get("id", "")).strip()}

    missing = [sample_id for sample_id in gold_map if sample_id not in prediction_map]
    if missing:
        missing_display = ", ".join(missing[:10])
        raise ValueError(f"预测文件缺少样本: {missing_display}")

    total = len(gold_map)
    status_correct = 0
    paper_match_count = 0
    notebook_correct = 0
    run_command_recall_sum = 0.0
    entry_module_recall_sum = 0.0
    config_class_recall_sum = 0.0
    dataset_recall_sum = 0.0
    dependency_recall_sum = 0.0
    failures: List[Dict[str, Any]] = []

    for sample_id, gold in gold_map.items():
        payload = extract_prediction_payload(prediction_map[sample_id])
        pred = extract_prediction_view(payload)

        if pred["paper_id"] == gold["paper_id"]:
            paper_match_count += 1
        if pred["status"] == gold["gold_expected_status"]:
            status_correct += 1

        run_command_recall = list_hit_rate(pred["run_commands"], gold["gold_expected_run_commands"])
        entry_module_recall = list_hit_rate(pred["entry_modules"], gold["gold_expected_entry_modules"])
        config_class_recall = list_hit_rate(pred["config_classes"], gold["gold_expected_config_classes"])
        dataset_recall = list_hit_rate(pred["datasets"], gold["gold_expected_datasets"])
        dependency_recall = list_hit_rate(pred["dependencies"], gold["gold_expected_dependencies"])

        run_command_recall_sum += run_command_recall
        entry_module_recall_sum += entry_module_recall
        config_class_recall_sum += config_class_recall
        dataset_recall_sum += dataset_recall
        dependency_recall_sum += dependency_recall

        has_notebook = bool(pred["notebooks"])
        if has_notebook == gold["gold_require_notebook"]:
            notebook_correct += 1

        if (
            pred["status"] != gold["gold_expected_status"]
            or run_command_recall < 1.0
            or entry_module_recall < 1.0
            or config_class_recall < 1.0
            or dataset_recall < 1.0
            or dependency_recall < 1.0
            or has_notebook != gold["gold_require_notebook"]
        ):
            failures.append(
                {
                    "id": sample_id,
                    "query": gold["query"],
                    "paper_id": gold["paper_id"],
                    "pred_paper_id": pred["paper_id"],
                    "status": pred["status"],
                    "run_command_recall": round(run_command_recall, 4),
                    "entry_module_recall": round(entry_module_recall, 4),
                    "config_class_recall": round(config_class_recall, 4),
                    "dataset_recall": round(dataset_recall, 4),
                    "dependency_recall": round(dependency_recall, 4),
                    "has_notebook": has_notebook,
                    "notes": gold["notes"],
                }
            )

    return {
        "total_samples": total,
        "paper_match_accuracy": round(paper_match_count / total, 4) if total else 0.0,
        "status_accuracy": round(status_correct / total, 4) if total else 0.0,
        "run_command_recall": round(run_command_recall_sum / total, 4) if total else 0.0,
        "entry_module_recall": round(entry_module_recall_sum / total, 4) if total else 0.0,
        "config_class_recall": round(config_class_recall_sum / total, 4) if total else 0.0,
        "dataset_recall": round(dataset_recall_sum / total, 4) if total else 0.0,
        "dependency_recall": round(dependency_recall_sum / total, 4) if total else 0.0,
        "notebook_accuracy": round(notebook_correct / total, 4) if total else 0.0,
        "failure_count": len(failures),
        "failures": failures,
    }


def print_report(report: Dict[str, Any]) -> None:
    print("=== Paper Assistant Reproduction Evaluation ===")
    print(f"样本数: {report['total_samples']}")
    print(f"Paper Match Accuracy : {report['paper_match_accuracy']:.4f}")
    print(f"Status Accuracy      : {report['status_accuracy']:.4f}")
    print(f"Run Command Recall   : {report['run_command_recall']:.4f}")
    print(f"Entry Module Recall  : {report['entry_module_recall']:.4f}")
    print(f"Config Class Recall  : {report['config_class_recall']:.4f}")
    print(f"Dataset Recall       : {report['dataset_recall']:.4f}")
    print(f"Dependency Recall    : {report['dependency_recall']:.4f}")
    print(f"Notebook Accuracy    : {report['notebook_accuracy']:.4f}")
    print(f"失败样本数             : {report['failure_count']}")


def save_report(path: Optional[Path], report: Dict[str, Any]) -> None:
    if not path:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)


async def run_live_predictions(dataset_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    from agentscope.message import Msg
    from agents.lazy_agent_registry import LazyAgentRegistry

    registry = LazyAgentRegistry(model=None, cache={}, memory_manager=None)
    agent = registry["paper_reproduction"]

    outputs: List[Dict[str, Any]] = []
    for index, raw_sample in enumerate(dataset_rows, 1):
        sample = normalize_gold_sample(raw_sample)
        print(f"[{index}/{len(dataset_rows)}] evaluating {sample['id']} ...", file=sys.stderr)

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
    return outputs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Paper Assistant 论文复现指导评测脚本")
    subparsers = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--dataset", required=True, help="Gold dataset jsonl 路径")
    common.add_argument("--report-out", help="评测报告 JSON 输出路径")

    run_parser = subparsers.add_parser("run", parents=[common], help="直接调用当前 paper_reproduction Agent 评测")
    run_parser.add_argument("--predictions-out", help="预测结果 jsonl 输出路径")

    score_parser = subparsers.add_parser("score", parents=[common], help="对已有预测文件打分")
    score_parser.add_argument("--predictions-in", required=True, help="预测结果 jsonl 路径")

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    dataset_rows = load_jsonl(Path(args.dataset).resolve())

    if args.command == "run":
        predictions = asyncio.run(run_live_predictions(dataset_rows))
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
