#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Prepare a review packet for paper reproduction evaluation.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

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
    return " ".join(str(value or "").strip().lower().split())


def normalize_list(values: Any) -> List[str]:
    if not isinstance(values, list):
        return []
    output: List[str] = []
    for item in values:
        text = normalize_text(item)
        if text and text not in output:
            output.append(text)
    return output


def normalize_template_row(row: Dict[str, Any]) -> Dict[str, Any]:
    sample_id = str(row.get("id", "")).strip()
    query = str(row.get("query", "")).strip()
    if not sample_id:
        raise ValueError("模板样本缺少 id")
    if not query:
        raise ValueError(f"模板样本 {sample_id} 缺少 query")
    history = row.get("history", [])
    if not isinstance(history, list):
        history = []
    return {
        "id": sample_id,
        "split": str(row.get("split", "") or "").strip() or "unknown",
        "scenario_group": str(row.get("scenario_group", "") or "").strip() or "unknown",
        "difficulty": str(row.get("difficulty", "") or "").strip() or "unknown",
        "paper_id": str(row.get("paper_id", "") or "").strip(),
        "paper_title": str(row.get("paper_title", "") or "").strip(),
        "query": query,
        "history": history,
        "candidate_expected_status": str(row.get("candidate_expected_status", "") or "").strip(),
        "candidate_expected_run_commands": normalize_list(row.get("candidate_expected_run_commands", [])),
        "candidate_expected_entry_modules": normalize_list(row.get("candidate_expected_entry_modules", [])),
        "candidate_expected_config_classes": normalize_list(row.get("candidate_expected_config_classes", [])),
        "candidate_expected_datasets": normalize_list(row.get("candidate_expected_datasets", [])),
        "candidate_expected_dependencies": normalize_list(row.get("candidate_expected_dependencies", [])),
        "candidate_require_notebook": bool(row.get("candidate_require_notebook", False)),
        "raw_row": row,
    }


def extract_prediction_view(prediction: Dict[str, Any]) -> Dict[str, Any]:
    hints = prediction.get("reproduction_hints", {})
    if not isinstance(hints, dict):
        hints = {}
    return {
        "status": str(prediction.get("status", "")).strip(),
        "paper_id": str(prediction.get("paper_id", "")).strip(),
        "run_commands": normalize_list(hints.get("run_commands", [])),
        "entry_modules": normalize_list(hints.get("entry_modules", [])),
        "config_classes": normalize_list(hints.get("config_classes", [])),
        "datasets": normalize_list(hints.get("dataset_hints", [])),
        "dependencies": normalize_list(hints.get("external_dependencies", [])),
        "notebooks": [str(item).strip() for item in hints.get("notebooks", []) if str(item).strip()],
    }


async def run_live_predictions(dataset_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    from agents.lazy_agent_registry import LazyAgentRegistry
    from agentscope.message import Msg

    registry = LazyAgentRegistry(model=None, cache={}, memory_manager=None)
    agent = registry["paper_reproduction"]

    outputs: List[Dict[str, Any]] = []
    for index, raw_row in enumerate(dataset_rows, 1):
        row = normalize_template_row(raw_row)
        print(f"[{index}/{len(dataset_rows)}] review-predict {row['id']} ...", file=sys.stderr)
        payload = {
            "context": {
                "rewritten_query": row["query"],
                "key_entities": {
                    "paper_id": row["paper_id"],
                    "paper_title": row["paper_title"],
                },
                "recent_dialogue": row["history"],
            }
        }
        response = await agent.reply(Msg(name="user", content=json.dumps(payload, ensure_ascii=False), role="user"))
        raw_prediction = json.loads(response.content) if isinstance(response.content, str) else response.content
        outputs.append({"id": row["id"], "raw_prediction": raw_prediction})
    return outputs


def list_match(predicted: Sequence[str], expected: Sequence[str]) -> bool:
    return normalize_list(list(predicted)) == normalize_list(list(expected))


def compute_priority(disagreement_count: int, difficulty: str) -> str:
    if disagreement_count >= 3 or difficulty == "hard":
        return "high"
    if disagreement_count >= 1:
        return "medium"
    return "low"


def build_review_packet(template_rows: List[Dict[str, Any]], prediction_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    row_map = {normalize_template_row(row)["id"]: normalize_template_row(row) for row in template_rows}
    pred_map = {str(row.get("id", "")).strip(): row for row in prediction_rows if str(row.get("id", "")).strip()}

    missing = [sample_id for sample_id in row_map if sample_id not in pred_map]
    if missing:
        raise ValueError(f"预测结果缺少样本: {', '.join(missing[:10])}")

    outputs: List[Dict[str, Any]] = []
    for sample_id, row in row_map.items():
        raw_prediction = pred_map[sample_id].get("raw_prediction", {})
        pred = extract_prediction_view(raw_prediction if isinstance(raw_prediction, dict) else {})

        review_focus: List[str] = []
        if row["candidate_expected_status"] != pred["status"]:
            review_focus.append("status")
        if not list_match(pred["run_commands"], row["candidate_expected_run_commands"]):
            review_focus.append("run_commands")
        if not list_match(pred["entry_modules"], row["candidate_expected_entry_modules"]):
            review_focus.append("entry_modules")
        if not list_match(pred["config_classes"], row["candidate_expected_config_classes"]):
            review_focus.append("config_classes")
        if not list_match(pred["datasets"], row["candidate_expected_datasets"]):
            review_focus.append("datasets")
        if not list_match(pred["dependencies"], row["candidate_expected_dependencies"]):
            review_focus.append("dependencies")
        if bool(pred["notebooks"]) != row["candidate_require_notebook"]:
            review_focus.append("notebook")

        merged = dict(row["raw_row"])
        merged["model_status"] = pred["status"]
        merged["model_run_commands"] = pred["run_commands"]
        merged["model_entry_modules"] = pred["entry_modules"]
        merged["model_config_classes"] = pred["config_classes"]
        merged["model_datasets"] = pred["datasets"]
        merged["model_dependencies"] = pred["dependencies"]
        merged["model_notebooks"] = pred["notebooks"]
        merged["review_focus"] = review_focus
        merged["review_priority"] = compute_priority(len(review_focus), row["difficulty"])
        outputs.append(merged)

    priority_order = {"high": 0, "medium": 1, "low": 2}
    outputs.sort(key=lambda row: (priority_order.get(str(row.get("review_priority", "")), 9), str(row.get("id", ""))))
    return outputs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare reproduction review packet")
    parser.add_argument("--dataset", required=True, help="Template dataset jsonl path")
    parser.add_argument("--output", required=True, help="Review packet output jsonl path")
    parser.add_argument("--predictions-in", help="Optional predictions jsonl path")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    dataset_rows = load_jsonl(Path(args.dataset).resolve())
    if args.predictions_in:
        prediction_rows = load_jsonl(Path(args.predictions_in).resolve())
    else:
        prediction_rows = asyncio.run(run_live_predictions(dataset_rows))

    outputs = build_review_packet(dataset_rows, prediction_rows)
    write_jsonl(Path(args.output).resolve(), outputs)

    disagreement_rows = sum(1 for row in outputs if row.get("review_focus"))
    high_rows = sum(1 for row in outputs if row.get("review_priority") == "high")
    print(f"Review packet written : {args.output}")
    print(f"Total rows            : {len(outputs)}")
    print(f"Disagreement rows     : {disagreement_rows}")
    print(f"High priority rows    : {high_rows}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
