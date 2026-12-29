#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Prepare a review packet for the hard-120 paper intent dataset.

It merges:
1. Existing template rows (candidate_* labels)
2. Current model/router predictions
3. Disagreement flags and review priority

Typical usage:
  /home/qianxiyu/miniforge3/envs/myenv/bin/python scripts/prepare_paper_intent_hard_review.py \
    --dataset data/eval/paper_intent_eval_dataset.hard_120_template.jsonl \
    --output data/eval/paper_intent_eval_dataset.hard_120_review_packet.jsonl
"""
from __future__ import annotations

import argparse
import asyncio
import json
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


def clamp_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def safe_role(value: Any) -> str:
    role = str(value or "").strip().lower()
    return role if role in {"system", "user", "assistant"} else "user"


def unique_preserve_order(items: Sequence[str]) -> List[str]:
    seen = set()
    output: List[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            output.append(item)
    return output


def normalize_schedule(schedule: Any) -> Tuple[Tuple[int, str, Tuple[str, ...]], ...]:
    normalized: List[Tuple[int, str, Tuple[str, ...]]] = []
    if not isinstance(schedule, list):
        return tuple()

    for item in schedule:
        if not isinstance(item, dict):
            continue
        agent_name = str(item.get("agent_name", "")).strip()
        if not agent_name:
            continue
        priority = item.get("priority", 1)
        try:
            priority = int(priority)
        except (TypeError, ValueError):
            priority = 1
        depends_on = item.get("depends_on", [])
        if not isinstance(depends_on, list):
            depends_on = []
        dep_tuple = tuple(sorted({str(dep).strip() for dep in depends_on if str(dep).strip()}))
        normalized.append((priority, agent_name, dep_tuple))

    return tuple(sorted(normalized, key=lambda x: (x[0], x[1], x[2])))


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

    candidate_intents = row.get("candidate_intents", [])
    if not isinstance(candidate_intents, list):
        candidate_intents = []

    return {
        "id": sample_id,
        "split": str(row.get("split", "") or "").strip() or "unknown",
        "scenario_group": str(row.get("scenario_group", "") or "").strip() or "unknown",
        "difficulty": str(row.get("difficulty", "") or "").strip() or "unknown",
        "query": query,
        "history": history,
        "system_memory": str(row.get("system_memory", "") or ""),
        "candidate_primary_intent": str(row.get("candidate_primary_intent", "") or "").strip(),
        "candidate_intents": tuple(sorted(unique_preserve_order([str(x).strip() for x in candidate_intents if str(x).strip()]))),
        "candidate_agent_schedule": normalize_schedule(row.get("candidate_agent_schedule", [])),
        "candidate_should_clarify": bool(row.get("candidate_should_clarify", False)),
        "annotation_status": str(row.get("annotation_status", "") or ""),
        "annotator": str(row.get("annotator", "") or ""),
        "reviewer": str(row.get("reviewer", "") or ""),
        "review_comment": str(row.get("review_comment", "") or ""),
        "notes": str(row.get("notes", "") or ""),
        "raw_row": row,
    }


def extract_prediction_view(prediction: Dict[str, Any], intent_threshold: float) -> Dict[str, Any]:
    raw_intents = prediction.get("intents", [])
    if not isinstance(raw_intents, list):
        raw_intents = []

    ranked: List[Tuple[str, float]] = []
    for item in raw_intents:
        if not isinstance(item, dict):
            continue
        label = str(item.get("type", "")).strip()
        if not label:
            continue
        confidence = clamp_float(item.get("confidence"), 0.0)
        ranked.append((label, confidence))

    primary_intent = ""
    primary_confidence = 0.0
    if ranked:
        primary_intent, primary_confidence = max(ranked, key=lambda x: x[1])

    pred_intents = tuple(
        sorted(unique_preserve_order([label for label, confidence in ranked if confidence >= intent_threshold]))
    )
    clarification = prediction.get("clarification", {})

    return {
        "primary_intent": primary_intent,
        "primary_confidence": round(primary_confidence, 4),
        "intents": pred_intents,
        "agent_schedule": normalize_schedule(prediction.get("agent_schedule", [])),
        "clarification_required": bool(isinstance(clarification, dict) and clarification.get("required")),
    }


async def run_live_predictions(dataset_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    from agentscope.message import Msg
    from agents.intention_agent import IntentionAgent

    agent = IntentionAgent(name="PaperIntentReviewAgent", model=None)

    outputs: List[Dict[str, Any]] = []
    for index, raw_row in enumerate(dataset_rows, 1):
        row = normalize_template_row(raw_row)
        print(f"[{index}/{len(dataset_rows)}] review-predict {row['id']} ...", file=sys.stderr)

        messages: List[Msg] = []
        if row["system_memory"]:
            messages.append(Msg(name="system", content=row["system_memory"], role="system"))
        for item in row["history"]:
            if not isinstance(item, dict):
                continue
            content = str(item.get("content", "")).strip()
            if not content:
                continue
            role = safe_role(item.get("role"))
            messages.append(Msg(name=role, content=content, role=role))
        messages.append(Msg(name="user", content=row["query"], role="user"))

        response = await agent.reply(messages)
        raw_prediction = json.loads(response.content) if isinstance(response.content, str) else response.content
        outputs.append({"id": row["id"], "raw_prediction": raw_prediction})
    return outputs


def compute_review_priority(row: Dict[str, Any], review_focus: List[str]) -> str:
    if review_focus:
        if row["difficulty"] == "hard" or row["scenario_group"] in {
            "multi_intent",
            "ambiguous_clarification",
            "adversarial_overlap",
            "noisy_robustness",
            "memory_based",
        }:
            return "high"
        return "medium"

    if row["difficulty"] == "hard":
        return "medium"
    return "low"


def build_review_packet(
    dataset_rows: List[Dict[str, Any]],
    prediction_rows: List[Dict[str, Any]],
    intent_threshold: float,
) -> List[Dict[str, Any]]:
    row_map = {normalize_template_row(row)["id"]: normalize_template_row(row) for row in dataset_rows}
    pred_map = {str(row.get("id", "")).strip(): row for row in prediction_rows if str(row.get("id", "")).strip()}

    missing = [sample_id for sample_id in row_map if sample_id not in pred_map]
    if missing:
        missing_display = ", ".join(missing[:10])
        raise ValueError(f"预测结果缺少样本: {missing_display}")

    output_rows: List[Dict[str, Any]] = []
    for sample_id, row in row_map.items():
        raw_prediction = pred_map[sample_id].get("raw_prediction", {})
        pred = extract_prediction_view(raw_prediction if isinstance(raw_prediction, dict) else {}, intent_threshold)

        review_focus: List[str] = []
        if row["candidate_primary_intent"] != pred["primary_intent"]:
            review_focus.append("primary_intent")
        if row["candidate_intents"] != pred["intents"]:
            review_focus.append("intent_set")
        if row["candidate_agent_schedule"] != pred["agent_schedule"]:
            review_focus.append("agent_schedule")
        if row["candidate_should_clarify"] != pred["clarification_required"]:
            review_focus.append("clarification")

        merged = dict(row["raw_row"])
        merged["model_primary_intent"] = pred["primary_intent"]
        merged["model_primary_confidence"] = pred["primary_confidence"]
        merged["model_intents"] = list(pred["intents"])
        merged["model_agent_schedule"] = [
            {
                "priority": priority,
                "agent_name": agent_name,
                "depends_on": list(depends_on),
            }
            for priority, agent_name, depends_on in pred["agent_schedule"]
        ]
        merged["model_should_clarify"] = pred["clarification_required"]
        merged["review_focus"] = review_focus
        merged["review_priority"] = compute_review_priority(row, review_focus)
        merged["candidate_model_disagreement"] = {
            "primary_intent": row["candidate_primary_intent"] != pred["primary_intent"],
            "intent_set": row["candidate_intents"] != pred["intents"],
            "agent_schedule": row["candidate_agent_schedule"] != pred["agent_schedule"],
            "clarification": row["candidate_should_clarify"] != pred["clarification_required"],
            "count": len(review_focus),
        }
        output_rows.append(merged)

    priority_order = {"high": 0, "medium": 1, "low": 2}
    output_rows.sort(
        key=lambda row: (
            priority_order.get(str(row.get("review_priority", "")), 99),
            str(row.get("difficulty", "")),
            str(row.get("scenario_group", "")),
            str(row.get("id", "")),
        )
    )
    return output_rows


def summarize_review_packet(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    total = len(rows)
    priority_counts: Dict[str, int] = {}
    focus_counts: Dict[str, int] = {}
    disagreement_rows = 0

    for row in rows:
        priority = str(row.get("review_priority", "unknown"))
        priority_counts[priority] = priority_counts.get(priority, 0) + 1

        focus = row.get("review_focus", [])
        if isinstance(focus, list):
            if focus:
                disagreement_rows += 1
            for item in focus:
                focus_counts[item] = focus_counts.get(item, 0) + 1

    return {
        "total_rows": total,
        "rows_with_disagreement": disagreement_rows,
        "priority_counts": priority_counts,
        "focus_counts": focus_counts,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare a review packet for paper intent hard-120")
    parser.add_argument("--dataset", required=True, help="Template dataset jsonl path")
    parser.add_argument("--output", required=True, help="Review packet output jsonl path")
    parser.add_argument("--predictions-in", help="Optional predictions jsonl path")
    parser.add_argument("--intent-threshold", type=float, default=0.5, help="Intent threshold for predicted set")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    dataset_rows = load_jsonl(Path(args.dataset).resolve())
    if args.predictions_in:
        prediction_rows = load_jsonl(Path(args.predictions_in).resolve())
    else:
        prediction_rows = asyncio.run(run_live_predictions(dataset_rows))

    review_packet = build_review_packet(dataset_rows, prediction_rows, intent_threshold=args.intent_threshold)
    write_jsonl(Path(args.output).resolve(), review_packet)

    summary = summarize_review_packet(review_packet)
    print(f"Review packet written : {args.output}")
    print(f"Total rows            : {summary['total_rows']}")
    print(f"Disagreement rows     : {summary['rows_with_disagreement']}")
    print(f"Priority counts       : {summary['priority_counts']}")
    print(f"Focus counts          : {summary['focus_counts']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
