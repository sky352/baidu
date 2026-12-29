#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Finalize a reviewed paper intent packet into a gold dataset.

Expected input:
  data/eval/paper_intent_eval_dataset.*_review_packet.jsonl

Each row should have reviewer-confirmed gold_* fields filled in.
Rows with annotation_status in {"annotated", "reviewed"} are exported by default.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple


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


def normalize_schedule(schedule: Any) -> List[Dict[str, Any]]:
    normalized: List[Dict[str, Any]] = []
    if not isinstance(schedule, list):
        return normalized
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
        normalized.append(
            {
                "agent_name": agent_name,
                "priority": priority,
                "depends_on": [str(dep).strip() for dep in depends_on if str(dep).strip()],
            }
        )
    normalized.sort(key=lambda x: (x["priority"], x["agent_name"], tuple(sorted(x["depends_on"]))))
    return normalized


def should_include(status: str, include_pending: bool) -> bool:
    normalized = str(status or "").strip().lower()
    if include_pending:
        return True
    return normalized in {"annotated", "reviewed"}


def finalize_row(row: Dict[str, Any]) -> Tuple[Dict[str, Any], List[str]]:
    errors: List[str] = []

    sample_id = str(row.get("id", "")).strip()
    query = str(row.get("query", "")).strip()
    if not sample_id:
        errors.append("missing id")
    if not query:
        errors.append("missing query")

    primary = str(row.get("gold_primary_intent", "")).strip()
    if not primary:
        errors.append("missing gold_primary_intent")

    gold_intents = row.get("gold_intents", [])
    if not isinstance(gold_intents, list) or not gold_intents:
        errors.append("missing gold_intents")
        gold_intents = []

    gold_schedule = normalize_schedule(row.get("gold_agent_schedule", []))
    if not gold_schedule:
        errors.append("missing gold_agent_schedule")

    gold_should_clarify = row.get("gold_should_clarify", None)
    if gold_should_clarify is None:
        errors.append("missing gold_should_clarify")

    output_row = {
        "id": sample_id,
        "split": str(row.get("split", "") or "").strip() or "unknown",
        "scenario_group": str(row.get("scenario_group", "") or "").strip() or "unknown",
        "difficulty": str(row.get("difficulty", "") or "").strip() or "unknown",
        "query": query,
        "history": row.get("history", []) if isinstance(row.get("history", []), list) else [],
        "system_memory": str(row.get("system_memory", "") or ""),
        "gold_primary_intent": primary,
        "gold_intents": [str(item).strip() for item in gold_intents if str(item).strip()],
        "gold_agent_schedule": gold_schedule,
        "gold_should_clarify": bool(gold_should_clarify),
        "notes": str(row.get("notes", "") or ""),
        "annotation_status": str(row.get("annotation_status", "") or ""),
        "annotator": str(row.get("annotator", "") or ""),
        "reviewer": str(row.get("reviewer", "") or ""),
        "review_comment": str(row.get("review_comment", "") or ""),
    }
    return output_row, errors


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Finalize reviewed paper intent packet into gold dataset")
    parser.add_argument("--input", required=True, help="Reviewed packet jsonl path")
    parser.add_argument("--output", required=True, help="Final gold dataset jsonl path")
    parser.add_argument(
        "--include-pending",
        action="store_true",
        help="Include rows whose annotation_status is still pending",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    input_rows = load_jsonl(Path(args.input).resolve())
    output_rows: List[Dict[str, Any]] = []
    status_counter: Counter[str] = Counter()
    error_rows: List[Dict[str, Any]] = []

    for row in input_rows:
        status = str(row.get("annotation_status", "") or "").strip()
        status_counter[status or "empty"] += 1
        if not should_include(status, include_pending=args.include_pending):
            continue

        finalized, errors = finalize_row(row)
        if errors:
            error_rows.append({"id": finalized.get("id", ""), "errors": errors})
            continue
        output_rows.append(finalized)

    if error_rows:
        preview = ", ".join(f"{item['id']}:{'/'.join(item['errors'])}" for item in error_rows[:5])
        raise ValueError(f"Found {len(error_rows)} invalid reviewed rows: {preview}")

    output_rows.sort(key=lambda row: str(row.get("id", "")))
    write_jsonl(Path(args.output).resolve(), output_rows)

    print(f"Input rows           : {len(input_rows)}")
    print(f"Exported rows        : {len(output_rows)}")
    print(f"Annotation statuses  : {dict(status_counter)}")
    print(f"Output dataset       : {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
