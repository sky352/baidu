#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Export a filtered subset from a paper intent review packet.

Example:
  /home/qianxiyu/miniforge3/envs/myenv/bin/python \
    scripts/export_paper_intent_review_subset.py \
    --input data/eval/paper_intent_eval_dataset.holdout_100_review_packet.jsonl \
    --output data/eval/paper_intent_eval_dataset.holdout_100_review_high.jsonl \
    --priority high
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List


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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Export a filtered subset from paper intent review packet")
    parser.add_argument("--input", required=True, help="Review packet input jsonl")
    parser.add_argument("--output", required=True, help="Filtered subset output jsonl")
    parser.add_argument("--priority", choices=["high", "medium", "low"], help="Filter by review_priority")
    parser.add_argument("--focus", choices=["primary_intent", "intent_set", "agent_schedule", "clarification"], help="Filter by review_focus item")
    parser.add_argument("--scenario-group", help="Filter by scenario_group")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    rows = load_jsonl(Path(args.input).resolve())
    output_rows: List[Dict[str, Any]] = []

    for row in rows:
        if args.priority and str(row.get("review_priority", "")) != args.priority:
            continue
        if args.scenario_group and str(row.get("scenario_group", "")) != args.scenario_group:
            continue
        if args.focus:
            review_focus = row.get("review_focus", [])
            if not isinstance(review_focus, list) or args.focus not in review_focus:
                continue
        output_rows.append(row)

    write_jsonl(Path(args.output).resolve(), output_rows)
    print(f"Input rows  : {len(rows)}")
    print(f"Output rows : {len(output_rows)}")
    print(f"Output file : {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
