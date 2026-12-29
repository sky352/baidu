#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Summarize review progress for a paper intent review packet.

Example:
  /home/qianxiyu/miniforge3/envs/myenv/bin/python scripts/summarize_paper_intent_review.py \
    --input data/eval/paper_intent_eval_dataset.hard_120_review_packet.jsonl
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List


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


def fmt_counter(counter: Counter[str]) -> str:
    parts = [f"{key}:{counter[key]}" for key in sorted(counter)]
    return ", ".join(parts)


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize paper intent review progress")
    parser.add_argument("--input", required=True, help="Review packet jsonl path")
    args = parser.parse_args()

    rows = load_jsonl(Path(args.input).resolve())
    annotation_status = Counter()
    review_priority = Counter()
    scenario_group = Counter()
    difficulty = Counter()
    focus_counter = Counter()

    disagreement_rows = 0
    unresolved_high: List[Dict[str, Any]] = []

    for row in rows:
        annotation_status[str(row.get("annotation_status", "") or "empty")] += 1
        review_priority[str(row.get("review_priority", "") or "unknown")] += 1
        scenario_group[str(row.get("scenario_group", "") or "unknown")] += 1
        difficulty[str(row.get("difficulty", "") or "unknown")] += 1

        review_focus = row.get("review_focus", [])
        if isinstance(review_focus, list):
            if review_focus:
                disagreement_rows += 1
            for item in review_focus:
                focus_counter[str(item)] += 1

        if str(row.get("review_priority", "")) == "high" and str(row.get("annotation_status", "")) == "pending":
            unresolved_high.append(
                {
                    "id": str(row.get("id", "")),
                    "query": str(row.get("query", "")),
                    "review_focus": review_focus,
                    "candidate_primary_intent": row.get("candidate_primary_intent", ""),
                    "model_primary_intent": row.get("model_primary_intent", ""),
                }
            )

    print("=== Review Progress Summary ===")
    print(f"Total rows             : {len(rows)}")
    print(f"Annotation status      : {fmt_counter(annotation_status)}")
    print(f"Review priority        : {fmt_counter(review_priority)}")
    print(f"Scenario group         : {fmt_counter(scenario_group)}")
    print(f"Difficulty             : {fmt_counter(difficulty)}")
    print(f"Rows with disagreement : {disagreement_rows}")
    print(f"Disagreement focus     : {fmt_counter(focus_counter)}")
    print(f"Pending high priority  : {len(unresolved_high)}")

    if unresolved_high:
        print("")
        print("Top pending high-priority rows:")
        for item in unresolved_high[:10]:
            print(
                f"- {item['id']}: {item['query']} | "
                f"focus={item['review_focus']} | "
                f"candidate={item['candidate_primary_intent']} | "
                f"model={item['model_primary_intent']}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
