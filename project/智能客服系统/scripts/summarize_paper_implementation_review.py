#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Summarize implementation review packet progress.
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
            rows.append(json.loads(line))
    return rows


def fmt_counter(counter: Counter[str]) -> str:
    return ", ".join(f"{key}:{counter[key]}" for key in sorted(counter))


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize implementation review progress")
    parser.add_argument("--input", required=True, help="Review packet jsonl path")
    args = parser.parse_args()

    rows = load_jsonl(Path(args.input).resolve())
    status_counter = Counter()
    priority_counter = Counter()
    scenario_counter = Counter()
    focus_counter = Counter()

    disagreement_rows = 0
    for row in rows:
        status_counter[str(row.get("annotation_status", "") or "empty")] += 1
        priority_counter[str(row.get("review_priority", "") or "unknown")] += 1
        scenario_counter[str(row.get("scenario_group", "") or "unknown")] += 1
        review_focus = row.get("review_focus", [])
        if isinstance(review_focus, list):
            if review_focus:
                disagreement_rows += 1
            for item in review_focus:
                focus_counter[str(item)] += 1

    print("=== Implementation Review Progress ===")
    print(f"Total rows             : {len(rows)}")
    print(f"Annotation status      : {fmt_counter(status_counter)}")
    print(f"Review priority        : {fmt_counter(priority_counter)}")
    print(f"Scenario group         : {fmt_counter(scenario_counter)}")
    print(f"Rows with disagreement : {disagreement_rows}")
    print(f"Disagreement focus     : {fmt_counter(focus_counter)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
