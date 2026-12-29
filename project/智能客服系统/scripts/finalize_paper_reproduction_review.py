#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Finalize a reviewed reproduction packet into a gold dataset.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, 1):
            line = raw_line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def normalize_list(values: Any) -> List[str]:
    if not isinstance(values, list):
        return []
    output: List[str] = []
    for item in values:
        text = str(item or "").strip()
        if text and text not in output:
            output.append(text)
    return output


def should_include(status: str, include_pending: bool) -> bool:
    status = str(status or "").strip().lower()
    if include_pending:
        return True
    return status in {"annotated", "reviewed"}


def finalize_row(row: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "id": str(row.get("id", "")).strip(),
        "split": str(row.get("split", "")).strip() or "unknown",
        "difficulty": str(row.get("difficulty", "")).strip() or "unknown",
        "paper_id": str(row.get("paper_id", "")).strip(),
        "paper_title": str(row.get("paper_title", "")).strip(),
        "query": str(row.get("query", "")).strip(),
        "history": row.get("history", []) if isinstance(row.get("history", []), list) else [],
        "gold_expected_status": str(row.get("gold_expected_status", "")).strip(),
        "gold_expected_run_commands": normalize_list(row.get("gold_expected_run_commands", [])),
        "gold_expected_entry_modules": normalize_list(row.get("gold_expected_entry_modules", [])),
        "gold_expected_config_classes": normalize_list(row.get("gold_expected_config_classes", [])),
        "gold_expected_datasets": normalize_list(row.get("gold_expected_datasets", [])),
        "gold_expected_dependencies": normalize_list(row.get("gold_expected_dependencies", [])),
        "gold_require_notebook": bool(row.get("gold_require_notebook", False)),
        "annotation_status": str(row.get("annotation_status", "")).strip(),
        "annotator": str(row.get("annotator", "")).strip(),
        "reviewer": str(row.get("reviewer", "")).strip(),
        "review_comment": str(row.get("review_comment", "")).strip(),
        "notes": str(row.get("notes", "")).strip(),
    }


def validate_row(row: Dict[str, Any]) -> List[str]:
    errors: List[str] = []
    if not row["id"]:
        errors.append("missing id")
    if not row["query"]:
        errors.append("missing query")
    if not row["gold_expected_status"]:
        errors.append("missing gold_expected_status")
    return errors


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Finalize reproduction review packet")
    parser.add_argument("--input", required=True, help="Reviewed packet jsonl path")
    parser.add_argument("--output", required=True, help="Gold dataset output path")
    parser.add_argument("--include-pending", action="store_true", help="Include pending rows too")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    input_rows = load_jsonl(Path(args.input).resolve())
    output_rows: List[Dict[str, Any]] = []
    status_counter = Counter()
    error_rows: List[Dict[str, Any]] = []

    for row in input_rows:
        status = str(row.get("annotation_status", "")).strip()
        status_counter[status or "empty"] += 1
        if not should_include(status, args.include_pending):
            continue
        finalized = finalize_row(row)
        errors = validate_row(finalized)
        if errors:
            error_rows.append({"id": finalized["id"], "errors": errors})
            continue
        output_rows.append(finalized)

    if error_rows:
        preview = ", ".join(f"{item['id']}:{'/'.join(item['errors'])}" for item in error_rows[:5])
        raise ValueError(f"Found {len(error_rows)} invalid rows: {preview}")

    output_rows.sort(key=lambda row: row["id"])
    write_jsonl(Path(args.output).resolve(), output_rows)
    print(f"Input rows           : {len(input_rows)}")
    print(f"Exported rows        : {len(output_rows)}")
    print(f"Annotation statuses  : {dict(status_counter)}")
    print(f"Output dataset       : {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
