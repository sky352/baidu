#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Generate human review notes for reproduction high-priority review rows.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def fmt_list(values: Iterable[str], limit: int = 2) -> str:
    items = [str(v).strip() for v in values if str(v).strip()]
    if not items:
        return "-"
    preview = items[:limit]
    if len(preview) == 1:
        return preview[0]
    return preview[0] + " | " + preview[1]


def decide_review_action(row: Dict[str, Any]) -> str:
    focus = row.get("review_focus", [])
    if focus:
        return "manual_judgment"
    return "lean_candidate"


def review_hint(row: Dict[str, Any]) -> str:
    focus = row.get("review_focus", [])
    if focus:
        return "重点确认运行命令、模块入口和配置/依赖口径是否应以 candidate 还是 model 为准。"
    return "重点抽查命令、notebook、配置类、依赖和数据集线索是否都合理。"


def build_text(rows: List[Dict[str, Any]], source_path: str) -> str:
    lines: List[str] = []
    lines.append("REPRODUCTION HOLDOUT HIGH-PRIORITY REVIEW NOTES")
    lines.append("===============================================")
    lines.append("")
    lines.append(f"Scope: {source_path}")
    lines.append("")
    lines.append("+----------------------+--------+")
    lines.append("| Item                 | Count  |")
    lines.append("+----------------------+--------+")
    lines.append(f"| High-priority rows   | {len(rows):<6} |")
    lines.append("+----------------------+--------+")
    lines.append("")
    lines.append("Rule of thumb:")
    lines.append("  - 如果 review_focus 为空，这些 high 样本主要是 hard/noisy/overlap 场景，优先做抽查。")
    lines.append("  - 抽查时优先确认 run command、entry module、config class、dataset 和 notebook。")
    lines.append("  - 如果 review_focus 非空，再重点比较 candidate 和 model 的差异。")
    lines.append("")

    for idx, row in enumerate(rows, 1):
        action = decide_review_action(row)
        focus = row.get("review_focus", [])
        lines.append(f"[{idx:02d}] {row.get('id', '')}")
        lines.append("+----------------------+--------------------------------------------------------------+")
        lines.append(f"| Query                | {str(row.get('query', ''))[:60]:<60} |")
        lines.append(f"| Focus                | {str(focus):<60} |")
        lines.append(f"| Candidate Status     | {str(row.get('candidate_expected_status', '')):<60} |")
        lines.append(f"| Model Status         | {str(row.get('model_status', '')):<60} |")
        lines.append(f"| Candidate Command    | {fmt_list(row.get('candidate_expected_run_commands', []))[:60]:<60} |")
        lines.append(f"| Model Command        | {fmt_list(row.get('model_run_commands', []))[:60]:<60} |")
        lines.append(f"| Candidate Module     | {fmt_list(row.get('candidate_expected_entry_modules', []))[:60]:<60} |")
        lines.append(f"| Candidate Config     | {fmt_list(row.get('candidate_expected_config_classes', []))[:60]:<60} |")
        lines.append(f"| Candidate Dataset    | {fmt_list(row.get('candidate_expected_datasets', []))[:60]:<60} |")
        lines.append(f"| Candidate Deps       | {fmt_list(row.get('candidate_expected_dependencies', []))[:60]:<60} |")
        lines.append(f"| Notebook Required    | {str(row.get('candidate_require_notebook', False)):<60} |")
        lines.append(f"| Suggested decision   | {action:<60} |")
        lines.append(f"| Notes                | {str(row.get('notes', ''))[:60]:<60} |")
        lines.append("+----------------------+--------------------------------------------------------------+")
        lines.append(f"Review hint: {review_hint(row)}")
        lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate reproduction review notes")
    parser.add_argument("--input", required=True, help="High-priority review jsonl")
    parser.add_argument("--output", required=True, help="Output notes txt")
    args = parser.parse_args()

    rows = load_jsonl(Path(args.input).resolve())
    text = build_text(rows, args.input)
    write_text(Path(args.output).resolve(), text)
    print(f"Wrote reproduction review notes: {args.output}")
    print(f"Rows covered: {len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
