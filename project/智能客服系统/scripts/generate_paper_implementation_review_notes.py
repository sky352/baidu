#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Generate human review notes for implementation high-priority review rows.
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


def fmt_path_list(values: Iterable[str], limit: int = 2) -> str:
    items = [str(v).strip() for v in values if str(v).strip()]
    if not items:
        return "-"
    preview = items[:limit]
    if len(preview) == 1:
        return preview[0]
    return preview[0] + " | " + preview[1]


def decide_review_action(row: Dict[str, Any]) -> str:
    focus = set(row.get("review_focus", []))
    if "status" in focus:
        return "lean_candidate"
    if focus == {"snippet_presence"}:
        return "manual_judgment"
    if not focus:
        return "lean_candidate"
    return "manual_judgment"


def review_hint(row: Dict[str, Any]) -> str:
    focus = set(row.get("review_focus", []))
    if "status" in focus:
        return "重点确认这类无目标请求应标 no_paper 还是 no_implementation。"
    if focus == {"snippet_presence"}:
        return "重点判断实现导航是否必须强制给 snippet，还是只给路径也算通过。"
    return "重点核对路径、中文讲解和 snippet 要求。"


def build_text(rows: List[Dict[str, Any]], source_path: str) -> str:
    lines: List[str] = []
    lines.append("IMPLEMENTATION HOLDOUT HIGH-PRIORITY REVIEW NOTES")
    lines.append("================================================")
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
    lines.append("  - 如果只是 hard/noisy 样本但 candidate 和 model 一致，通常优先接受 candidate。")
    lines.append("  - 如果只在 snippet_presence 上分歧，重点判断“是否必须把片段当作 gold 要求”。")
    lines.append("  - 如果 status 分歧且目标缺失，通常优先人工确认 no_paper vs no_implementation 的口径。")
    lines.append("")

    for idx, row in enumerate(rows, 1):
        action = decide_review_action(row)
        focus = row.get("review_focus", [])
        candidate_status = row.get("candidate_expected_status", "")
        model_status = row.get("model_status", "")
        candidate_doc = fmt_path_list(row.get("candidate_expected_doc_path_keywords", []))
        candidate_code = fmt_path_list(row.get("candidate_expected_code_path_keywords", []))
        candidate_zh = fmt_path_list(row.get("candidate_expected_zh_doc_path_keywords", []))
        candidate_pdf = fmt_path_list(row.get("candidate_expected_pdf_path_keywords", []))

        lines.append(f"[{idx:02d}] {row.get('id', '')}")
        lines.append("+----------------------+--------------------------------------------------------------+")
        lines.append(f"| Query                | {str(row.get('query', ''))[:60]:<60} |")
        lines.append(f"| Focus                | {str(focus):<60} |")
        lines.append(f"| Candidate Status     | {candidate_status:<60} |")
        lines.append(f"| Model Status         | {model_status:<60} |")
        lines.append(f"| Candidate Doc        | {candidate_doc[:60]:<60} |")
        lines.append(f"| Candidate Code       | {candidate_code[:60]:<60} |")
        lines.append(f"| Candidate ZH Doc     | {candidate_zh[:60]:<60} |")
        lines.append(f"| Candidate PDF        | {candidate_pdf[:60]:<60} |")
        lines.append(f"| Candidate Snippets   | {str(row.get('candidate_require_snippets', False)):<60} |")
        lines.append(f"| Model Snippet Count  | {str(row.get('model_snippet_count', 0)):<60} |")
        lines.append(f"| Suggested decision   | {action:<60} |")
        lines.append(f"| Notes                | {str(row.get('notes', ''))[:60]:<60} |")
        lines.append("+----------------------+--------------------------------------------------------------+")
        lines.append(f"Review hint: {review_hint(row)}")
        lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate implementation review notes")
    parser.add_argument("--input", required=True, help="High-priority review jsonl")
    parser.add_argument("--output", required=True, help="Output notes txt")
    args = parser.parse_args()

    rows = load_jsonl(Path(args.input).resolve())
    text = build_text(rows, args.input)
    write_text(Path(args.output).resolve(), text)
    print(f"Wrote implementation review notes: {args.output}")
    print(f"Rows covered: {len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
