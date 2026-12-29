#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Merge manually reviewed subset rows back into a full review packet.

Typical usage:
  /home/qianxiyu/miniforge3/envs/myenv/bin/python \
    scripts/merge_review_subset_into_packet.py \
    --packet data/eval/paper_intent_eval_dataset.holdout_100_review_packet.jsonl \
    --subset data/eval/manual_review_queue/paper_intent_holdout100_review_high.jsonl \
    --output data/eval/paper_intent_eval_dataset.holdout_100_review_packet.jsonl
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


def merge_rows(packet_rows: List[Dict[str, Any]], subset_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    subset_map = {}
    for row in subset_rows:
        row_id = str(row.get("id", "")).strip()
        if not row_id:
            raise ValueError("subset row 缺少 id")
        subset_map[row_id] = row

    merged: List[Dict[str, Any]] = []
    replaced = 0
    for row in packet_rows:
        row_id = str(row.get("id", "")).strip()
        if row_id in subset_map:
            merged.append(subset_map[row_id])
            replaced += 1
        else:
            merged.append(row)

    missing = [row_id for row_id in subset_map if row_id not in {str(r.get('id', '')).strip() for r in packet_rows}]
    if missing:
        raise ValueError(f"subset 中有样本不在 packet 里: {', '.join(missing[:10])}")

    return merged, replaced


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Merge reviewed subset back into full review packet")
    parser.add_argument("--packet", required=True, help="Full review packet jsonl path")
    parser.add_argument("--subset", required=True, help="Reviewed subset jsonl path")
    parser.add_argument("--output", required=True, help="Merged output jsonl path")
    parser.add_argument("--backup", action="store_true", help="Write a .bak copy of the original packet")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    packet_path = Path(args.packet).resolve()
    subset_path = Path(args.subset).resolve()
    output_path = Path(args.output).resolve()

    packet_rows = load_jsonl(packet_path)
    subset_rows = load_jsonl(subset_path)

    if args.backup and packet_path.exists():
        backup_path = packet_path.with_suffix(packet_path.suffix + ".bak")
        backup_path.write_text(packet_path.read_text(encoding="utf-8"), encoding="utf-8")
        print(f"Backup written        : {backup_path}")

    merged_rows, replaced = merge_rows(packet_rows, subset_rows)
    write_jsonl(output_path, merged_rows)

    print(f"Packet rows           : {len(packet_rows)}")
    print(f"Subset rows           : {len(subset_rows)}")
    print(f"Rows replaced         : {replaced}")
    print(f"Merged output         : {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
