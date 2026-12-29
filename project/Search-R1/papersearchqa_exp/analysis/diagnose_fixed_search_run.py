#!/usr/bin/env python
"""Match a fixed search run with no-retrieval results and run difficulty diagnosis."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_rows(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnose a fixed search run")
    parser.add_argument("--search_run", type=str, required=True)
    parser.add_argument("--no_retrieval", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--analysis_script", type=str, default="/ssd3/qianxiyu/project/Search-R1/papersearchqa_exp/analysis/analyze_papersearchqa_difficulty.py")
    args = parser.parse_args()

    search_path = Path(args.search_run)
    no_path = Path(args.no_retrieval)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    search_rows = load_rows(search_path)
    q2idx = {row["question"]: row["sample_idx"] for row in search_rows}
    matched = []
    for row in load_rows(no_path):
        if row["question"] in q2idx:
            item = dict(row)
            item["sample_idx"] = q2idx[row["question"]]
            matched.append(item)
    matched.sort(key=lambda x: x["sample_idx"])
    matched_path = output_dir / "no_retrieval_matched_with_idx.jsonl"
    write_rows(matched_path, matched)

    print(
        json.dumps(
            {
                "search_rows": len(search_rows),
                "matched_no_retrieval_rows": len(matched),
                "matched_path": str(matched_path),
                "next_command": (
                    f"python {args.analysis_script} "
                    f"--no_retrieval {matched_path} "
                    f"--search_eval {search_path} "
                    f"--output_dir {output_dir / 'difficulty'}"
                ),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
