#!/usr/bin/env python3
"""Restore the exact historical P2 input from saved query/gold predictions."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

Record = Dict[str, Any]
LEGACY_PROMPT_PREFIX = (
    "根据用户搜索行为判断该用户是否为股票投顾和投教场景的目标客户，只输出0或1。"
    "以下是历史P2输入，仅保留天级相对时间并按从近到远排序，不包含精确事件间隔。\n"
    "搜索行为：\n"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--predictions",
        default="/ssd3/qianxiyu/task/prompt_opt/finance_ace_experiment_out/holdout_predictions.json",
    )
    parser.add_argument(
        "--output",
        default=(
            "/ssd3/qianxiyu/task/prompt_opt/data_selection_out/finance_p2_v2_holdout/"
            "label_map_v2_security_top15_day7.jsonl"
        ),
    )
    parser.add_argument("--expected-total", type=int, default=6124)
    parser.add_argument("--expected-positive", type=int, default=654)
    return parser.parse_args()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    args = parse_args()
    source = Path(args.predictions)
    output = Path(args.output)
    with source.open("r", encoding="utf-8") as handle:
        predictions = json.load(handle)
    if not isinstance(predictions, list):
        raise ValueError("historical holdout predictions must be a JSON list")

    rows: List[Record] = []
    labels: Counter[int] = Counter()
    for index, prediction in enumerate(predictions):
        query = str(prediction.get("query") or "").strip()
        label = int(str(prediction.get("gold_l1") or "").strip())
        if not query or label not in (0, 1):
            raise ValueError(f"invalid query/gold at historical row {index}")
        labels[label] += 1
        rows.append(
            {
                "messages": [
                    {"role": "user", "content": LEGACY_PROMPT_PREFIX + query},
                    {"role": "assistant", "content": str(label)},
                ],
                "meta": {
                    "data_source": "restored_exact_historical_p2_query_gold",
                    "historical_row_index": index,
                    "top_days": 7,
                    "top_n": 15,
                },
            }
        )

    if len(rows) != args.expected_total:
        raise ValueError(f"expected {args.expected_total} rows, found {len(rows)}")
    if labels[1] != args.expected_positive:
        raise ValueError(f"expected {args.expected_positive} positives, found {labels[1]}")

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    report = {
        "output": str(output),
        "source_predictions": str(source),
        "source_sha256": file_sha256(source),
        "fields_restored": ["query", "gold_l1"],
        "discarded_fields": ["gold_l2", "prediction_l1", "prediction_l2", "raw_output"],
        "temporal_schema": "legacy_day_bucket_newest_to_oldest",
        "total": len(rows),
        "positive": labels[1],
        "negative": labels[0],
        "positive_rate": round(labels[1] / len(rows), 6),
    }
    with output.with_name("p2_restoration_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
