#!/usr/bin/env python
"""Prepare a deterministic human-label train/dev split for prompt search."""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple


Record = Dict[str, Any]

TASK_PREAMBLE = """根据同一用户最近7天的证券搜索轨迹，判断其是否具有股票咨询、投顾或投教需求，只输出0或1。
正类：序列中出现股票选择或决策咨询（例如买什么、某股票怎么样、龙头股有哪些、能不能买、会涨吗、怎么买），或者明确的投顾/投教需求（例如怎么炒股、老师或直播间评价、荐股、诊股）。
负类：其余情况。仅有行情浏览、公司资料检索、证券概念查询或交易活跃，但没有上述咨询或投顾投教需求时，判为0。
需要联合阅读同一用户的完整Query序列；下面事件按时间从早到晚排列，并保留时间间隔与近7天同词频次。
搜索行为："""


def stable_key(review_id: str, seed: int) -> str:
    return hashlib.sha256(f"{seed}:{review_id}".encode("utf-8")).hexdigest()


def load_csv(path: Path) -> List[Record]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def manual_label(row: Record) -> str:
    final_label = str(row.get("人工最终标签（0/1）", "")).strip()
    first_label = str(row.get("人工标注", "")).strip()
    label = final_label or first_label
    if label not in {"0", "1"}:
        raise ValueError(f"{row.get('样本编号', '<unknown>')} has invalid human label: {label!r}")
    return label


def allocate_dev_counts(strata: Dict[Tuple[str, str], List[Record]], dev_size: int) -> Dict[Tuple[str, str], int]:
    total = sum(len(rows) for rows in strata.values())
    if not 0 < dev_size < total:
        raise ValueError("dev_size must be between zero and the dataset size")
    exact = {key: len(rows) * dev_size / total for key, rows in strata.items()}
    counts = {key: int(value) for key, value in exact.items()}
    remaining = dev_size - sum(counts.values())
    ranked = sorted(
        strata,
        key=lambda key: (exact[key] - counts[key], len(strata[key]), key),
        reverse=True,
    )
    for key in ranked[:remaining]:
        counts[key] += 1
    return counts


def stratified_split(rows: Sequence[Record], dev_size: int, seed: int) -> Tuple[List[Record], List[Record]]:
    strata: Dict[Tuple[str, str], List[Record]] = defaultdict(list)
    for row in rows:
        strata[(str(row["样本类型"]).strip(), manual_label(row))].append(row)
    dev_counts = allocate_dev_counts(strata, dev_size)
    train: List[Record] = []
    dev: List[Record] = []
    for key, group in sorted(strata.items()):
        ordered = sorted(group, key=lambda row: stable_key(str(row["样本编号"]), seed))
        count = dev_counts[key]
        dev.extend(ordered[:count])
        train.extend(ordered[count:])
    train.sort(key=lambda row: stable_key(str(row["样本编号"]), seed + 1))
    dev.sort(key=lambda row: stable_key(str(row["样本编号"]), seed + 2))
    return train, dev


def to_json_record(row: Record, audit: Record) -> Record:
    label = manual_label(row)
    timeline = str(audit.get("query_timeline", "")).strip()
    if not timeline:
        raise ValueError(f"{row['样本编号']} has no query timeline")
    return {
        "messages": [
            {"role": "user", "content": f"{TASK_PREAMBLE}\n{timeline}"},
            {"role": "assistant", "content": label},
        ],
        "meta": {
            "review_id": row["样本编号"],
            "sample_group": row["样本类型"],
            "human_label": label,
            "source_business_label": str(row["原始业务标签"]).strip(),
            "previous_model_label": str(row["大模型预测标签"]).strip(),
            "mobile_md5": str(audit.get("mobile_md5", "")).strip(),
            "sequence_hash": str(audit.get("sequence_hash", "")).strip(),
            "data_source": "annotator_review_800",
        },
    }


def write_jsonl(path: Path, rows: Sequence[Record], audits: Dict[str, Record]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            review_id = str(row["样本编号"]).strip()
            handle.write(json.dumps(to_json_record(row, audits[review_id]), ensure_ascii=False) + "\n")


def summarize(rows: Sequence[Record]) -> Record:
    return {
        "size": len(rows),
        "human_label_counts": dict(sorted(Counter(manual_label(row) for row in rows).items())),
        "sample_group_x_human_label": {
            f"{group}|{label}": count
            for (group, label), count in sorted(
                Counter((str(row["样本类型"]).strip(), manual_label(row)) for row in rows).items()
            )
        },
        "source_business_x_human_label": {
            f"{business}|{label}": count
            for (business, label), count in sorted(
                Counter((str(row["原始业务标签"]).strip(), manual_label(row)) for row in rows).items()
            )
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--review-csv", required=True)
    parser.add_argument("--audit-csv", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--dev-size", type=int, default=240)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    review_path = Path(args.review_csv).resolve()
    audit_path = Path(args.audit_csv).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = load_csv(review_path)
    audits = {str(row["review_id"]).strip(): row for row in load_csv(audit_path)}
    review_ids = [str(row["样本编号"]).strip() for row in rows]
    if len(review_ids) != len(set(review_ids)):
        raise ValueError("duplicate review IDs")
    missing = sorted(set(review_ids) - set(audits))
    if missing:
        raise ValueError(f"audit timelines missing for {len(missing)} review IDs")

    train, dev = stratified_split(rows, args.dev_size, args.seed)
    train_path = out_dir / "human_review_train_560.jsonl"
    dev_path = out_dir / "human_review_dev_240.jsonl"
    write_jsonl(train_path, train, audits)
    write_jsonl(dev_path, dev, audits)
    manifest = {
        "method": "deterministic_stratified_human_label_split",
        "strata": ["样本类型", "人工标注"],
        "label_precedence": ["人工最终标签（0/1）", "人工标注"],
        "timeline_source": "selection_audit_800.csv/query_timeline",
        "seed": args.seed,
        "review_csv": str(review_path),
        "audit_csv": str(audit_path),
        "task_preamble": TASK_PREAMBLE,
        "all": summarize(rows),
        "train": summarize(train),
        "dev": summarize(dev),
        "train_ids": [row["样本编号"] for row in train],
        "dev_ids": [row["样本编号"] for row in dev],
    }
    (out_dir / "split_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"train": manifest["train"], "dev": manifest["dev"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
