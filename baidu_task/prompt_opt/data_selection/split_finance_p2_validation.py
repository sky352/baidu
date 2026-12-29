#!/usr/bin/env python
"""Create deterministic, label-stratified P2 dev and holdout files."""

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List


Record = Dict[str, Any]


def read_jsonl(path: Path) -> List[Record]:
    rows: List[Record] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError("%s:%d is not a JSON object" % (path, line_number))
            rows.append(value)
    return rows


def write_jsonl(path: Path, rows: List[Record]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def sample_label(row: Record) -> str:
    messages = row.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("row has no messages")
    label = str(messages[-1].get("content", "")).strip()
    if label not in {"0", "1"}:
        raise ValueError("unsupported label: %r" % label)
    return label


def sample_text(row: Record) -> str:
    messages = row.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("row has no messages")
    user_messages = [str(x.get("content", "")) for x in messages if x.get("role") == "user"]
    return " ".join(" ".join(user_messages).split())


def partition_label_conflicts(rows: List[Record]) -> tuple[List[Record], List[Record]]:
    labels_by_text: Dict[str, set[str]] = defaultdict(set)
    for row in rows:
        labels_by_text[sample_text(row)].add(sample_label(row))
    conflicting_texts = {text for text, labels in labels_by_text.items() if len(labels) > 1}
    clean = [row for row in rows if sample_text(row) not in conflicting_texts]
    conflicts = [row for row in rows if sample_text(row) in conflicting_texts]
    return clean, conflicts


def split_rows(rows: List[Record], dev_ratio: float, seed: int) -> tuple[List[Record], List[Record]]:
    if not 0.0 < dev_ratio < 1.0:
        raise ValueError("dev_ratio must be between 0 and 1")

    grouped: Dict[str, List[Record]] = defaultdict(list)
    for row in rows:
        text = sample_text(row)
        label = sample_label(row)
        grouped[text].append(row)
        if any(sample_label(item) != label for item in grouped[text]):
            raise ValueError("identical P2 sequences have conflicting labels")

    groups_by_label: Dict[str, List[List[Record]]] = defaultdict(list)
    for group in grouped.values():
        groups_by_label[sample_label(group[0])].append(group)

    rng = random.Random(seed)
    dev: List[Record] = []
    holdout: List[Record] = []
    for label in sorted(groups_by_label):
        groups = groups_by_label[label]
        rng.shuffle(groups)
        target = round(sum(len(group) for group in groups) * dev_ratio)
        selected = 0
        for group in groups:
            if selected < target:
                dev.extend(group)
                selected += len(group)
            else:
                holdout.extend(group)

    rng.shuffle(dev)
    rng.shuffle(holdout)
    return dev, holdout


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def counts(rows: List[Record]) -> Dict[str, Any]:
    return {
        "total": len(rows),
        "labels": dict(sorted(Counter(sample_label(row) for row in rows).items())),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--dev-ratio", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    input_path = Path(args.input).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = read_jsonl(input_path)
    clean_rows, conflicts = partition_label_conflicts(rows)
    dev, holdout = split_rows(clean_rows, args.dev_ratio, args.seed)
    dev_path = out_dir / ("p2_dev_seed%d.jsonl" % args.seed)
    holdout_path = out_dir / ("p2_holdout_seed%d.jsonl" % args.seed)
    conflicts_path = out_dir / "audit_exact_label_conflicts.jsonl"
    manifest_path = out_dir / "p2_split_manifest.json"
    write_jsonl(dev_path, dev)
    write_jsonl(holdout_path, holdout)
    write_jsonl(conflicts_path, conflicts)

    dev_texts = {sample_text(row) for row in dev}
    holdout_texts = {sample_text(row) for row in holdout}
    manifest = {
        "input": str(input_path),
        "input_sha256": file_sha256(input_path),
        "seed": args.seed,
        "dev_ratio": args.dev_ratio,
        "source": counts(rows),
        "excluded_exact_label_conflicts": {
            "path": str(conflicts_path),
            **counts(conflicts),
            "sequence_groups": len({sample_text(row) for row in conflicts}),
        },
        "usable": counts(clean_rows),
        "dev": {"path": str(dev_path), **counts(dev)},
        "holdout": {"path": str(holdout_path), **counts(holdout)},
        "normalized_sequence_overlap": len(dev_texts & holdout_texts),
    }
    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
