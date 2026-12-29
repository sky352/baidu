#!/usr/bin/env python
"""Create a deterministic stratified P1/dev/holdout split for the ACE run."""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--dev-ratio", type=float, default=0.15)
    args = parser.parse_args()
    if args.train_ratio <= 0 or args.dev_ratio <= 0 or args.train_ratio + args.dev_ratio >= 1:
        raise ValueError("train/dev ratios must be positive and leave holdout examples")

    rows = json.loads(Path(args.input).read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError("input must be a JSON list")
    buckets = defaultdict(list)
    for row in rows:
        key = (row.get("人工确认一级", ""), row.get("人工确认二级", ""))
        buckets[key].append(row)

    rng = random.Random(args.seed)
    train, dev, holdout = [], [], []
    for key in sorted(buckets, key=lambda value: (str(value[0]), str(value[1]))):
        values = list(buckets[key])
        rng.shuffle(values)
        n = len(values)
        n_train = int(n * args.train_ratio)
        n_dev = int(n * args.dev_ratio)
        # Keep singleton and two-example strata represented in holdout.
        if n >= 3 and n_train == 0:
            n_train = 1
        if n >= 2 and n_train + n_dev >= n:
            n_dev = max(0, n - n_train - 1)
        train.extend(values[:n_train])
        dev.extend(values[n_train:n_train + n_dev])
        holdout.extend(values[n_train + n_dev:])

    rng.shuffle(train)
    rng.shuffle(dev)
    rng.shuffle(holdout)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, values in (("source_p1.json", train), ("dev.json", dev), ("holdout.json", holdout)):
        (out_dir / name).write_text(json.dumps(values, ensure_ascii=False, indent=2), encoding="utf-8")
    manifest = {
        "input": str(Path(args.input).resolve()),
        "seed": args.seed,
        "ratios": {"source_p1": args.train_ratio, "dev": args.dev_ratio, "holdout": 1 - args.train_ratio - args.dev_ratio},
        "counts": {"source_p1": len(train), "dev": len(dev), "holdout": len(holdout)},
        "strata": len(buckets),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
