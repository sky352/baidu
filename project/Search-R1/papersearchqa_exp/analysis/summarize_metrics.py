#!/usr/bin/env python
import argparse
import json
from pathlib import Path


def mean(values):
    return sum(values) / len(values) if values else 0.0


def main():
    parser = argparse.ArgumentParser(description="Summarize PaperSearchQA metrics from JSONL results")
    parser.add_argument("--input", type=str, required=True, help="Path to result JSONL")
    args = parser.parse_args()

    path = Path(args.input)
    rows = []
    with path.open() as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))

    if not rows:
        print("No rows found.")
        return

    summary = {
        "num_samples": len(rows),
        "em": mean([1.0 if row.get("is_correct") else 0.0 for row in rows]),
        "f1": mean([float(row.get("f1", 0.0)) for row in rows]),
        "avg_search_rounds": mean([float(row.get("num_searches", 0.0)) for row in rows]),
        "avg_docs_accessed": mean([float(row.get("num_docs_accessed", 0.0)) for row in rows]),
        "avg_generated_tokens": mean([float(row.get("generated_tokens", 0.0)) for row in rows]),
        "avg_reasoning_tokens": mean([float(row.get("reasoning_tokens", 0.0)) for row in rows]),
        "avg_cost": mean([float(row.get("cost", 0.0)) for row in rows]),
        "avg_efficiency": mean([float(row.get("efficiency", 0.0)) for row in rows]),
        "avg_latency_sec": mean([float(row.get("sample_latency_sec", 0.0)) for row in rows]),
        "repeated_query_rate": mean([1.0 if row.get("has_repeated_query") else 0.0 for row in rows]),
    }

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
