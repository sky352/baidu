#!/usr/bin/env python
"""Summarize counterfactual runs for thesis-style tables."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


def load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl_stats(path: Path) -> dict[str, Any]:
    label_tier = Counter()
    noisy = 0
    total = 0
    continue_count = 0
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            total += 1
            if obj.get("counterfactual_label") == "continue":
                continue_count += 1
            tier = obj.get("label_tier")
            if tier is not None:
                label_tier[tier] += 1
            if obj.get("is_noisy_label"):
                noisy += 1
    return {
        "n": total,
        "continue_rate": continue_count / total if total else None,
        "label_tier": label_tier,
        "noisy_ratio": noisy / total if total else None,
    }


def fmt(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def collect_row(run_dir: Path) -> dict[str, Any]:
    analysis = load_json(run_dir / "analysis_summary.json") or load_json(run_dir / "analysis_summary_sklearn.json")
    counterfactual_stats = load_jsonl_stats(run_dir / "counterfactual_results.jsonl")

    row = {
        "run": run_dir.name,
        "n_cf": counterfactual_stats["n"],
        "pearson": None,
        "spearman": None,
        "sign_agreement": None,
        "continue_rate": counterfactual_stats["continue_rate"],
        "gold": counterfactual_stats["label_tier"].get("gold", 0),
        "silver": counterfactual_stats["label_tier"].get("silver", 0),
        "bronze": counterfactual_stats["label_tier"].get("bronze", 0),
        "noisy": counterfactual_stats["label_tier"].get("noisy", 0),
        "noisy_ratio": counterfactual_stats["noisy_ratio"],
    }

    if analysis:
        row["pearson"] = analysis.get("pearson_weak_vs_continue", analysis.get("pearson_raw"))
        row["spearman"] = analysis.get("spearman_weak_vs_continue", analysis.get("spearman_raw"))
        row["sign_agreement"] = analysis.get("sign_agreement")
    return row


def build_markdown(rows: list[dict[str, Any]]) -> str:
    lines = [
        "# Counterfactual Scale Summary",
        "",
        "| Run | n_cf | Pearson | Spearman | Sign Agreement | Continue Rate | Gold | Silver | Bronze | Noisy | Noisy Ratio |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    row["run"],
                    fmt(row["n_cf"]),
                    fmt(row["pearson"]),
                    fmt(row["spearman"]),
                    fmt(row["sign_agreement"]),
                    fmt(row["continue_rate"]),
                    fmt(row["gold"]),
                    fmt(row["silver"]),
                    fmt(row["bronze"]),
                    fmt(row["noisy"]),
                    fmt(row["noisy_ratio"]),
                ]
            )
            + " |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize counterfactual run scales")
    parser.add_argument("run_dirs", nargs="+", help="Run directories with counterfactual_results.jsonl")
    parser.add_argument("--output", type=str, default="")
    args = parser.parse_args()

    rows = [collect_row(Path(run_dir)) for run_dir in args.run_dirs]
    markdown = build_markdown(rows)
    print(markdown)
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(markdown, encoding="utf-8")


if __name__ == "__main__":
    main()
