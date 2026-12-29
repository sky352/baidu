#!/usr/bin/env python
"""Compare continue-value / stopping experiment runs.

Reads analysis_summary.json and lightgbm_summary.json from multiple run
directories and emits a compact markdown table for easy comparison.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def fmt(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def collect_row(run_dir: Path) -> dict[str, Any]:
    analysis = load_json(run_dir / "analysis_summary.json")
    lightgbm = load_json(run_dir / "lightgbm_summary.json")

    row = {
        "run": run_dir.name,
        "n_cf": None,
        "pearson": None,
        "spearman": None,
        "label_mode": "none",
        "weight_mode": "none",
        "roc_auc": None,
        "pr_auc": None,
        "f1": None,
        "recall": None,
        "bal_acc": None,
        "r2": None,
    }

    if analysis:
        row["n_cf"] = analysis.get("n")
        row["pearson"] = analysis.get("pearson_weak_vs_continue")
        row["spearman"] = analysis.get("spearman_weak_vs_continue")

    if lightgbm:
        include_tiers = lightgbm.get("include_tiers")
        if include_tiers:
            row["label_mode"] = "+".join(include_tiers)
        sample_weight_col = lightgbm.get("sample_weight_col")
        if sample_weight_col:
            row["weight_mode"] = sample_weight_col

        cls = lightgbm.get("classifier", {}).get("oof", {})
        reg = lightgbm.get("regressor", {}).get("oof", {})
        row["roc_auc"] = cls.get("roc_auc")
        row["pr_auc"] = cls.get("pr_auc")
        row["f1"] = cls.get("f1")
        row["recall"] = cls.get("recall")
        row["bal_acc"] = cls.get("balanced_accuracy")
        row["r2"] = reg.get("r2")

    return row


def build_markdown(rows: list[dict[str, Any]]) -> str:
    header = (
        "| Run | n_cf | Pearson | Spearman | Label Mode | Weight Mode | "
        "ROC-AUC | PR-AUC | F1 | Recall | BalAcc | R2 |\n"
        "|---|---:|---:|---:|---|---|---:|---:|---:|---:|---:|---:|"
    )
    lines = [header]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    row["run"],
                    fmt(row["n_cf"]),
                    fmt(row["pearson"]),
                    fmt(row["spearman"]),
                    fmt(row["label_mode"]),
                    fmt(row["weight_mode"]),
                    fmt(row["roc_auc"]),
                    fmt(row["pr_auc"]),
                    fmt(row["f1"]),
                    fmt(row["recall"]),
                    fmt(row["bal_acc"]),
                    fmt(row["r2"]),
                ]
            )
            + " |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare stopping experiment runs")
    parser.add_argument("run_dirs", nargs="+", help="Run directories to compare")
    parser.add_argument("--output", type=str, default="", help="Optional markdown output path")
    args = parser.parse_args()

    rows = [collect_row(Path(run_dir)) for run_dir in args.run_dirs]
    markdown = build_markdown(rows)
    print(markdown)

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(markdown + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
