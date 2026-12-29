#!/usr/bin/env python
"""Diagnose PaperSearchQA difficulty and export a hard subset."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any

import pandas as pd

from papersearchqa_exp.utils.metrics_utils import em_check, f1_score as qa_f1


def load_rows(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def sample_key(row: dict[str, Any]) -> str:
    if row.get("sample_idx") is not None:
        return f"id::{int(row['sample_idx'])}"
    return "q::" + row["question"].strip()


def normalize_eval_row(row: dict[str, Any]) -> dict[str, Any]:
    final_answer = row.get("final_answer", "") or ""
    golden_answers = row.get("golden_answers") or []
    steps = row.get("steps") or []
    is_correct = row.get("is_correct")
    if is_correct is None and final_answer:
        is_correct = bool(em_check(final_answer, golden_answers))
    f1 = row.get("f1")
    if f1 is None and final_answer:
        f1 = float(qa_f1(final_answer, golden_answers))
    num_docs_accessed = row.get("num_docs_accessed")
    if num_docs_accessed is None and steps:
        num_docs_accessed = 0
        for step in steps:
            docs = step.get("retrieved_docs") or step.get("search_docs") or []
            num_docs_accessed += len(docs)
    has_repeated_query = row.get("has_repeated_query")
    if has_repeated_query is None and steps:
        seen = set()
        has_repeated_query = False
        for step in steps:
            query = (step.get("search_query") or "").strip()
            if not query:
                continue
            if query in seen:
                has_repeated_query = True
                break
            seen.add(query)
    return {
        "sample_key": sample_key(row),
        "sample_idx": row.get("sample_idx"),
        "question": row.get("question", ""),
        "golden_answers": golden_answers,
        "final_answer": final_answer,
        "is_correct": bool(is_correct),
        "f1": float(f1 or 0.0),
        "num_searches": int(row.get("num_searches", 0) or 0),
        "num_docs_accessed": int(num_docs_accessed or 0),
        "has_repeated_query": bool(has_repeated_query),
        "cost": float(row.get("cost", 0.0) or 0.0),
    }


def build_index(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    index = {}
    for raw in rows:
        row = normalize_eval_row(raw)
        index[row["sample_key"]] = row
    return index


def reason_flags(
    nr: dict[str, Any],
    sr: dict[str, Any],
    f1_gain_threshold: float,
    min_multi_searches: int,
) -> tuple[dict[str, bool], float]:
    f1_gain = sr["f1"] - nr["f1"]
    flags = {
        "direct_easy": nr["is_correct"],
        "search_needed": (not nr["is_correct"]) and sr["is_correct"],
        "search_helped_partial": (not sr["is_correct"]) and f1_gain >= f1_gain_threshold,
        "multi_search": sr["num_searches"] >= min_multi_searches,
        "repeated_query": sr["has_repeated_query"],
        "search_failure_after_search": (not nr["is_correct"]) and (not sr["is_correct"]) and sr["num_searches"] > 0,
    }
    flags["hard"] = any(
        [
            flags["search_needed"],
            flags["search_helped_partial"],
            flags["multi_search"],
            flags["repeated_query"],
        ]
    )
    return flags, f1_gain


def merge_rows(
    nr_index: dict[str, dict[str, Any]],
    sr_index: dict[str, dict[str, Any]],
    f1_gain_threshold: float,
    min_multi_searches: int,
) -> list[dict[str, Any]]:
    shared_keys = sorted(set(nr_index) & set(sr_index))
    merged = []
    for key in shared_keys:
        nr = nr_index[key]
        sr = sr_index[key]
        flags, f1_gain = reason_flags(nr, sr, f1_gain_threshold, min_multi_searches)
        reasons = [name for name, value in flags.items() if name not in {"direct_easy", "hard"} and value]
        merged.append(
            {
                "sample_key": key,
                "sample_idx": nr.get("sample_idx", sr.get("sample_idx")),
                "question": nr["question"],
                "golden_answers": nr["golden_answers"],
                "no_retrieval_correct": nr["is_correct"],
                "no_retrieval_f1": nr["f1"],
                "no_retrieval_answer": nr["final_answer"],
                "search_correct": sr["is_correct"],
                "search_f1": sr["f1"],
                "search_answer": sr["final_answer"],
                "f1_gain": f1_gain,
                "num_searches": sr["num_searches"],
                "num_docs_accessed": sr["num_docs_accessed"],
                "has_repeated_query": sr["has_repeated_query"],
                "search_cost": sr["cost"],
                "flags": flags,
                "hard_reasons": reasons,
            }
        )
    return merged


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise ValueError("No aligned rows found between no-retrieval and search results.")
    hard_rows = [row for row in rows if row["flags"]["hard"]]
    counter = Counter()
    for row in rows:
        for flag_name, value in row["flags"].items():
            if value:
                counter[flag_name] += 1
    reason_counter = Counter()
    for row in hard_rows:
        reason_counter.update(row["hard_reasons"])

    summary = {
        "num_samples": len(rows),
        "no_retrieval": {
            "em": mean(1.0 if row["no_retrieval_correct"] else 0.0 for row in rows),
            "f1": mean(row["no_retrieval_f1"] for row in rows),
        },
        "search": {
            "em": mean(1.0 if row["search_correct"] else 0.0 for row in rows),
            "f1": mean(row["search_f1"] for row in rows),
            "avg_searches": mean(row["num_searches"] for row in rows),
            "avg_docs_accessed": mean(row["num_docs_accessed"] for row in rows),
            "repeated_query_rate": mean(1.0 if row["has_repeated_query"] else 0.0 for row in rows),
        },
        "difficulty_buckets": {
            "direct_easy": counter["direct_easy"],
            "search_needed": counter["search_needed"],
            "search_helped_partial": counter["search_helped_partial"],
            "multi_search": counter["multi_search"],
            "repeated_query": counter["repeated_query"],
            "search_failure_after_search": counter["search_failure_after_search"],
            "hard": counter["hard"],
        },
        "hard_subset": {
            "count": len(hard_rows),
            "rate": len(hard_rows) / len(rows),
            "avg_f1_gain": mean(row["f1_gain"] for row in hard_rows) if hard_rows else 0.0,
            "avg_searches": mean(row["num_searches"] for row in hard_rows) if hard_rows else 0.0,
            "reason_counts": dict(reason_counter),
        },
    }
    summary["difficulty_bucket_rates"] = {
        key: value / len(rows) for key, value in summary["difficulty_buckets"].items()
    }
    return summary


def write_report(path: Path, summary: dict[str, Any]) -> None:
    bucket_rates = summary["difficulty_bucket_rates"]
    reason_counts = summary["hard_subset"]["reason_counts"]
    lines = [
        "# PaperSearchQA Difficulty Diagnosis",
        "",
        "## Overall",
        "",
        f"- Samples: {summary['num_samples']}",
        f"- No-retrieval EM/F1: {summary['no_retrieval']['em']:.4f} / {summary['no_retrieval']['f1']:.4f}",
        f"- Search EM/F1: {summary['search']['em']:.4f} / {summary['search']['f1']:.4f}",
        f"- Avg searches: {summary['search']['avg_searches']:.4f}",
        f"- Avg docs accessed: {summary['search']['avg_docs_accessed']:.4f}",
        f"- Repeated-query rate: {summary['search']['repeated_query_rate']:.4f}",
        "",
        "## Difficulty Buckets",
        "",
        "| Bucket | Count | Rate |",
        "|---|---:|---:|",
    ]
    for key, value in summary["difficulty_buckets"].items():
        lines.append(f"| {key} | {value} | {bucket_rates[key]:.4f} |")
    lines.extend(
        [
            "",
            "## Hard Subset",
            "",
            f"- Count: {summary['hard_subset']['count']}",
            f"- Rate: {summary['hard_subset']['rate']:.4f}",
            f"- Avg F1 gain vs no-retrieval: {summary['hard_subset']['avg_f1_gain']:.4f}",
            f"- Avg searches: {summary['hard_subset']['avg_searches']:.4f}",
            "",
            "## Hard Reasons",
            "",
            "| Reason | Count |",
            "|---|---:|",
        ]
    )
    for key, value in sorted(reason_counts.items()):
        lines.append(f"| {key} | {value} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def export_hard_subset(
    rows: list[dict[str, Any]],
    source_parquet: Path | None,
    output_dir: Path,
) -> None:
    hard_rows = [row for row in rows if row["flags"]["hard"]]
    (output_dir / "hard_cases.jsonl").write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in hard_rows) + ("\n" if hard_rows else ""),
        encoding="utf-8",
    )
    if source_parquet is None:
        return
    df = pd.read_parquet(source_parquet)
    if not hard_rows:
        df.iloc[[]].to_parquet(output_dir / "hard_subset.parquet", index=False)
        return
    sample_indices = [int(row["sample_idx"]) for row in hard_rows if row.get("sample_idx") is not None]
    subset = df.iloc[sample_indices].copy()
    subset["difficulty_sample_idx"] = sample_indices
    subset.to_parquet(output_dir / "hard_subset.parquet", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnose PaperSearchQA difficulty and export a hard subset")
    parser.add_argument("--no_retrieval", type=str, required=True)
    parser.add_argument("--search_eval", type=str, required=True)
    parser.add_argument("--source_parquet", type=str, default="")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--f1_gain_threshold", type=float, default=0.15)
    parser.add_argument("--min_multi_searches", type=int, default=2)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    nr_index = build_index(load_rows(Path(args.no_retrieval)))
    sr_index = build_index(load_rows(Path(args.search_eval)))
    merged = merge_rows(
        nr_index,
        sr_index,
        f1_gain_threshold=args.f1_gain_threshold,
        min_multi_searches=args.min_multi_searches,
    )
    summary = summarize(merged)

    (output_dir / "difficulty_merged.jsonl").write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in merged) + "\n",
        encoding="utf-8",
    )
    (output_dir / "difficulty_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_report(output_dir / "difficulty_report.md", summary)
    export_hard_subset(
        merged,
        Path(args.source_parquet) if args.source_parquet else None,
        output_dir,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Saved difficulty analysis to {output_dir}")


if __name__ == "__main__":
    main()
