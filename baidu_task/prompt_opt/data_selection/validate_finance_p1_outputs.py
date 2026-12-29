#!/usr/bin/env python3
"""Validate generated finance P1 selection artifacts and data isolation."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, Set

import numpy as np

try:
    from .finance_p1_common import read_jsonl, sample_label
except ImportError:
    from finance_p1_common import read_jsonl, sample_label


Record = Dict[str, Any]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        default="/ssd3/qianxiyu/task/prompt_opt/data_selection_out/finance_p1_v2_temporal_bge",
    )
    return parser.parse_args()


def meta_values(rows: Iterable[Record], field: str) -> Set[str]:
    return {str((row.get("meta") or {}).get(field, "")) for row in rows}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def main() -> int:
    output_dir = Path(parse_args().output_dir)
    with (output_dir / "p1_selection_manifest.json").open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    with (output_dir / "bge_embedding_manifest.json").open("r", encoding="utf-8") as handle:
        embedding_manifest = json.load(handle)

    rows = {
        "master": read_jsonl(output_dir / "p1_master.jsonl"),
        "opt": read_jsonl(output_dir / "p1_opt_selected.jsonl"),
        "dev": read_jsonl(output_dir / "p1_dev_fixed.jsonl"),
        "conflicts": read_jsonl(output_dir / "audit_exact_label_conflicts.jsonl"),
        "duplicates": read_jsonl(output_dir / "audit_same_label_duplicates.jsonl"),
        "suspects": read_jsonl(output_dir / "audit_proxy_label_suspects.jsonl"),
    }
    counts = manifest["counts"]
    require(len(rows["master"]) == counts["master"], "master count mismatch")
    require(len(rows["opt"]) == manifest["selection"]["selected_total"], "opt count mismatch")
    require(len(rows["dev"]) == counts["fixed_dev"]["total"], "dev count mismatch")
    require(len(rows["conflicts"]) == counts["exact_label_conflicts"], "conflict count mismatch")
    require(len(rows["duplicates"]) == counts["same_label_duplicates"], "duplicate count mismatch")
    require(len(rows["suspects"]) == counts["proxy_label_suspects"], "suspect count mismatch")

    opt_mobiles = meta_values(rows["opt"], "mobile_md5")
    dev_mobiles = meta_values(rows["dev"], "mobile_md5")
    opt_sequences = meta_values(rows["opt"], "sequence_hash")
    dev_sequences = meta_values(rows["dev"], "sequence_hash")
    require(len(opt_mobiles) == len(rows["opt"]), "duplicate mobile in opt")
    require(len(dev_mobiles) == len(rows["dev"]), "duplicate mobile in dev")
    require(len(opt_sequences) == len(rows["opt"]), "duplicate sequence in opt")
    require(len(dev_sequences) == len(rows["dev"]), "duplicate sequence in dev")
    require(opt_mobiles.isdisjoint(dev_mobiles), "opt/dev mobile leakage")
    require(opt_sequences.isdisjoint(dev_sequences), "opt/dev exact-sequence leakage")

    opt_labels = Counter(sample_label(row) for row in rows["opt"])
    dev_labels = Counter(sample_label(row) for row in rows["dev"])
    require(opt_labels[0] == 5 * opt_labels[1], "opt negative ratio is not 1:5")
    expected_dev_rate = float(manifest["config"]["dev_positive_rate"])
    actual_dev_rate = dev_labels[1] / max(len(rows["dev"]), 1)
    require(abs(actual_dev_rate - expected_dev_rate) <= 0.002, "dev positive rate mismatch")

    reasons = Counter(
        str(((row.get("meta") or {}).get("selection") or {}).get("reason", ""))
        for row in rows["opt"]
    )
    require(reasons["all_clean_positive"] == opt_labels[1], "positive selection reason mismatch")
    for reason, expected in manifest["selection"]["negative_counts_actual"].items():
        require(reasons[reason] == expected, f"selection reason mismatch: {reason}")

    conflict_labels: Dict[str, Set[int]] = defaultdict(set)
    for row in rows["conflicts"]:
        meta = row.get("meta") or {}
        require(meta.get("audit_reason") == "exact_sequence_label_conflict", "bad conflict audit reason")
        conflict_labels[str(meta.get("sequence_hash", ""))].add(sample_label(row))
    require(all(labels == {0, 1} for labels in conflict_labels.values()), "invalid conflict group")
    require(
        all((row.get("meta") or {}).get("audit_reason") == "same_label_exact_duplicate" for row in rows["duplicates"]),
        "bad duplicate audit reason",
    )
    require(
        all((row.get("meta") or {}).get("audit_reason") == "low_out_of_fold_label_consistency" for row in rows["suspects"]),
        "bad proxy-suspect audit reason",
    )

    embedding_path = output_dir / "bge_embeddings.float16.npy"
    embeddings = np.load(embedding_path, mmap_mode="r")
    expected_shape = tuple(embedding_manifest["shape"])
    require(embeddings.shape == expected_shape, "embedding shape mismatch")
    require(embeddings.shape[0] == counts["clean_opt_candidates"], "embedding row count mismatch")
    require(embedding_manifest.get("pooling") == "cls", "embedding pooling is not CLS")
    require(bool(embedding_manifest.get("normalized")), "embedding manifest is not normalized")
    check_indices = np.linspace(0, len(embeddings) - 1, min(2048, len(embeddings)), dtype=np.int64)
    norms = np.linalg.norm(np.asarray(embeddings[check_indices], dtype=np.float32), axis=1)
    max_norm_error = float(np.max(np.abs(norms - 1.0)))
    require(max_norm_error < 0.002, f"embedding normalization error: {max_norm_error}")

    report = {
        "status": "ok",
        "opt": {"total": len(rows["opt"]), "positive": opt_labels[1], "negative": opt_labels[0]},
        "dev": {
            "total": len(rows["dev"]),
            "positive": dev_labels[1],
            "negative": dev_labels[0],
            "positive_rate": round(actual_dev_rate, 6),
        },
        "audit": {
            "conflict_rows": len(rows["conflicts"]),
            "conflict_groups": len(conflict_labels),
            "same_label_duplicates": len(rows["duplicates"]),
            "proxy_suspects": len(rows["suspects"]),
        },
        "embedding": {
            "shape": list(embeddings.shape),
            "dtype": str(embeddings.dtype),
            "max_sampled_norm_error": round(max_norm_error, 8),
        },
        "selection_reasons": dict(sorted(reasons.items())),
        "isolation": {"mobile_overlap": 0, "exact_sequence_overlap": 0},
    }
    with (output_dir / "p1_validation_report.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
