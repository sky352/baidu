#!/usr/bin/env python3
"""Build diverse cross-label P2-dev contrast pairs with a local BGE model."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

try:
    from .finance_p1_common import read_jsonl, sample_label, sample_query, write_jsonl
    from .select_finance_p1_coreset import encode_bge
except ImportError:
    from finance_p1_common import read_jsonl, sample_label, sample_query, write_jsonl
    from select_finance_p1_coreset import encode_bge


Record = Dict[str, Any]
Pair = Tuple[int, int, float]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def nearest_unique_cross_label_pairs(labels: np.ndarray, embeddings: np.ndarray) -> List[Pair]:
    """Match each positive to a unique nearest negative, hardest pairs first."""
    positive = np.flatnonzero(labels == 1)
    negative = np.flatnonzero(labels == 0)
    if not len(positive) or not len(negative):
        return []
    similarities = embeddings[positive] @ embeddings[negative].T
    nearest_similarity = similarities.max(axis=1)
    positive_order = sorted(
        range(len(positive)),
        key=lambda idx: (-float(nearest_similarity[idx]), int(positive[idx])),
    )
    unused_negative = set(range(len(negative)))
    pairs: List[Pair] = []
    for positive_local in positive_order:
        ranked_negative = np.argsort(-similarities[positive_local], kind="stable")
        negative_local = next(
            (int(idx) for idx in ranked_negative if int(idx) in unused_negative),
            None,
        )
        if negative_local is None:
            break
        unused_negative.remove(negative_local)
        pairs.append(
            (
                int(positive[positive_local]),
                int(negative[negative_local]),
                float(similarities[positive_local, negative_local]),
            )
        )
    return pairs


def select_diverse_pairs(
    pairs: Sequence[Pair], embeddings: np.ndarray, count: int
) -> List[Pair]:
    """Use deterministic farthest-first sampling over hard boundary-pair centers."""
    if count <= 0 or not pairs:
        return []
    usable = list(pairs)
    centers = np.asarray(
        [embeddings[pos_idx] + embeddings[neg_idx] for pos_idx, neg_idx, _ in usable],
        dtype=np.float32,
    )
    centers /= np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), 1e-12)
    selected = [0]
    remaining = set(range(1, len(usable)))
    while remaining and len(selected) < min(count, len(usable)):
        next_idx = min(
            remaining,
            key=lambda idx: (
                float(np.max(centers[idx] @ centers[np.asarray(selected)].T)),
                -float(usable[idx][2]),
                idx,
            ),
        )
        selected.append(next_idx)
        remaining.remove(next_idx)
    return [usable[idx] for idx in selected]


def select_similarity_band(
    pairs: Sequence[Pair], lower_quantile: float, upper_quantile: float
) -> Tuple[List[Pair], float, float]:
    """Drop both near-duplicate conflicts and pairs too distant to be informative."""
    if not 0.0 <= lower_quantile < upper_quantile <= 1.0:
        raise ValueError("similarity quantiles must satisfy 0 <= lower < upper <= 1")
    if not pairs:
        return [], 0.0, 0.0
    similarities = np.asarray([pair[2] for pair in pairs], dtype=np.float32)
    lower = float(np.quantile(similarities, lower_quantile))
    upper = float(np.quantile(similarities, upper_quantile))
    filtered = [pair for pair in pairs if lower <= pair[2] <= upper]
    filtered.sort(key=lambda pair: (-pair[2], pair[0], pair[1]))
    return filtered, lower, upper


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="P2-dev JSONL; never pass holdout here.")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--pair-count", type=int, default=16)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--max-query-chars", type=int, default=900)
    parser.add_argument("--similarity-lower-quantile", type=float, default=0.50)
    parser.add_argument("--similarity-upper-quantile", type=float, default=0.95)
    parser.add_argument("--force-embeddings", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.pair_count < 1:
        raise ValueError("pair-count must be at least 1")
    input_path = Path(args.input).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = read_jsonl(input_path)
    texts = [sample_query(row) for row in rows]
    labels = np.asarray([sample_label(row) for row in rows], dtype=np.int64)
    if set(labels.tolist()) != {0, 1}:
        raise ValueError("P2-dev input must contain labels 0 and 1")

    embedding_path = out_dir / "p2_dev_bge_embeddings.float16.npy"
    embedding_manifest_path = out_dir / "p2_dev_bge_embedding_manifest.json"
    input_hash = file_sha256(input_path)
    embeddings: np.ndarray
    if embedding_path.exists() and embedding_manifest_path.exists() and not args.force_embeddings:
        with embedding_manifest_path.open("r", encoding="utf-8") as handle:
            embedding_manifest = json.load(handle)
        if (
            embedding_manifest.get("input_sha256") == input_hash
            and embedding_manifest.get("model") == args.model_path
        ):
            embeddings = np.load(embedding_path).astype(np.float32)
            embeddings /= np.maximum(np.linalg.norm(embeddings, axis=1, keepdims=True), 1e-12)
        else:
            embeddings = np.empty((0, 0), dtype=np.float32)
    else:
        embeddings = np.empty((0, 0), dtype=np.float32)
    if embeddings.shape[0] != len(rows):
        embeddings = encode_bge(
            texts,
            args.model_path,
            args.device,
            args.batch_size,
            args.max_length,
        )
        np.save(embedding_path, embeddings.astype(np.float16))
        with embedding_manifest_path.open("w", encoding="utf-8") as handle:
            json.dump(
                {
                    "input": str(input_path),
                    "input_sha256": input_hash,
                    "model": args.model_path,
                    "pooling": "cls",
                    "normalized": True,
                    "shape": list(embeddings.shape),
                },
                handle,
                ensure_ascii=False,
                indent=2,
            )

    all_pairs = nearest_unique_cross_label_pairs(labels, embeddings)
    band_pairs, similarity_lower, similarity_upper = select_similarity_band(
        all_pairs,
        args.similarity_lower_quantile,
        args.similarity_upper_quantile,
    )
    selected = select_diverse_pairs(band_pairs, embeddings, args.pair_count)
    output_rows: List[Record] = []
    for rank, (positive_idx, negative_idx, similarity) in enumerate(selected, 1):
        output_rows.append(
            {
                "pair_id": "p2_boundary_%03d" % rank,
                "positive": {
                    "input": texts[positive_idx][: args.max_query_chars],
                    "label": "1",
                    "source_index": positive_idx,
                },
                "negative": {
                    "input": texts[negative_idx][: args.max_query_chars],
                    "label": "0",
                    "source_index": negative_idx,
                },
                "cosine_similarity": round(similarity, 6),
            }
        )

    pair_path = out_dir / "p2_dev_contrast_pairs.jsonl"
    write_jsonl(pair_path, output_rows)
    manifest = {
        "method": "bge_cross_label_quantile_band_then_farthest_first_pair_centers",
        "input": str(input_path),
        "input_sha256": input_hash,
        "holdout_used": False,
        "model": args.model_path,
        "source_counts": {
            "total": len(rows),
            "positive": int(np.sum(labels == 1)),
            "negative": int(np.sum(labels == 0)),
        },
        "unique_boundary_candidates": len(all_pairs),
        "similarity_band": {
            "lower_quantile": args.similarity_lower_quantile,
            "upper_quantile": args.similarity_upper_quantile,
            "lower_cosine": round(similarity_lower, 6),
            "upper_cosine": round(similarity_upper, 6),
            "candidate_count": len(band_pairs),
        },
        "selected_pairs": len(output_rows),
        "pair_path": str(pair_path),
        "embedding_path": str(embedding_path),
        "max_query_chars": args.max_query_chars,
    }
    with (out_dir / "contrast_pair_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
