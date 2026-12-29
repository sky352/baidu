#!/usr/bin/env python3
"""Select new-label training examples by their influence on an isolated internal dev set."""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np

try:
    from .finance_p1_common import read_jsonl, sample_label, sample_query, stable_hash, write_jsonl
    from .select_finance_p1_coreset import encode_bge
except ImportError:
    from finance_p1_common import read_jsonl, sample_label, sample_query, stable_hash, write_jsonl
    from select_finance_p1_coreset import encode_bge


Record = Dict[str, Any]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--force-embeddings", action="store_true")
    return parser.parse_args()


def record_key(row: Record) -> str:
    meta = row.get("meta") or {}
    return "%s:%s" % (meta.get("mobile_md5", ""), meta.get("sequence_hash", ""))


def mobile(row: Record) -> str:
    return str((row.get("meta") or {}).get("mobile_md5") or "")


def sequence_hash(row: Record) -> str:
    return str((row.get("meta") or {}).get("sequence_hash") or "")


def build_candidate_pool(config: Mapping[str, Any]) -> Tuple[List[Record], Dict[str, int]]:
    p2_rows = read_jsonl(Path(str(config["train_p2"])))
    p1_rows = read_jsonl(Path(str(config["train_p1"])))
    dev_rows = read_jsonl(Path(str(config["dev_input"])))
    overlap_users = {mobile(row) for row in read_jsonl(Path(str(config["audit_user_overlap"])))}
    overlap_sequences = {
        sequence_hash(row) for row in read_jsonl(Path(str(config["audit_sequence_overlap"])))
    }

    merged: Dict[str, Record] = {}
    for row in p2_rows + p1_rows:
        key = mobile(row)
        if key and key not in merged:
            merged[key] = row

    eligible = [
        row
        for row in merged.values()
        if mobile(row) not in overlap_users and sequence_hash(row) not in overlap_sequences
    ]
    groups: Dict[str, List[Record]] = defaultdict(list)
    for row in eligible:
        groups[sequence_hash(row)].append(row)

    canonical: List[Record] = []
    conflict_rows = 0
    duplicate_rows = 0
    for rows in groups.values():
        ordered = sorted(rows, key=mobile)
        if len({sample_label(row) for row in ordered}) > 1:
            conflict_rows += len(ordered)
            continue
        canonical.append(ordered[0])
        duplicate_rows += len(ordered) - 1

    dev_keys = {record_key(row) for row in dev_rows}
    candidates = [row for row in canonical if record_key(row) not in dev_keys]
    candidates.sort(key=record_key)
    return candidates, {
        "p2_master": len(p2_rows),
        "p1_master": len(p1_rows),
        "merged_users": len(merged),
        "excluded_v1_user_overlap": len(overlap_users),
        "excluded_v1_sequence_overlap": len(overlap_sequences),
        "excluded_conflict_rows": conflict_rows,
        "excluded_duplicate_rows": duplicate_rows,
        "canonical_before_dev_exclusion": len(canonical),
        "excluded_internal_dev": len(dev_keys),
        "candidate_pool": len(candidates),
    }


def load_or_encode(
    rows: Sequence[Record], config: Mapping[str, Any], output_dir: Path, force: bool
) -> np.ndarray:
    array_path = output_dir / "candidate_and_dev_bge.float16.npy"
    manifest_path = output_dir / "candidate_and_dev_bge_manifest.json"
    keys = [record_key(row) for row in rows]
    if array_path.exists() and manifest_path.exists() and not force:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            manifest.get("record_keys") == keys
            and manifest.get("model") == config["embedding_model"]
        ):
            cached = np.load(array_path).astype(np.float32)
            if cached.shape[0] == len(rows):
                cached /= np.maximum(np.linalg.norm(cached, axis=1, keepdims=True), 1e-12)
                return cached

    embeddings = encode_bge(
        [sample_query(row) for row in rows],
        str(config["embedding_model"]),
        str(config.get("device", "cuda:0")),
        int(config.get("embedding_batch_size", 128)),
        int(config.get("embedding_max_length", 512)),
    )
    np.save(array_path, embeddings.astype(np.float16))
    manifest_path.write_text(
        json.dumps(
            {
                "model": config["embedding_model"],
                "pooling": "cls",
                "normalized": True,
                "shape": list(embeddings.shape),
                "record_keys": keys,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return embeddings


def diagonal_influence_scores(
    train_x: np.ndarray,
    train_y: np.ndarray,
    dev_x: np.ndarray,
    dev_y: np.ndarray,
    *,
    c_value: float,
    target_positive_rate: float,
    seed: int,
    max_iter: int,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Return class-targeted and global helpfulness using a diagonal Hessian approximation."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

    model = LogisticRegression(
        C=c_value,
        solver="lbfgs",
        max_iter=max_iter,
        random_state=seed,
    )
    model.fit(train_x, train_y)
    train_probability = model.predict_proba(train_x)[:, 1].astype(np.float64)
    dev_probability = model.predict_proba(dev_x)[:, 1].astype(np.float64)

    train_x64 = np.asarray(train_x, dtype=np.float64)
    dev_x64 = np.asarray(dev_x, dtype=np.float64)
    curvature = train_probability * (1.0 - train_probability)
    regularizer = 1.0 / max(c_value * len(train_x64), 1e-12)
    hessian_diag = np.mean(curvature[:, None] * np.square(train_x64), axis=0) + regularizer
    intercept_hessian = max(float(np.mean(curvature)), 1e-9)

    def mean_gradient(indices: np.ndarray, weights: np.ndarray | None = None) -> Tuple[np.ndarray, float]:
        residual = dev_probability[indices] - dev_y[indices]
        if weights is None:
            weights = np.full(len(indices), 1.0 / max(len(indices), 1), dtype=np.float64)
        else:
            weights = weights / np.maximum(weights.sum(), 1e-12)
        scaled = residual * weights
        return scaled @ dev_x64[indices], float(np.sum(scaled))

    positive_dev = np.flatnonzero(dev_y == 1)
    negative_dev = np.flatnonzero(dev_y == 0)
    if not len(positive_dev) or not len(negative_dev):
        raise ValueError("internal dev must contain both labels")
    positive_gradient, positive_intercept = mean_gradient(positive_dev)
    negative_gradient, negative_intercept = mean_gradient(negative_dev)
    global_gradient = (
        target_positive_rate * positive_gradient
        + (1.0 - target_positive_rate) * negative_gradient
    )
    global_intercept = (
        target_positive_rate * positive_intercept
        + (1.0 - target_positive_rate) * negative_intercept
    )

    residual = train_probability - train_y

    def helpfulness(gradient: np.ndarray, intercept: float) -> np.ndarray:
        inverse_hessian_gradient = gradient / np.maximum(hessian_diag, 1e-12)
        return residual * (
            train_x64 @ inverse_hessian_gradient + intercept / intercept_hessian
        )

    positive_helpfulness = helpfulness(positive_gradient, positive_intercept)
    negative_helpfulness = helpfulness(negative_gradient, negative_intercept)
    class_targeted = np.where(train_y == 1, positive_helpfulness, negative_helpfulness)
    global_scores = helpfulness(global_gradient, global_intercept)

    sample_weights = np.where(
        dev_y == 1,
        target_positive_rate / len(positive_dev),
        (1.0 - target_positive_rate) / len(negative_dev),
    )
    report = {
        "proxy": "BGE_embedding_logistic_regression",
        "influence": "first_order_upweighting_with_diagonal_train_hessian",
        "sign": "larger_helpfulness_means_upweighting_is_predicted_to_reduce_dev_loss",
        "target_positive_rate": target_positive_rate,
        "regularization_c": c_value,
        "iterations": int(model.n_iter_[0]),
        "train_average_precision": float(average_precision_score(train_y, train_probability)),
        "train_roc_auc": float(roc_auc_score(train_y, train_probability)),
        "dev_average_precision": float(average_precision_score(dev_y, dev_probability)),
        "dev_roc_auc": float(roc_auc_score(dev_y, dev_probability)),
        "dev_weighted_log_loss": float(
            log_loss(dev_y, dev_probability, sample_weight=sample_weights, labels=[0, 1])
        ),
        "dev_positive_probability_mean": float(np.mean(dev_probability[positive_dev])),
        "dev_negative_probability_mean": float(np.mean(dev_probability[negative_dev])),
    }
    return class_targeted.astype(np.float64), global_scores.astype(np.float64), report


def proportional_quotas(assignments: np.ndarray, total: int) -> Dict[int, int]:
    counts = Counter(int(value) for value in assignments.tolist())
    exact = {key: total * count / len(assignments) for key, count in counts.items()}
    quotas = {key: int(math.floor(value)) for key, value in exact.items()}
    while sum(quotas.values()) < total:
        key = max(counts, key=lambda value: (exact[value] - quotas[value], counts[value], -value))
        quotas[key] += 1
    return quotas


def select_diverse_helpful(
    embeddings: np.ndarray,
    labels: np.ndarray,
    scores: np.ndarray,
    targets: Mapping[int, int],
    clusters: Mapping[int, int],
    seed: int,
) -> Tuple[List[int], np.ndarray]:
    from sklearn.cluster import MiniBatchKMeans

    assignments = np.full(len(labels), -1, dtype=np.int64)
    selected: List[int] = []
    for label in (1, 0):
        indices = np.flatnonzero(labels == label)
        target = int(targets[label])
        if target > len(indices):
            raise ValueError(f"not enough label={label} candidates: {len(indices)} < {target}")
        cluster_count = min(int(clusters[label]), len(indices), target)
        model = MiniBatchKMeans(
            n_clusters=cluster_count,
            random_state=seed + label,
            batch_size=min(4096, max(256, cluster_count * 16)),
            n_init=5,
        )
        local_assignments = model.fit_predict(embeddings[indices])
        assignments[indices] = local_assignments
        quotas = proportional_quotas(local_assignments, target)
        for cluster, quota in sorted(quotas.items()):
            local = indices[local_assignments == cluster]
            ranked = sorted(local.tolist(), key=lambda idx: (-float(scores[idx]), int(idx)))
            selected.extend(ranked[:quota])
    return selected, assignments


def select_influence_filtered_mixture(
    labels: np.ndarray,
    targeted_scores: np.ndarray,
    global_scores: np.ndarray,
    keys: Sequence[str],
    targets: Mapping[int, int],
    *,
    harmful_fraction: float,
    helpful_fraction: float,
    seed: int,
) -> List[int]:
    """Filter locally harmful rows, then mix a small helpful tranche with broad random coverage."""
    if not 0.0 <= harmful_fraction < 1.0 or not 0.0 <= helpful_fraction <= 1.0:
        raise ValueError("selection fractions must be in range")
    selected: List[int] = []
    for label in (1, 0):
        indices = np.flatnonzero(labels == label).tolist()
        harmful_count = int(math.floor(len(indices) * harmful_fraction))
        harmful = set(
            sorted(indices, key=lambda idx: (float(global_scores[idx]), idx))[:harmful_count]
        )
        eligible = [idx for idx in indices if idx not in harmful]
        target = int(targets[label])
        if len(eligible) < target:
            raise ValueError(f"not enough label={label} rows after harmful filtering")
        helpful_count = int(round(target * helpful_fraction))
        helpful = sorted(
            eligible, key=lambda idx: (-float(targeted_scores[idx]), keys[idx])
        )[:helpful_count]
        helpful_set = set(helpful)
        coverage = sorted(
            (idx for idx in eligible if idx not in helpful_set),
            key=lambda idx: stable_hash(keys[idx], seed + label * 1009),
        )[: target - helpful_count]
        selected.extend(helpful + coverage)
    return selected


def attach_score(
    row: Record,
    *,
    targeted_score: float,
    global_score: float,
    cluster: int,
    selected: bool,
    rank: int,
) -> Record:
    item = copy.deepcopy(row)
    item.setdefault("meta", {})["internal_dev_influence"] = {
        "selected": selected,
        "class_targeted_helpfulness": round(float(targeted_score), 10),
        "global_helpfulness": round(float(global_score), 10),
        "embedding_cluster": int(cluster),
        "class_rank": int(rank),
    }
    return item


def score_summary(values: np.ndarray) -> Dict[str, float]:
    return {
        "min": float(np.min(values)),
        "p05": float(np.quantile(values, 0.05)),
        "median": float(np.median(values)),
        "p95": float(np.quantile(values, 0.95)),
        "max": float(np.max(values)),
        "mean": float(np.mean(values)),
    }


def evaluate_subset_proxy(
    train_x: np.ndarray,
    train_y: np.ndarray,
    dev_x: np.ndarray,
    dev_y: np.ndarray,
    *,
    target_positive_rate: float,
    c_value: float,
    seed: int,
    max_iter: int,
) -> Dict[str, float]:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

    model = LogisticRegression(
        C=c_value,
        solver="lbfgs",
        max_iter=max_iter,
        random_state=seed,
    )
    model.fit(train_x, train_y)
    probability = model.predict_proba(dev_x)[:, 1]
    positive_count = max(int(np.sum(dev_y == 1)), 1)
    negative_count = max(int(np.sum(dev_y == 0)), 1)
    weights = np.where(
        dev_y == 1,
        target_positive_rate / positive_count,
        (1.0 - target_positive_rate) / negative_count,
    )
    return {
        "dev_average_precision": float(average_precision_score(dev_y, probability)),
        "dev_roc_auc": float(roc_auc_score(dev_y, probability)),
        "dev_weighted_log_loss": float(
            log_loss(dev_y, probability, sample_weight=weights, labels=[0, 1])
        ),
        "dev_positive_probability_mean": float(np.mean(probability[dev_y == 1])),
        "dev_negative_probability_mean": float(np.mean(probability[dev_y == 0])),
        "iterations": int(model.n_iter_[0]),
    }


def main() -> int:
    args = parse_args()
    config_path = Path(args.config)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    output_dir = Path(str(config["output_dir"]))
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()

    candidates, pool_report = build_candidate_pool(config)
    dev = read_jsonl(Path(str(config["dev_input"])))
    if {record_key(row) for row in candidates} & {record_key(row) for row in dev}:
        raise ValueError("candidate pool overlaps internal dev")
    combined = candidates + dev
    embeddings = load_or_encode(combined, config, output_dir, args.force_embeddings)
    candidate_x = embeddings[: len(candidates)]
    dev_x = embeddings[len(candidates) :]
    candidate_y = np.asarray([sample_label(row) for row in candidates], dtype=np.int64)
    dev_y = np.asarray([sample_label(row) for row in dev], dtype=np.int64)
    natural_positive_rate = float(np.mean(candidate_y))
    target_positive_rate = float(config.get("target_positive_rate", natural_positive_rate))

    targeted_scores, global_scores, proxy_report = diagonal_influence_scores(
        candidate_x,
        candidate_y,
        dev_x,
        dev_y,
        c_value=float(config.get("logistic_c", 1.0)),
        target_positive_rate=target_positive_rate,
        seed=int(config.get("seed", 42)),
        max_iter=int(config.get("logistic_max_iter", 300)),
    )
    targets = {
        1: int(config.get("selected_positive", 1000)),
        0: int(config.get("selected_negative", 5000)),
    }
    clusters = {
        1: int(config.get("positive_clusters", 40)),
        0: int(config.get("negative_clusters", 100)),
    }
    concentrated_indices, assignments = select_diverse_helpful(
        candidate_x,
        candidate_y,
        targeted_scores,
        targets,
        clusters,
        int(config.get("seed", 42)),
    )
    candidate_keys = [record_key(row) for row in candidates]
    candidate_lookup = {key: idx for idx, key in enumerate(candidate_keys)}
    random_rows = read_jsonl(Path(str(config["random_baseline_input"])))
    random_indices = [candidate_lookup[record_key(row)] for row in random_rows]

    strategy_indices: Dict[str, List[int]] = {
        "concentrated_top_helpful_diverse": concentrated_indices,
    }
    for harmful_fraction in (0.01, 0.03, 0.05, 0.10):
        for helpful_fraction in (0.0, 0.05, 0.10, 0.20):
            name = "filter_h%02d_helpful%02d" % (
                round(harmful_fraction * 100),
                round(helpful_fraction * 100),
            )
            strategy_indices[name] = select_influence_filtered_mixture(
                candidate_y,
                targeted_scores,
                global_scores,
                candidate_keys,
                targets,
                harmful_fraction=harmful_fraction,
                helpful_fraction=helpful_fraction,
                seed=int(config.get("seed", 42)),
            )

    comparison: Dict[str, Dict[str, float]] = {
        "random_stratified_6000": evaluate_subset_proxy(
            candidate_x[random_indices],
            candidate_y[random_indices],
            dev_x,
            dev_y,
            target_positive_rate=target_positive_rate,
            c_value=float(config.get("logistic_c", 1.0)),
            seed=int(config.get("seed", 42)),
            max_iter=int(config.get("logistic_max_iter", 300)),
        )
    }
    for name, indices in strategy_indices.items():
        comparison[name] = evaluate_subset_proxy(
            candidate_x[indices],
            candidate_y[indices],
            dev_x,
            dev_y,
            target_positive_rate=target_positive_rate,
            c_value=float(config.get("logistic_c", 1.0)),
            seed=int(config.get("seed", 42)),
            max_iter=int(config.get("logistic_max_iter", 300)),
        )
    selected_strategy = max(
        strategy_indices,
        key=lambda name: (
            comparison[name]["dev_average_precision"],
            comparison[name]["dev_roc_auc"],
            -comparison[name]["dev_weighted_log_loss"],
            name,
        ),
    )
    selected_indices = strategy_indices[selected_strategy]
    selected_set = set(selected_indices)
    class_ranks = np.zeros(len(candidates), dtype=np.int64)
    for label in (1, 0):
        indices = np.flatnonzero(candidate_y == label)
        ranked = sorted(indices.tolist(), key=lambda idx: (-float(targeted_scores[idx]), idx))
        for rank, idx in enumerate(ranked, start=1):
            class_ranks[idx] = rank

    selected = [
        attach_score(
            candidates[idx],
            targeted_score=targeted_scores[idx],
            global_score=global_scores[idx],
            cluster=assignments[idx],
            selected=True,
            rank=class_ranks[idx],
        )
        for idx in selected_indices
    ]
    selected.sort(key=lambda row: stable_hash(record_key(row), int(config.get("seed", 42))))

    audit_per_class = int(config.get("audit_per_class", 250))
    helpful_audit: List[Record] = []
    least_helpful_audit: List[Record] = []
    global_harmful_audit: List[Record] = []
    for label in (1, 0):
        indices = np.flatnonzero(candidate_y == label).tolist()
        helpful = sorted(indices, key=lambda idx: (-float(targeted_scores[idx]), idx))[:audit_per_class]
        harmful = sorted(indices, key=lambda idx: (float(targeted_scores[idx]), idx))[:audit_per_class]
        for destination, chosen in ((helpful_audit, helpful), (least_helpful_audit, harmful)):
            destination.extend(
                attach_score(
                    candidates[idx],
                    targeted_score=targeted_scores[idx],
                    global_score=global_scores[idx],
                    cluster=assignments[idx],
                    selected=idx in selected_set,
                    rank=class_ranks[idx],
                )
                for idx in chosen
            )
        global_harmful = sorted(indices, key=lambda idx: (float(global_scores[idx]), idx))[
            :audit_per_class
        ]
        global_harmful_audit.extend(
            attach_score(
                candidates[idx],
                targeted_score=targeted_scores[idx],
                global_score=global_scores[idx],
                cluster=assignments[idx],
                selected=idx in selected_set,
                rank=class_ranks[idx],
            )
            for idx in global_harmful
        )

    paths = {
        "candidate_pool": output_dir / "new_label_candidate_pool.jsonl",
        "selected": output_dir / "new_label_internal_dev_influence_selected_6000.jsonl",
        "helpful_audit": output_dir / "audit_most_helpful_500.jsonl",
        "least_helpful_audit": output_dir / "audit_least_class_helpful_500.jsonl",
        "global_harmful_audit": output_dir / "audit_most_global_harmful_500.jsonl",
    }
    write_jsonl(paths["candidate_pool"], candidates)
    write_jsonl(paths["selected"], selected)
    write_jsonl(paths["helpful_audit"], helpful_audit)
    write_jsonl(paths["least_helpful_audit"], least_helpful_audit)
    write_jsonl(paths["global_harmful_audit"], global_harmful_audit)

    manifest = {
        "method": "internal_dev_diagonal_influence_plus_label_stratified_embedding_diversity",
        "selection_target": "reproduce_new_label_map_train_business_labels",
        "v1_label_usage": "none; only prior overlap-audit identities/hashes are excluded",
        "config_path": str(config_path.resolve()),
        "config": config,
        "pool": pool_report,
        "counts": {
            "candidate_labels": dict(Counter(str(value) for value in candidate_y.tolist())),
            "dev_labels": dict(Counter(str(value) for value in dev_y.tolist())),
            "selected_labels": dict(Counter(str(sample_label(row)) for row in selected)),
        },
        "proxy_and_influence": proxy_report,
        "selected_strategy": selected_strategy,
        "same_proxy_subset_comparison": comparison,
        "score_distribution": {
            str(label): score_summary(targeted_scores[candidate_y == label]) for label in (1, 0)
        },
        "global_score_distribution": score_summary(global_scores),
        "outputs": {name: str(path.resolve()) for name, path in paths.items()},
        "elapsed_seconds": round(time.time() - started, 3),
    }
    (output_dir / "selection_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
