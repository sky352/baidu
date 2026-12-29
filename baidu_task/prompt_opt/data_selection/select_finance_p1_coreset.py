#!/usr/bin/env python3
"""Select a clean, diverse temporal P1 coreset with local BGE embeddings."""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np

try:
    from .finance_p1_common import (
        normalize_query,
        read_jsonl,
        sample_label,
        sample_query,
        stable_hash,
        write_jsonl,
    )
except ImportError:
    from finance_p1_common import (
        normalize_query,
        read_jsonl,
        sample_label,
        sample_query,
        stable_hash,
        write_jsonl,
    )


Record = Dict[str, Any]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default=str(Path(__file__).with_name("configs") / "finance_p1_selection.json"),
    )
    parser.add_argument("--force-embeddings", action="store_true")
    return parser.parse_args()


def record_key(record: Record) -> str:
    meta = record.get("meta") or {}
    return f"{meta.get('mobile_md5', '')}:{meta.get('sequence_hash', '')}"


def ensure_sequence_hash(record: Record) -> str:
    meta = record.setdefault("meta", {})
    value = str(meta.get("sequence_hash") or "")
    if not value:
        value = stable_hash(normalize_query(sample_query(record)), seed=0)
        meta["sequence_hash"] = value
    return value


def deduplicate_records(
    records: Sequence[Record], seed: int
) -> Tuple[List[Record], List[Record], List[Record]]:
    groups: Dict[str, List[Record]] = defaultdict(list)
    for record in records:
        groups[ensure_sequence_hash(record)].append(record)

    canonical: List[Record] = []
    duplicates: List[Record] = []
    conflicts: List[Record] = []
    for sequence_hash, rows in groups.items():
        labels = {sample_label(row) for row in rows}
        ordered = sorted(
            rows,
            key=lambda row: stable_hash(str((row.get("meta") or {}).get("mobile_md5", "")), seed),
        )
        if len(labels) > 1:
            for row in ordered:
                item = copy.deepcopy(row)
                item.setdefault("meta", {})["audit_reason"] = "exact_sequence_label_conflict"
                item["meta"]["conflict_group_size"] = len(rows)
                item["meta"]["conflict_labels"] = sorted(labels)
                conflicts.append(item)
            continue
        canonical.append(ordered[0])
        for row in ordered[1:]:
            item = copy.deepcopy(row)
            item.setdefault("meta", {})["audit_reason"] = "same_label_exact_duplicate"
            item["meta"]["canonical_mobile_md5"] = str(
                (ordered[0].get("meta") or {}).get("mobile_md5", "")
            )
            item["meta"]["duplicate_group_size"] = len(rows)
            item["meta"]["sequence_hash"] = sequence_hash
            duplicates.append(item)
    canonical.sort(key=lambda row: record_key(row))
    return canonical, duplicates, conflicts


def stratified_user_split(
    records: Sequence[Record], dev_ratio: float, seed: int
) -> Tuple[List[Record], List[Record]]:
    by_label: Dict[int, List[Record]] = defaultdict(list)
    for record in records:
        by_label[sample_label(record)].append(record)
    opt: List[Record] = []
    dev: List[Record] = []
    for label, rows in sorted(by_label.items()):
        ordered = sorted(
            rows,
            key=lambda row: stable_hash(str((row.get("meta") or {}).get("mobile_md5", "")), seed),
        )
        n_dev = int(round(len(ordered) * dev_ratio))
        if len(ordered) >= 4:
            n_dev = min(max(n_dev, 1), len(ordered) - 1)
        dev.extend(ordered[:n_dev])
        opt.extend(ordered[n_dev:])
    opt.sort(key=record_key)
    dev.sort(key=record_key)
    return opt, dev


def proxy_label_scores(
    records: Sequence[Record], folds: int, max_features: int, seed: int
) -> np.ndarray:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold

    texts = [sample_query(record) for record in records]
    labels = np.asarray([sample_label(record) for record in records], dtype=np.int64)
    label_counts = Counter(labels.tolist())
    usable_folds = min(folds, min(label_counts.values()))
    if usable_folds < 2:
        raise ValueError(f"not enough examples for proxy cross-validation: {label_counts}")

    vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=(2, 5),
        min_df=2,
        max_features=max_features,
        sublinear_tf=True,
        dtype=np.float32,
    )
    matrix = vectorizer.fit_transform(texts)
    probabilities = np.zeros(len(records), dtype=np.float32)
    splitter = StratifiedKFold(n_splits=usable_folds, shuffle=True, random_state=seed)
    for fold, (train_idx, valid_idx) in enumerate(splitter.split(matrix, labels), start=1):
        model = LogisticRegression(
            class_weight="balanced",
            solver="liblinear",
            max_iter=500,
            random_state=seed + fold,
        )
        model.fit(matrix[train_idx], labels[train_idx])
        probabilities[valid_idx] = model.predict_proba(matrix[valid_idx])[:, 1]
        print(f"[selector] proxy fold {fold}/{usable_folds} complete", flush=True)
    return probabilities


def mark_proxy_suspects(
    records: Sequence[Record], positive_probabilities: np.ndarray, fraction: float
) -> Tuple[List[Record], List[Record]]:
    if len(records) != len(positive_probabilities):
        raise ValueError("proxy probability count does not match records")
    consistency = np.asarray(
        [prob if sample_label(row) == 1 else 1.0 - prob for row, prob in zip(records, positive_probabilities)],
        dtype=np.float32,
    )
    suspect_indices = set()
    for label in (0, 1):
        indices = [idx for idx, row in enumerate(records) if sample_label(row) == label]
        n_suspect = int(math.floor(len(indices) * fraction))
        if n_suspect <= 0:
            continue
        ranked = sorted(indices, key=lambda idx: (float(consistency[idx]), record_key(records[idx])))
        suspect_indices.update(ranked[:n_suspect])

    clean: List[Record] = []
    suspects: List[Record] = []
    for idx, row in enumerate(records):
        item = copy.deepcopy(row)
        meta = item.setdefault("meta", {})
        meta["proxy_positive_probability"] = round(float(positive_probabilities[idx]), 6)
        meta["label_consistency_score"] = round(float(consistency[idx]), 6)
        meta["proxy_label_suspect"] = idx in suspect_indices
        if idx in suspect_indices:
            meta["audit_reason"] = "low_out_of_fold_label_consistency"
            suspects.append(item)
        else:
            clean.append(item)
    return clean, suspects


def embedding_cache_paths(output_dir: Path) -> Tuple[Path, Path]:
    return output_dir / "bge_embeddings.float16.npy", output_dir / "bge_embedding_manifest.json"


def encode_bge(
    texts: Sequence[str],
    model_path: str,
    device: str,
    batch_size: int,
    max_length: int,
) -> np.ndarray:
    import torch
    import torch.nn.functional as functional
    from transformers import AutoModel, AutoTokenizer

    resolved_device = device
    if device == "auto":
        resolved_device = "cuda" if torch.cuda.is_available() else "cpu"
    if resolved_device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested for BGE embeddings but is unavailable")

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModel.from_pretrained(model_path, local_files_only=True)
    model.eval()
    model.to(resolved_device)
    if resolved_device.startswith("cuda"):
        model.half()

    chunks: List[np.ndarray] = []
    for start in range(0, len(texts), batch_size):
        batch = list(texts[start : start + batch_size])
        tokens = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        tokens = {key: value.to(resolved_device) for key, value in tokens.items()}
        with torch.no_grad():
            outputs = model(**tokens)
            vectors = functional.normalize(outputs.last_hidden_state[:, 0], p=2, dim=1)
        chunks.append(vectors.float().cpu().numpy())
        completed = min(start + len(batch), len(texts))
        progress_interval = max(batch_size, (1024 // batch_size) * batch_size)
        if completed == len(texts) or completed % progress_interval == 0:
            print(f"[selector] BGE embedded {completed}/{len(texts)}", flush=True)
    return np.concatenate(chunks, axis=0) if chunks else np.empty((0, 1024), dtype=np.float32)


def load_or_create_embeddings(
    records: Sequence[Record], config: Mapping[str, Any], output_dir: Path, force: bool
) -> np.ndarray:
    embedding_path, manifest_path = embedding_cache_paths(output_dir)
    keys = [record_key(row) for row in records]
    if not force and embedding_path.exists() and manifest_path.exists():
        with manifest_path.open("r", encoding="utf-8") as handle:
            manifest = json.load(handle)
        if manifest.get("record_keys") == keys and manifest.get("model") == config["embedding_model"]:
            embeddings = np.load(embedding_path).astype(np.float32)
            if embeddings.shape[0] == len(records):
                norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
                return embeddings / np.maximum(norms, 1e-12)

    embeddings = encode_bge(
        [sample_query(row) for row in records],
        str(config["embedding_model"]),
        str(config.get("device", "auto")),
        int(config.get("embedding_batch_size", 64)),
        int(config.get("embedding_max_length", 512)),
    )
    np.save(embedding_path, embeddings.astype(np.float16))
    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "model": config["embedding_model"],
                "pooling": "cls",
                "normalized": True,
                "shape": list(embeddings.shape),
                "record_keys": keys,
            },
            handle,
            ensure_ascii=False,
            indent=2,
        )
    return embeddings


def cluster_assignments(
    embeddings: np.ndarray, n_clusters: int, seed: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    from sklearn.cluster import MiniBatchKMeans

    actual_clusters = max(1, min(n_clusters, len(embeddings)))
    model = MiniBatchKMeans(
        n_clusters=actual_clusters,
        random_state=seed,
        batch_size=min(max(256, actual_clusters * 8), 4096),
        n_init=10,
    )
    assignments = model.fit_predict(embeddings)
    centers = model.cluster_centers_.astype(np.float32)
    centers /= np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), 1e-12)
    center_similarity = np.sum(embeddings * centers[assignments], axis=1)
    return assignments, centers, center_similarity


def proportional_quotas(assignments: np.ndarray, total: int) -> Dict[int, int]:
    counts = Counter(int(value) for value in assignments.tolist())
    if total <= 0 or not counts:
        return {cluster: 0 for cluster in counts}
    exact = {cluster: total * count / len(assignments) for cluster, count in counts.items()}
    quotas = {cluster: int(math.floor(value)) for cluster, value in exact.items()}
    if total >= len(counts):
        for cluster in counts:
            quotas[cluster] = max(quotas[cluster], 1)
    while sum(quotas.values()) > total:
        candidates = [cluster for cluster, quota in quotas.items() if quota > 1]
        if not candidates:
            candidates = [cluster for cluster, quota in quotas.items() if quota > 0]
        cluster = min(candidates, key=lambda value: (exact[value] - quotas[value], counts[value]))
        quotas[cluster] -= 1
    while sum(quotas.values()) < total:
        cluster = max(
            counts,
            key=lambda value: (exact[value] - quotas[value], counts[value], -value),
        )
        quotas[cluster] += 1
    return quotas


def label_consistency(record: Record) -> float:
    return float((record.get("meta") or {}).get("label_consistency_score", 0.5))


def select_cluster_representatives(
    candidate_indices: Sequence[int],
    assignments: np.ndarray,
    center_similarity: np.ndarray,
    records: Sequence[Record],
    quota: int,
    excluded: set[int],
) -> List[int]:
    available = [idx for idx in candidate_indices if idx not in excluded]
    local_assignments = np.asarray([assignments[idx] for idx in available], dtype=np.int64)
    quotas = proportional_quotas(local_assignments, min(quota, len(available)))
    by_cluster: Dict[int, List[int]] = defaultdict(list)
    for idx in available:
        by_cluster[int(assignments[idx])].append(idx)
    selected: List[int] = []
    for cluster, rows in sorted(by_cluster.items()):
        rows.sort(
            key=lambda idx: (
                -(0.65 * label_consistency(records[idx]) + 0.35 * float(center_similarity[idx])),
                record_key(records[idx]),
            )
        )
        selected.extend(rows[: quotas.get(cluster, 0)])
    return selected[:quota]


def select_cross_label_boundaries(
    positive_indices: Sequence[int],
    negative_indices: Sequence[int],
    embeddings: np.ndarray,
    records: Sequence[Record],
    quota: int,
    excluded: set[int],
) -> Tuple[List[int], Dict[int, Tuple[int, float]]]:
    available_neg = [idx for idx in negative_indices if idx not in excluded]
    if not positive_indices or not available_neg or quota <= 0:
        return [], {}
    positive_matrix = embeddings[np.asarray(positive_indices)]
    negative_matrix = embeddings[np.asarray(available_neg)]
    similarities = positive_matrix @ negative_matrix.T
    per_positive = min(len(available_neg), max(20, int(math.ceil(quota / len(positive_indices))) + 20))
    top_local = np.argpartition(-similarities, kth=per_positive - 1, axis=1)[:, :per_positive]
    ranked_per_positive = [
        sorted(row.tolist(), key=lambda local_idx: -float(similarities[pos_idx, local_idx]))
        for pos_idx, row in enumerate(top_local)
    ]

    selected: List[int] = []
    pair_info: Dict[int, Tuple[int, float]] = {}
    used = set(excluded)
    rank = 0
    while len(selected) < quota and rank < per_positive:
        made_progress = False
        for pos_local, positive_idx in enumerate(positive_indices):
            if len(selected) >= quota:
                break
            for candidate_rank in range(rank, per_positive):
                neg_local = ranked_per_positive[pos_local][candidate_rank]
                negative_idx = available_neg[neg_local]
                if negative_idx in used:
                    continue
                used.add(negative_idx)
                selected.append(negative_idx)
                pair_info[negative_idx] = (
                    positive_idx,
                    float(similarities[pos_local, neg_local]),
                )
                made_progress = True
                break
        if not made_progress:
            break
        rank += 1
    return selected, pair_info


def strong_negative(record: Record) -> bool:
    meta = record.get("meta") or {}
    signals = meta.get("behavior_signals") or {}
    semantic_confuser = any(
        signals.get(name)
        for name in ("advisor_service", "education_service", "decision", "pain_urgency")
    )
    temporal_confuser = bool(meta.get("dense_burst") or meta.get("cross_day_persistence"))
    return semantic_confuser or temporal_confuser


def round_robin_by_field(
    candidate_indices: Iterable[int],
    records: Sequence[Record],
    quota: int,
    field: str,
) -> List[int]:
    buckets: Dict[str, List[int]] = defaultdict(list)
    for idx in candidate_indices:
        value = str((records[idx].get("meta") or {}).get(field, "unknown"))
        buckets[value].append(idx)
    for rows in buckets.values():
        rows.sort(key=lambda idx: (-label_consistency(records[idx]), record_key(records[idx])))
    selected: List[int] = []
    while len(selected) < quota and any(buckets.values()):
        for key in sorted(buckets):
            if buckets[key] and len(selected) < quota:
                selected.append(buckets[key].pop(0))
    return selected


def add_selection_metadata(
    record: Record,
    reason: str,
    cluster: int | None = None,
    pair: Tuple[Record, float] | None = None,
) -> Record:
    item = copy.deepcopy(record)
    selection = {"selected": True, "reason": reason}
    if cluster is not None:
        selection["embedding_cluster"] = int(cluster)
    if pair is not None:
        positive, similarity = pair
        selection["paired_positive_mobile_md5"] = str(
            (positive.get("meta") or {}).get("mobile_md5", "")
        )
        selection["boundary_cosine_similarity"] = round(float(similarity), 6)
    item.setdefault("meta", {})["selection"] = selection
    return item


def select_opt_coreset(
    records: Sequence[Record], embeddings: np.ndarray, config: Mapping[str, Any]
) -> Tuple[List[Record], Dict[str, Any]]:
    seed = int(config.get("seed", 42))
    positive_indices = [idx for idx, row in enumerate(records) if sample_label(row) == 1]
    negative_indices = [idx for idx, row in enumerate(records) if sample_label(row) == 0]
    negative_target = min(
        len(negative_indices),
        int(round(len(positive_indices) * float(config.get("negative_ratio", 5.0)))),
    )
    fractions = config["selection_fractions"]
    names = [
        "cluster_representative",
        "cross_label_boundary",
        "strong_signal_negative",
        "long_tail_coverage",
    ]
    fraction_sum = sum(float(fractions[name]) for name in names)
    if not math.isclose(fraction_sum, 1.0, abs_tol=1e-6):
        raise ValueError(f"selection fractions must sum to 1, got {fraction_sum}")
    quotas = {name: int(math.floor(negative_target * float(fractions[name]))) for name in names}
    quotas[names[0]] += negative_target - sum(quotas.values())

    neg_embeddings = embeddings[np.asarray(negative_indices)]
    local_assignments, _, local_center_similarity = cluster_assignments(
        neg_embeddings,
        int(config.get("negative_clusters", 80)),
        seed,
    )
    assignments = np.full(len(records), -1, dtype=np.int64)
    center_similarity = np.zeros(len(records), dtype=np.float32)
    for local_idx, global_idx in enumerate(negative_indices):
        assignments[global_idx] = local_assignments[local_idx]
        center_similarity[global_idx] = local_center_similarity[local_idx]

    selected_by_reason: Dict[str, List[int]] = {name: [] for name in names}
    selected_set: set[int] = set()
    pair_info: Dict[int, Tuple[int, float]] = {}

    representative = select_cluster_representatives(
        negative_indices,
        assignments,
        center_similarity,
        records,
        quotas["cluster_representative"],
        selected_set,
    )
    selected_by_reason["cluster_representative"] = representative
    selected_set.update(representative)

    boundary, pair_info = select_cross_label_boundaries(
        positive_indices,
        negative_indices,
        embeddings,
        records,
        quotas["cross_label_boundary"],
        selected_set,
    )
    selected_by_reason["cross_label_boundary"] = boundary
    selected_set.update(boundary)

    strong_candidates = [
        idx for idx in negative_indices if idx not in selected_set and strong_negative(records[idx])
    ]
    strong = round_robin_by_field(
        strong_candidates,
        records,
        quotas["strong_signal_negative"],
        "behavior_class",
    )
    selected_by_reason["strong_signal_negative"] = strong
    selected_set.update(strong)

    remaining = [idx for idx in negative_indices if idx not in selected_set]
    long_tail = round_robin_by_field(
        remaining,
        records,
        quotas["long_tail_coverage"],
        "behavior_class",
    )
    selected_by_reason["long_tail_coverage"] = long_tail
    selected_set.update(long_tail)

    if len(selected_set) < negative_target:
        fill = select_cluster_representatives(
            negative_indices,
            assignments,
            center_similarity,
            records,
            negative_target - len(selected_set),
            selected_set,
        )
        selected_by_reason["cluster_representative"].extend(fill)
        selected_set.update(fill)
    if len(selected_set) != negative_target:
        raise RuntimeError(f"selected {len(selected_set)} negatives, expected {negative_target}")

    output = [add_selection_metadata(records[idx], "all_clean_positive") for idx in positive_indices]
    for reason in names:
        for idx in selected_by_reason[reason]:
            pair = None
            if idx in pair_info:
                positive_idx, similarity = pair_info[idx]
                pair = (records[positive_idx], similarity)
            output.append(
                add_selection_metadata(
                    records[idx],
                    reason,
                    cluster=int(assignments[idx]),
                    pair=pair,
                )
            )
    output.sort(key=lambda row: stable_hash(record_key(row), seed))
    report = {
        "clean_opt_candidates": len(records),
        "selected_positive": len(positive_indices),
        "selected_negative": len(selected_set),
        "selected_total": len(output),
        "negative_ratio": len(selected_set) / max(len(positive_indices), 1),
        "negative_quotas_requested": quotas,
        "negative_counts_actual": {
            reason: len(indices) for reason, indices in selected_by_reason.items()
        },
        "selected_behavior_counts": dict(
            Counter(str((row.get("meta") or {}).get("behavior_class", "unknown")) for row in output)
        ),
    }
    return output, report


def build_fixed_dev(
    records: Sequence[Record], positive_rate: float, seed: int
) -> Tuple[List[Record], Dict[str, int]]:
    positives = [copy.deepcopy(row) for row in records if sample_label(row) == 1]
    negatives = [copy.deepcopy(row) for row in records if sample_label(row) == 0]
    target_negative = min(
        len(negatives),
        int(round(len(positives) * (1.0 - positive_rate) / max(positive_rate, 1e-9))),
    )
    negatives.sort(key=lambda row: stable_hash(record_key(row), seed + 1009))
    selected = positives + negatives[:target_negative]
    selected.sort(key=lambda row: stable_hash(record_key(row), seed + 2017))
    for row in selected:
        row.setdefault("meta", {})["selection"] = {
            "selected": True,
            "reason": "fixed_dev_natural_prior",
        }
    return selected, {
        "positive": len(positives),
        "negative": target_negative,
        "total": len(selected),
    }


def main() -> int:
    args = parse_args()
    with Path(args.config).open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()

    master = read_jsonl(Path(config["master_input"]))
    canonical, duplicates, conflicts = deduplicate_records(master, int(config.get("seed", 42)))
    opt_pool, dev_pool = stratified_user_split(
        canonical,
        float(config.get("dev_ratio", 0.2)),
        int(config.get("seed", 42)),
    )
    print(
        f"[selector] master={len(master)} canonical={len(canonical)} opt={len(opt_pool)} "
        f"dev={len(dev_pool)} conflicts={len(conflicts)} duplicates={len(duplicates)}",
        flush=True,
    )

    probabilities = proxy_label_scores(
        opt_pool,
        int(config.get("proxy_folds", 5)),
        int(config.get("proxy_max_features", 120000)),
        int(config.get("seed", 42)),
    )
    clean_opt, proxy_suspects = mark_proxy_suspects(
        opt_pool,
        probabilities,
        float(config.get("proxy_suspect_fraction", 0.05)),
    )

    # Dev and audit-only records never participate in coreset selection.
    embedding_records = sorted(clean_opt, key=record_key)
    embeddings = load_or_create_embeddings(
        embedding_records,
        config,
        output_dir,
        force=args.force_embeddings,
    )
    embedding_lookup = {record_key(row): idx for idx, row in enumerate(embedding_records)}
    clean_embeddings = embeddings[
        np.asarray([embedding_lookup[record_key(row)] for row in clean_opt], dtype=np.int64)
    ]
    selected_opt, selection_report = select_opt_coreset(clean_opt, clean_embeddings, config)
    fixed_dev, dev_counts = build_fixed_dev(
        dev_pool,
        float(config.get("dev_positive_rate", 0.107)),
        int(config.get("seed", 42)),
    )

    paths = {
        "opt": output_dir / "p1_opt_selected.jsonl",
        "dev": output_dir / "p1_dev_fixed.jsonl",
        "exact_conflicts": output_dir / "audit_exact_label_conflicts.jsonl",
        "duplicates": output_dir / "audit_same_label_duplicates.jsonl",
        "proxy_suspects": output_dir / "audit_proxy_label_suspects.jsonl",
    }
    write_jsonl(paths["opt"], selected_opt)
    write_jsonl(paths["dev"], fixed_dev)
    write_jsonl(paths["exact_conflicts"], conflicts)
    write_jsonl(paths["duplicates"], duplicates)
    write_jsonl(paths["proxy_suspects"], proxy_suspects)

    manifest = {
        "method": "cleanlab_inspired_proxy_audit_plus_ipomp_stage1",
        "config": config,
        "outputs": {name: str(path) for name, path in paths.items()},
        "counts": {
            "master": len(master),
            "canonical_after_exact_dedup": len(canonical),
            "same_label_duplicates": len(duplicates),
            "exact_label_conflicts": len(conflicts),
            "opt_before_proxy_audit": len(opt_pool),
            "proxy_label_suspects": len(proxy_suspects),
            "clean_opt_candidates": len(clean_opt),
            "dev_pool_before_sampling": len(dev_pool),
            "fixed_dev": dev_counts,
        },
        "selection": selection_report,
        "label_counts": {
            "opt": dict(Counter(str(sample_label(row)) for row in selected_opt)),
            "dev": dict(Counter(str(sample_label(row)) for row in fixed_dev)),
        },
        "elapsed_seconds": round(time.time() - started, 3),
        "notes": [
            "P2 text and labels were not used for selection.",
            "Exact normalized query sequences with conflicting labels are excluded from prompt optimization.",
            "Proxy suspects are audit candidates, not asserted label errors.",
            "The fixed dev set is split by user before proxy scoring and coreset selection.",
            "Strong-signal negatives include both conversion-like language and deceptively strong temporal activity.",
        ],
    }
    manifest_path = output_dir / "p1_selection_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
