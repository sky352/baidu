#!/usr/bin/env python
"""Agent-directed, label-grounded diagnosis for prompt search.

The program deliberately does not decide *which* semantic error to optimize.
It exposes an inventory of automatically discovered error cohorts and generic
retrieval tools.  The LLM selects cohorts, asks for contrasts, states a
hypothesis, and receives evidence before a rule rewrite is attempted.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import math
import re
from typing import Any, Dict, List, Sequence, Tuple

from agent_loop.ace_prompt_experiment import generate_json, make_sample_id
from prompt_optimizer import normalize_text

Record = Dict[str, Any]
_CJK_RE = re.compile(r"[\u4e00-\u9fff]+")
_WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{1,}")


def _error_type(row: Record) -> str:
    gold = normalize_text(row.get("gold", row.get("gold_l1")))
    pred = normalize_text(row.get("pred", row.get("prediction_l1")))
    if gold == "0" and pred == "1":
        return "FP"
    if gold == "1" and pred == "0":
        return "FN"
    return "correct"


def embedding_key(row: Record) -> str:
    """Stable key for a labelled query, independent of the current prediction."""
    raw = "%s\t%s" % (
        normalize_text(row.get("gold", row.get("gold_l1"))),
        normalize_text(row.get("query")),
    )
    return hashlib.md5(raw.encode("utf-8")).hexdigest()


def _content(query: Any) -> str:
    """Strip generic sequence metadata without using task-specific vocabulary."""
    values = []
    for line in normalize_text(query).splitlines():
        values.append(line.rsplit("：", 1)[-1].strip())
    return " ".join(values)


def _terms(query: Any) -> List[str]:
    """Generic CJK/word fragments used only to name and retrieve cohorts."""
    text = _content(query).lower()
    values: List[str] = []
    for block in _CJK_RE.findall(text):
        # Character bigrams work without a domain tokenizer.
        values.extend(block[index:index + 2] for index in range(max(0, len(block) - 1)))
        if 2 <= len(block) <= 12:
            values.append(block)
    values.extend(_WORD_RE.findall(text))
    return sorted(set(value for value in values if len(value) >= 2))


def _structure(query: Any) -> str:
    lines = [line for line in normalize_text(query).splitlines() if line.strip()]
    count = len(lines)
    unique = len({_content(line) for line in lines})
    duplicate_ratio = 0.0 if not count else 1.0 - unique / count
    event_bin = "events_%s" % ("1" if count <= 1 else "2_4" if count <= 4 else "5_10" if count <= 10 else "11_plus")
    repeat_bin = "repeat_%s" % ("low" if duplicate_ratio < 0.2 else "medium" if duplicate_ratio < 0.55 else "high")
    return "%s|%s" % (event_bin, repeat_bin)


def _compact(row: Record, split: str, cluster_id: str = "") -> Record:
    return {
        "sample_id": make_sample_id(row),
        "query": normalize_text(row.get("query"))[:1800],
        "gold": normalize_text(row.get("gold", row.get("gold_l1"))),
        "pred": normalize_text(row.get("pred", row.get("prediction_l1"))),
        "error_type": _error_type(row),
        "feedback_split": split,
        "cluster_id": cluster_id,
    }


def _top_terms(rows: Sequence[Record], global_df: Counter[str], limit: int = 3) -> List[str]:
    local_df: Counter[str] = Counter()
    for row in rows:
        local_df.update(_terms(row.get("query")))
    scored = []
    total = max(1, len(rows))
    for term, count in local_df.items():
        # Cohort terms must recur locally but be relatively discriminative globally.
        score = (count / total) * math.log((1 + sum(global_df.values())) / (1 + global_df[term]))
        if count >= 2:
            scored.append((score, count, term))
    return [term for _, _, term in sorted(scored, reverse=True)[:limit]]


def _cosine_kmeans(matrix: Any, cluster_count: int, max_iter: int = 30) -> Any:
    """Small deterministic KMeans implementation for normalized embedding rows."""
    import numpy as np

    initial = np.linspace(0, len(matrix) - 1, num=cluster_count, dtype=int)
    centers = matrix[initial].copy()
    labels = np.full(len(matrix), -1, dtype=int)
    for _ in range(max_iter):
        scores = matrix @ centers.T
        updated = scores.argmax(axis=1)
        if np.array_equal(updated, labels):
            break
        labels = updated
        for index in range(cluster_count):
            members = matrix[labels == index]
            if len(members):
                center = members.mean(axis=0)
                centers[index] = center / max(float(np.linalg.norm(center)), 1e-12)
    return labels


def build_error_inventory(
    source_badcases: Sequence[Record],
    dev_badcases: Sequence[Record],
    source_results: Sequence[Record] = (),
    dev_results: Sequence[Record] = (),
    max_clusters: int = 18,
    representatives_per_cluster: int = 3,
    embedding_vectors: Dict[str, Any] | None = None,
) -> Record:
    """Create generic, reproducible error cohorts and preserve all labeled rows.

    Cohorts are discovered from repeated text fragments.  Rows not sharing a
    fragment remain in structure-only cohorts, ensuring no error disappears.
    """
    errors: List[Tuple[Record, str]] = []
    seen = set()
    for split, rows in (("source/P1-opt", source_badcases), ("dev/P1-validation", dev_badcases)):
        for row in rows:
            sid = make_sample_id(row)
            if sid in seen or _error_type(row) == "correct":
                continue
            seen.add(sid)
            errors.append((dict(row), split))
    all_rows: List[Tuple[Record, str]] = []
    seen_all = set()
    for split, rows in (("source/P1-opt", source_results), ("dev/P1-validation", dev_results)):
        for row in rows:
            sid = make_sample_id(row)
            if sid in seen_all:
                continue
            seen_all.add(sid)
            all_rows.append((dict(row), split))
    # run_eval results are supplied for dev; source error-only fallback is valid.
    if not all_rows:
        all_rows = list(errors)

    global_df: Counter[str] = Counter()
    for row, _ in errors:
        global_df.update(_terms(row.get("query")))
    min_count = 2 if len(errors) < 40 else 3
    groups: List[Tuple[str, List[Tuple[Record, str]]]] = []
    semantic_count = sum(
        embedding_key(row) in (embedding_vectors or {}) for row, _ in errors
    )
    clustering_method = "text_fragment_and_shape"
    clustering_fallback_reason = ""
    if semantic_count >= min(12, len(errors)):
        try:
            import numpy as np

            usable = [
                (row, split, embedding_vectors[embedding_key(row)])
                for row, split in errors
                if embedding_key(row) in embedding_vectors
            ]
            matrix = np.asarray([value for _, _, value in usable], dtype="float32")
            matrix /= np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)
            cluster_count = min(max_clusters, max(2, int(round(math.sqrt(len(usable) / 2)))))
            cluster_count = min(cluster_count, len(usable))
            labels = _cosine_kmeans(matrix, cluster_count)
            raw_groups: Dict[int, List[Tuple[Record, str]]] = defaultdict(list)
            for (row, split, _), label in zip(usable, labels):
                raw_groups[int(label)].append((row, split))
            # Stable IDs are ordered by data-derived descriptors, not size.
            described = []
            for values in raw_groups.values():
                terms = _top_terms([row for row, _ in values], global_df)
                descriptor = "|".join(terms) or min(_structure(row.get("query")) for row, _ in values)
                described.append((descriptor, values))
            groups = [("semantic:%s" % descriptor, values) for descriptor, values in sorted(described)]
            clustering_method = "bge_semantic_kmeans"
        except Exception as exc:
            groups = []
            clustering_fallback_reason = "%s: %s" % (type(exc).__name__, str(exc)[:180])
    if not groups:
        candidate_terms = [
            term for term, count in global_df.items()
            if count >= min_count and len(term) >= 2
        ]
        candidate_terms.sort(key=lambda term: (-global_df[term], term))
        assigned: set[str] = set()
        for term in candidate_terms:
            group = [(row, split) for row, split in errors if term in _terms(row.get("query")) and make_sample_id(row) not in assigned]
            if len(group) < min_count:
                continue
            groups.append(("term:%s" % term, group))
            assigned.update(make_sample_id(row) for row, _ in group)
            if len(groups) >= max_clusters:
                break
        remaining = [(row, split) for row, split in errors if make_sample_id(row) not in assigned]
        for signature in sorted({_structure(row.get("query")) for row, _ in remaining}):
            group = [(row, split) for row, split in remaining if _structure(row.get("query")) == signature]
            if group:
                groups.append(("shape:%s" % signature, group))
    if not groups and errors:
        groups = [("all_errors", errors)]

    clusters = []
    cluster_rows: Dict[str, List[Record]] = {}
    for index, (signature, group) in enumerate(groups, 1):
        cluster_id = "C%02d" % index
        compact_rows = [_compact(row, split, cluster_id) for row, split in group]
        cluster_rows[cluster_id] = compact_rows
        split_counts = Counter(item["feedback_split"] for item in compact_rows)
        type_counts = Counter(item["error_type"] for item in compact_rows)
        clusters.append({
            "cluster_id": cluster_id,
            "automatic_signature": signature,
            "action_key": signature,
            "count": len(compact_rows),
            "error_counts": dict(sorted(type_counts.items())),
            "split_counts": dict(sorted(split_counts.items())),
            "top_fragments": _top_terms([row for row, _ in group], global_df),
            "representative_sample_ids": [item["sample_id"] for item in compact_rows[:representatives_per_cluster]],
            "structure_counts": dict(Counter(_structure(row.get("query")) for row, _ in group)),
        })
    return {
        "inventory_version": "autonomous_diagnostic_v1",
        "clustering_method": clustering_method,
        "clustering_fallback_reason": clustering_fallback_reason,
        "error_count": len(errors),
        "cluster_count": len(clusters),
        "clusters": clusters,
        "cluster_rows": cluster_rows,
        "all_rows": [_compact(row, split) for row, split in all_rows],
    }


def planner_payload(
    inventory: Record,
    excluded_cluster_ids: Sequence[str] = (),
    action_memory: Dict[str, Record] | None = None,
    action_exploration: float = 0.08,
) -> Record:
    """Expose summaries only; full query text is released after the agent acts."""
    excluded = set(excluded_cluster_ids)
    clusters = [dict(row) for row in inventory["clusters"] if row["cluster_id"] not in excluded]
    # Once every cohort has been inspected, re-opening one is preferable to an
    # empty diagnosis. This is a search policy, not a semantic decision.
    if not clusters:
        clusters = [dict(row) for row in inventory["clusters"]]
        excluded = set()
    memory = action_memory or {}
    total_visits = sum(int(value.get("visits", 0)) for value in memory.values())
    for row in clusters:
        stats = memory.get(row["action_key"], {})
        visits = int(stats.get("visits", 0))
        mean_gain = float(stats.get("total_gain", 0.0)) / visits if visits else 0.0
        evidence_quality = float(stats.get("evidence_quality", 0.0)) / visits if visits else 0.0
        exploration = action_exploration * math.sqrt(math.log(total_visits + 2.0) / (visits + 1.0))
        row["diagnostic_action_statistics"] = {
            "visits": visits,
            "mean_dev_reward_gain": round(mean_gain, 6),
            "mean_evidence_quality": round(evidence_quality, 6),
            "ucb_value": round(mean_gain + evidence_quality * 0.02 + exploration, 6),
        }
    return {
        "error_count": inventory["error_count"],
        "cluster_count": inventory["cluster_count"],
        "clusters": clusters,
        "excluded_cluster_ids": sorted(excluded),
        "available_contrast_modes": [
            "same_cluster_opposite_gold",
            "same_cluster_correct",
            "similar_text_opposite_gold",
            "similar_text_correct",
        ],
    }


def plan_autonomous_diagnosis(
    llm: Any,
    rules_text: str,
    metrics: Record,
    inventory: Record,
    experience: Sequence[Record],
    task_definition: str = "",
    excluded_cluster_ids: Sequence[str] = (),
    action_memory: Dict[str, Record] | None = None,
    required_error_types: Sequence[str] = (),
) -> Record:
    required_types = sorted({normalize_text(value).upper() for value in required_error_types})
    available_types = sorted(
        {
            error_type
            for row in inventory.get("clusters", [])
            for error_type in row.get("error_counts", {})
            if error_type in {"FP", "FN"}
        }
    )
    payload = {
        "task_definition": task_definition,
        "metrics": metrics,
        "current_rules": rules_text,
        "error_inventory": planner_payload(
            inventory, excluded_cluster_ids, action_memory=action_memory
        ),
        "prior_hypothesis_outcomes": list(experience)[-8:],
        "required_error_types": [
            value for value in required_types if value in available_types
        ],
    }
    prompt = """
你是诊断规划 Agent。程序只给出自动生成的错误簇摘要，尚未给出完整样本。
先选择最值得验证的错误簇，并提出一个可证伪的规则缺陷假设；再请求通用的对照证据。
diagnostic_action_statistics 是过去相似诊断动作的收益、证据质量和 UCB 不确定性；不能只因簇样本数大而选择，必须在已验证收益与尚未探索的簇之间权衡。
required_error_types 非空时，selected_cluster_ids 必须覆盖其中每一种在库存中存在的错误类型：FN 用于研究漏判正类如何变为 TP，FP 用于研究误报负类如何变为 TN。不要只研究其中一种方向。
不得改写规则，不得自行扩展 task_definition 的标签语义，也不得使用输入外的业务先验。
selected_cluster_ids 必须来自 error_inventory.clusters，最多 3 个；不得选择 excluded_cluster_ids；contrast_mode 必须来自 available_contrast_modes。

只输出 JSON object：
{"hypothesis":"可证伪的一句话假设","selected_cluster_ids":["C01"],
 "contrast_mode":"same_cluster_opposite_gold","expected_effect":"预计影响 precision/recall 的方向",
 "why_this_action":"为什么先检查这些簇"}
JSON 外不得输出文字。

输入：
%s
""".strip() % json.dumps(payload, ensure_ascii=False)
    return generate_json(llm, prompt, max_tokens=1200, temperature=0.1)


def _similarity(left: Record, right: Record) -> float:
    a, b = set(_terms(left.get("query"))), set(_terms(right.get("query")))
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def execute_diagnostic_plan(
    inventory: Record,
    plan: Record,
    examples_per_cluster: int = 6,
    contrasts_per_error: int = 1,
    allowed_cluster_ids: Sequence[str] = (),
    required_error_types: Sequence[str] = (),
) -> Record:
    valid_clusters = {item["cluster_id"] for item in inventory["clusters"]}
    allowed = set(allowed_cluster_ids) if allowed_cluster_ids else valid_clusters
    selected = []
    for value in plan.get("selected_cluster_ids", []):
        value = normalize_text(value)
        if value in valid_clusters and value in allowed and value not in selected:
            selected.append(value)
    if not selected and inventory["clusters"]:
        # Deterministic safe fallback: largest cluster, not a hardcoded error type.
        available = [row for row in inventory["clusters"] if row["cluster_id"] in allowed]
        if not available:
            available = list(inventory["clusters"])
        selected = [max(available, key=lambda row: row["count"])["cluster_id"]]
    required_types = [
        normalize_text(value).upper()
        for value in required_error_types
        if normalize_text(value).upper() in {"FP", "FN"}
    ]
    # A malformed or overly narrow planner response must not silently turn a
    # two-direction experiment back into one-sided FP-only optimization.
    selected_types = {
        error_type
        for cluster_id in selected
        for row in inventory["clusters"]
        if row["cluster_id"] == cluster_id
        for error_type in row.get("error_counts", {})
    }
    for error_type in required_types:
        if error_type in selected_types:
            continue
        candidates = [
            row
            for row in inventory["clusters"]
            if row["cluster_id"] in allowed
            and int(row.get("error_counts", {}).get(error_type, 0)) > 0
            and row["cluster_id"] not in selected
        ]
        if not candidates:
            continue
        chosen = max(
            candidates,
            key=lambda row: (int(row.get("error_counts", {}).get(error_type, 0)), row["count"], row["cluster_id"]),
        )
        if len(selected) >= 3:
            selected.pop()
        selected.append(chosen["cluster_id"])
        selected_types.update(chosen.get("error_counts", {}).keys())
    selected = selected[:3]
    mode = normalize_text(plan.get("contrast_mode"))
    allowed = {"same_cluster_opposite_gold", "same_cluster_correct", "similar_text_opposite_gold", "similar_text_correct"}
    if mode not in allowed:
        mode = "same_cluster_opposite_gold"
    evidence: List[Record] = []
    contrasts: List[Record] = []
    used = set()
    rows_by_id = {row["sample_id"]: row for row in inventory["all_rows"]}
    for cluster_id in selected:
        errors = inventory["cluster_rows"].get(cluster_id, [])[:examples_per_cluster]
        for error in errors:
            if error["sample_id"] not in used:
                evidence.append(error)
                used.add(error["sample_id"])
            candidates = []
            for candidate in inventory["all_rows"]:
                if candidate["sample_id"] == error["sample_id"]:
                    continue
                same_cluster = candidate["sample_id"] in {row["sample_id"] for row in inventory["cluster_rows"].get(cluster_id, [])}
                opposite_gold = candidate["gold"] != error["gold"]
                correct = candidate["error_type"] == "correct"
                if mode == "same_cluster_opposite_gold" and not (same_cluster and opposite_gold):
                    continue
                if mode == "same_cluster_correct" and not (same_cluster and correct):
                    continue
                if mode == "similar_text_opposite_gold" and not opposite_gold:
                    continue
                if mode == "similar_text_correct" and not correct:
                    continue
                candidates.append(candidate)
            for candidate in sorted(candidates, key=lambda row: (-_similarity(error, row), row["sample_id"]))[:contrasts_per_error]:
                contrasts.append({"error_sample_id": error["sample_id"], "contrast": candidate, "similarity": round(_similarity(error, candidate), 4)})
    return {
        "plan": plan,
        "executed_cluster_ids": selected,
        "executed_action_keys": [
            row["action_key"]
            for row in inventory["clusters"]
            if row["cluster_id"] in selected
        ],
        "executed_contrast_mode": mode,
        "evidence": evidence,
        "contrasts": contrasts,
        "evidence_count": len(evidence),
        "contrast_count": len(contrasts),
        "inventory_rows_available": len(rows_by_id),
        "required_error_types": required_types,
    }


def verify_diagnostic_hypothesis(
    llm: Any,
    rules_text: str,
    diagnostic: Record,
    task_definition: str = "",
) -> Record:
    payload = {"task_definition": task_definition, "current_rules": rules_text, "diagnostic": diagnostic}
    prompt = """
你是证据审查 Agent。审查 diagnosis plan 的假设是否被带真实标签的错误样本和对照样本支持。
不得改写规则，不得扩展标签语义。若证据不足或正负对照相互矛盾，必须拒绝该假设。
只输出 JSON object：
{"supported":true,"diagnosis":"经证据审查后的根因","lessons":["可泛化且有证据支持的边界"],
 "limitations":["证据不足或风险"],"evidence_ids":["sample_id"]}
JSON 外不得输出文字。

输入：
%s
""".strip() % json.dumps(payload, ensure_ascii=False)
    result = generate_json(llm, prompt, max_tokens=1600, temperature=0.1)
    result["supported"] = bool(result.get("supported"))
    return result


def diagnostic_feedback_manifest(diagnostic: Record, verification: Record) -> Record:
    return {
        "mode": "autonomous_diagnostic",
        "plan": diagnostic["plan"],
        "executed_cluster_ids": diagnostic["executed_cluster_ids"],
        "executed_action_keys": diagnostic["executed_action_keys"],
        "executed_contrast_mode": diagnostic["executed_contrast_mode"],
        "evidence_count": diagnostic["evidence_count"],
        "contrast_count": diagnostic["contrast_count"],
        "verification": verification,
        "evidence_sample_ids": [row["sample_id"] for row in diagnostic["evidence"]],
        "contrast_sample_ids": [row["contrast"]["sample_id"] for row in diagnostic["contrasts"]],
    }
