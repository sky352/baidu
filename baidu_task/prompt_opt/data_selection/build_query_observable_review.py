#!/usr/bin/env python3
"""Build a human-review set of query-observable positives and hard negatives."""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

# vLLM 0.8.5 can miss CUDA in this environment when NumPy loads first.
_EARLY_VLLM_LLM = None
if __name__ == "__main__" and "--phase" in sys.argv:
    _phase_index = sys.argv.index("--phase") + 1
    if _phase_index < len(sys.argv) and sys.argv[_phase_index] in {"judge", "all"}:
        from vllm import LLM as _EARLY_VLLM_LLM

import numpy as np

PROMPT_OPT_DIR = Path(__file__).resolve().parents[1]
if str(PROMPT_OPT_DIR) not in sys.path:
    sys.path.insert(0, str(PROMPT_OPT_DIR))

from prompt_optimizer import parse_model_json, safe_generate_batch  # noqa: E402

try:
    from .finance_p1_common import read_jsonl, sample_label, sample_query, stable_hash, write_jsonl
except ImportError:
    from finance_p1_common import read_jsonl, sample_label, sample_query, stable_hash, write_jsonl


Record = Dict[str, Any]
NUMERIC_DOMAIN_FEATURES = (
    "query_count",
    "repeat_ratio",
    "observation_span_hours",
    "active_days",
    "session_count_30m",
    "max_events_in_30m",
    "dense_burst",
    "cross_day_persistence",
    "day0_query_ratio",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--phase", choices=("prepare", "judge", "export", "all"), default="all"
    )
    return parser.parse_args()


def read_json(path: Path) -> Record:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def record_key(row: Record) -> str:
    meta = row.get("meta") or {}
    return f"{meta.get('mobile_md5', '')}:{meta.get('sequence_hash', '')}"


def numeric_features(rows: Sequence[Record]) -> np.ndarray:
    matrix = np.zeros((len(rows), len(NUMERIC_DOMAIN_FEATURES)), dtype=np.float64)
    for row_index, row in enumerate(rows):
        meta = row.get("meta") or {}
        for feature_index, name in enumerate(NUMERIC_DOMAIN_FEATURES):
            value = meta.get(name, 0)
            if isinstance(value, bool):
                matrix[row_index, feature_index] = float(value)
            else:
                try:
                    numeric = float(value or 0)
                except (TypeError, ValueError):
                    numeric = 0.0
                if name in {"query_count", "observation_span_hours", "active_days", "session_count_30m", "max_events_in_30m"}:
                    numeric = math.log1p(max(numeric, 0.0))
                matrix[row_index, feature_index] = numeric
    return matrix


def load_candidate_embeddings(config: Mapping[str, Any], rows: Sequence[Record]) -> np.ndarray:
    manifest = read_json(Path(str(config["embedding_manifest"])))
    cached = np.load(Path(str(config["embedding_cache"])), mmap_mode="r")
    manifest_keys = manifest.get("record_keys") or []
    keys = [record_key(row) for row in rows]
    if manifest_keys[: len(rows)] != keys:
        raise ValueError("candidate rows do not align with the BGE embedding cache")
    embeddings = np.asarray(cached[: len(rows)], dtype=np.float32)
    embeddings /= np.maximum(np.linalg.norm(embeddings, axis=1, keepdims=True), 1e-12)
    return embeddings


def proxy_positive_probabilities(
    embeddings: np.ndarray, labels: np.ndarray, seed: int
) -> np.ndarray:
    from sklearn.linear_model import SGDClassifier

    model = SGDClassifier(
        loss="log_loss",
        penalty="l2",
        alpha=1e-4,
        class_weight="balanced",
        max_iter=1000,
        tol=1e-4,
        random_state=seed,
        average=True,
    )
    model.fit(embeddings, labels)
    return model.predict_proba(embeddings)[:, 1].astype(np.float64)


def target_domain_probabilities(
    candidate_rows: Sequence[Record], target_rows: Sequence[Record], seed: int
) -> np.ndarray:
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    candidate_x = numeric_features(candidate_rows)
    target_x = numeric_features(target_rows)
    train_x = np.concatenate([candidate_x, target_x], axis=0)
    train_y = np.concatenate(
        [np.zeros(len(candidate_x), dtype=np.int64), np.ones(len(target_x), dtype=np.int64)]
    )
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            class_weight="balanced",
            max_iter=500,
            random_state=seed,
        ),
    )
    model.fit(train_x, train_y)
    return model.predict_proba(candidate_x)[:, 1].astype(np.float64)


def deterministic_top_indices(
    rows: Sequence[Record], labels: np.ndarray, scores: np.ndarray, label: int, count: int
) -> List[int]:
    indices = np.flatnonzero(labels == label).tolist()
    return sorted(indices, key=lambda index: (-float(scores[index]), record_key(rows[index])))[:count]


def attach_prepare_metadata(
    row: Record,
    *,
    embedding_index: int,
    proxy_probability: float,
    domain_probability: float,
    preselection_score: float,
    group: str,
) -> Record:
    item = copy.deepcopy(row)
    item.setdefault("meta", {})["query_observable_review"] = {
        "candidate_group": group,
        "embedding_index": embedding_index,
        "proxy_positive_probability": round(float(proxy_probability), 6),
        "unlabeled_v1_domain_probability": round(float(domain_probability), 6),
        "preselection_score": round(float(preselection_score), 6),
    }
    return item


def prepare_candidates(config: Mapping[str, Any], output_dir: Path) -> Record:
    started = time.time()
    candidates = read_jsonl(Path(str(config["candidate_pool"])))
    target_rows = read_jsonl(Path(str(config["unlabeled_target_input"])))
    embeddings = load_candidate_embeddings(config, candidates)
    labels = np.asarray([sample_label(row) for row in candidates], dtype=np.int64)
    seed = int(config.get("seed", 42))

    proxy_probability = proxy_positive_probabilities(embeddings, labels, seed)
    domain_probability = target_domain_probabilities(candidates, target_rows, seed)
    positive_scores = 0.75 * proxy_probability + 0.25 * domain_probability
    negative_scores = 0.60 * proxy_probability + 0.40 * domain_probability

    positive_indices = deterministic_top_indices(
        candidates,
        labels,
        positive_scores,
        1,
        int(config.get("positive_judge_pool", 900)),
    )
    negative_indices = deterministic_top_indices(
        candidates,
        labels,
        negative_scores,
        0,
        int(config.get("hard_negative_judge_pool", 1800)),
    )
    prepared: List[Record] = []
    for group, indices, scores in (
        ("query_observable_positive", positive_indices, positive_scores),
        ("stable_fp_hard_negative", negative_indices, negative_scores),
    ):
        prepared.extend(
            attach_prepare_metadata(
                candidates[index],
                embedding_index=index,
                proxy_probability=proxy_probability[index],
                domain_probability=domain_probability[index],
                preselection_score=scores[index],
                group=group,
            )
            for index in indices
        )

    prepared.sort(
        key=lambda row: stable_hash(record_key(row), seed)
    )
    prepared_path = output_dir / "judge_candidates.jsonl"
    write_jsonl(prepared_path, prepared)
    manifest = {
        "phase": "prepare",
        "method": "BGE_query_label_proxy_plus_unlabeled_target_temporal_domain_match",
        "target_label_usage": "none; target labels are never read",
        "counts": {
            "candidate_pool": dict(Counter(str(value) for value in labels.tolist())),
            "target_unlabeled_rows": len(target_rows),
            "judge_candidates": dict(Counter(str(sample_label(row)) for row in prepared)),
        },
        "score_formula": {
            "positive": "0.75*query_label_proxy + 0.25*unlabeled_v1_domain_probability",
            "hard_negative": "0.60*query_label_proxy + 0.40*unlabeled_v1_domain_probability",
        },
        "domain_features": list(NUMERIC_DOMAIN_FEATURES),
        "output": str(prepared_path.resolve()),
        "elapsed_seconds": round(time.time() - started, 3),
    }
    write_json(output_dir / "prepare_manifest.json", manifest)
    return manifest


def numbered_query(row: Record) -> str:
    lines = [line.strip() for line in sample_query(row).splitlines() if line.strip()]
    return "\n".join(f"[{index}] {line}" for index, line in enumerate(lines, start=1))


def annotator_query_sequence(row: Record) -> str:
    queries: List[str] = []
    for line in sample_query(row).splitlines():
        line = line.strip()
        if not line:
            continue
        match = re.search(r"近7天同词\d+次：(.*)$", line)
        query = match.group(1).strip() if match else line
        queries.append(query)
    width = max(2, len(str(len(queries))))
    return "\n".join(
        f"{index:0{width}d}. {query}" for index, query in enumerate(queries, start=1)
    )


def build_judge_prompt(row: Record, current_rules: str) -> str:
    return f"""你是证券业务训练数据审计员。业务标签和样本来源对你隐藏；只能根据用户Query序列判断。

目标：判断Query本身是否足以支持“该用户具有较高的股票投顾或投教业务转化可能”。普通证券浏览、频繁查行情、自主研究个股、重复粘贴或一次性交易问题本身不等于正类。必须寻找从自主研究转向外部建议、选股/决策依赖、系统投教学習或持续痛点求助的可观察证据。不要使用固定关键词命中，结合完整序列语义判断。

同时按照当前Prompt规则给出一次预测，用于发现它的稳定误报：
--- 当前Prompt规则 ---
{current_rules}
--- 规则结束 ---

Query事件（按时间从早到晚）：
{numbered_query(row)}

只输出一个JSON对象：
{{
  "current_prompt_prediction": 0或1,
  "observable_support": 0或1,
  "support_strength": 0到3的整数,
  "evidence_event_ids": [最关键的事件编号，最多3个],
  "without_evidence_prediction": 删除上述关键事件后剩余序列应判0或1,
  "density_only": true或false,
  "self_directed_only": true或false,
  "confidence": 0到1的小数,
  "reason": "不超过60字的依据"
}}
"""


def normalize_binary(value: Any) -> int | None:
    if isinstance(value, bool):
        return int(value)
    text = str(value).strip().lower()
    if text in {"0", "false"}:
        return 0
    if text in {"1", "true"}:
        return 1
    return None


def normalize_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"1", "true", "yes"}:
        return True
    if text in {"0", "false", "no", "", "none", "null"}:
        return False
    return False


def parse_judgment(raw: str) -> Record:
    parsed = parse_model_json(raw)
    if not isinstance(parsed, dict):
        return {"valid": False, "raw": raw}
    current = normalize_binary(parsed.get("current_prompt_prediction"))
    observable = normalize_binary(parsed.get("observable_support"))
    without = normalize_binary(parsed.get("without_evidence_prediction"))
    if current is None or observable is None or without is None:
        return {"valid": False, "raw": raw}
    try:
        strength = min(3, max(0, int(parsed.get("support_strength", 0))))
        confidence = min(1.0, max(0.0, float(parsed.get("confidence", 0))))
    except (TypeError, ValueError):
        return {"valid": False, "raw": raw}
    evidence: List[int] = []
    for value in parsed.get("evidence_event_ids") or []:
        try:
            event_id = int(value)
        except (TypeError, ValueError):
            continue
        if event_id > 0 and event_id not in evidence:
            evidence.append(event_id)
    return {
        "valid": True,
        "current_prompt_prediction": current,
        "observable_support": observable,
        "support_strength": strength,
        "evidence_event_ids": evidence[:3],
        "without_evidence_prediction": without,
        "density_only": normalize_bool(parsed.get("density_only", False)),
        "self_directed_only": normalize_bool(parsed.get("self_directed_only", False)),
        "confidence": confidence,
        "reason": str(parsed.get("reason") or "").strip()[:120],
        "raw": raw,
    }


def aggregate_judgments(judgments: Sequence[Record]) -> Record:
    valid = [item for item in judgments if item.get("valid")]
    denominator = max(len(valid), 1)
    evidence = sorted(
        {event_id for item in valid for event_id in item.get("evidence_event_ids", [])}
    )
    reasons = []
    for item in valid:
        reason = str(item.get("reason") or "")
        if reason and reason not in reasons:
            reasons.append(reason)
    return {
        "valid_votes": len(valid),
        "current_positive_votes": sum(item["current_prompt_prediction"] for item in valid),
        "observable_positive_votes": sum(item["observable_support"] for item in valid),
        "counterfactual_negative_votes": sum(
            1 - item["without_evidence_prediction"] for item in valid
        ),
        "density_only_votes": sum(bool(item["density_only"]) for item in valid),
        "self_directed_only_votes": sum(bool(item["self_directed_only"]) for item in valid),
        "mean_support_strength": round(
            sum(item["support_strength"] for item in valid) / denominator, 4
        ),
        "mean_confidence": round(sum(item["confidence"] for item in valid) / denominator, 4),
        "evidence_event_ids": evidence,
        "reasons": reasons,
    }


def review_score(row: Record, aggregate: Mapping[str, Any]) -> Tuple[float, bool]:
    review = (row.get("meta") or {}).get("query_observable_review") or {}
    valid = max(int(aggregate.get("valid_votes", 0)), 1)
    current_rate = float(aggregate.get("current_positive_votes", 0)) / valid
    observable_rate = float(aggregate.get("observable_positive_votes", 0)) / valid
    counterfactual_rate = float(aggregate.get("counterfactual_negative_votes", 0)) / valid
    density_rate = float(aggregate.get("density_only_votes", 0)) / valid
    self_directed_rate = float(aggregate.get("self_directed_only_votes", 0)) / valid
    confidence = float(aggregate.get("mean_confidence", 0))
    proxy = float(review.get("proxy_positive_probability", 0))
    domain = float(review.get("unlabeled_v1_domain_probability", 0))
    label = sample_label(row)
    if label == 1:
        score = (
            0.30 * observable_rate
            + 0.20 * current_rate
            + 0.20 * counterfactual_rate
            + 0.15 * confidence
            + 0.10 * proxy
            + 0.05 * domain
        )
        strict = (
            int(aggregate.get("valid_votes", 0)) >= 2
            and int(aggregate.get("observable_positive_votes", 0)) >= 2
            and int(aggregate.get("current_positive_votes", 0)) >= 2
            and int(aggregate.get("counterfactual_negative_votes", 0)) >= 2
            and int(aggregate.get("density_only_votes", 0)) <= 1
            and bool(aggregate.get("evidence_event_ids"))
        )
    else:
        query_count = max(float((row.get("meta") or {}).get("query_count", 0)), 0.0)
        frequency = min(query_count / 15.0, 1.0)
        score = (
            0.40 * current_rate
            + 0.15 * frequency
            + 0.10 * density_rate
            + 0.10 * self_directed_rate
            + 0.10 * confidence
            + 0.10 * proxy
            + 0.05 * domain
        )
        strict = (
            int(aggregate.get("valid_votes", 0)) >= 2
            and int(aggregate.get("current_positive_votes", 0)) >= 2
            and query_count >= 5
        )
    return float(score), strict


def proportional_quotas(assignments: np.ndarray, total: int) -> Dict[int, int]:
    counts = Counter(int(value) for value in assignments.tolist())
    exact = {key: total * count / len(assignments) for key, count in counts.items()}
    quotas = {key: int(math.floor(value)) for key, value in exact.items()}
    while sum(quotas.values()) < total:
        key = max(counts, key=lambda value: (exact[value] - quotas[value], counts[value], -value))
        quotas[key] += 1
    return quotas


def select_diverse_review_rows(
    rows: Sequence[Record], embeddings: np.ndarray, label: int, target: int, clusters: int, seed: int
) -> List[Record]:
    from sklearn.cluster import MiniBatchKMeans

    candidates = [row for row in rows if sample_label(row) == label]
    strict = [
        row for row in candidates
        if ((row.get("meta") or {}).get("query_observable_review") or {}).get("strict_eligible")
    ]
    fallback = [row for row in candidates if row not in strict]
    ranked = sorted(
        strict, key=lambda row: (-float(row["meta"]["query_observable_review"]["review_score"]), record_key(row))
    )
    if len(ranked) < target:
        ranked.extend(
            sorted(
                fallback,
                key=lambda row: (-float(row["meta"]["query_observable_review"]["review_score"]), record_key(row)),
            )[: target - len(ranked)]
        )
    if len(ranked) < target:
        raise ValueError(f"not enough judged label={label} rows: {len(ranked)} < {target}")

    indices = np.asarray(
        [int(row["meta"]["query_observable_review"]["embedding_index"]) for row in ranked],
        dtype=np.int64,
    )
    cluster_count = min(clusters, target, len(ranked))
    model = MiniBatchKMeans(
        n_clusters=cluster_count,
        random_state=seed + label,
        batch_size=min(2048, max(256, cluster_count * 16)),
        n_init=5,
    )
    assignments = model.fit_predict(embeddings[indices])
    quotas = proportional_quotas(assignments, target)
    selected: List[Record] = []
    selected_keys = set()
    for cluster, quota in sorted(quotas.items()):
        cluster_rows = [row for row, assignment in zip(ranked, assignments) if assignment == cluster]
        for row in cluster_rows[:quota]:
            selected.append(row)
            selected_keys.add(record_key(row))
    if len(selected) < target:
        for row in ranked:
            if record_key(row) in selected_keys:
                continue
            selected.append(row)
            selected_keys.add(record_key(row))
            if len(selected) == target:
                break
    return selected


def make_chat_prompts(llm: Any, rows: Sequence[Record], current_rules: str, votes: int) -> List[str]:
    tokenizer = llm.get_tokenizer()
    prompts: List[str] = []
    for row in rows:
        content = build_judge_prompt(row, current_rules)
        chat = tokenizer.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        prompts.extend([chat] * votes)
    return prompts


def export_csvs(rows: Sequence[Record], output_dir: Path, seed: int) -> Tuple[Path, Path]:
    ordered = sorted(rows, key=lambda row: stable_hash(record_key(row), seed + 991))
    annotator_path = output_dir / "annotator_review_800.csv"
    audit_path = output_dir / "selection_audit_800.csv"
    annotator_fields = [
        "样本编号",
        "样本类型",
        "Query数量",
        "Query序列（按时间从早到晚）",
        "原始业务标签",
        "大模型预测标签",
        "大模型正类票数（3次）",
        "Query是否支持正类（0/1）",
        "人工最终标签（0/1）",
        "人工置信度（高/中/低）",
        "人工备注",
    ]
    audit_fields = [
        "review_id",
        "sample_group",
        "query_timeline",
        "source_business_label",
        "strict_eligible",
        "selection_tier",
        "review_score",
        "current_positive_votes",
        "observable_positive_votes",
        "counterfactual_negative_votes",
        "density_only_votes",
        "self_directed_only_votes",
        "mean_confidence",
        "proxy_positive_probability",
        "unlabeled_v1_domain_probability",
        "evidence_event_ids",
        "model_reasons",
        "mobile_md5",
        "sequence_hash",
    ]
    with annotator_path.open("w", encoding="utf-8-sig", newline="") as handle, audit_path.open(
        "w", encoding="utf-8-sig", newline=""
    ) as audit_handle:
        writer = csv.DictWriter(handle, fieldnames=annotator_fields)
        audit_writer = csv.DictWriter(audit_handle, fieldnames=audit_fields)
        writer.writeheader()
        audit_writer.writeheader()
        for index, row in enumerate(ordered, start=1):
            meta = row.get("meta") or {}
            review = meta.get("query_observable_review") or {}
            aggregate = review.get("judge_aggregate") or {}
            group = (
                "Query可观察正例待确认"
                if sample_label(row) == 1
                else "高频证券困难负例待确认"
            )
            common = {
                "review_id": f"QOR-{index:04d}",
                "sample_group": group,
                "query_timeline": sample_query(row),
                "source_business_label": sample_label(row),
            }
            writer.writerow(
                {
                    "样本编号": common["review_id"],
                    "样本类型": group,
                    "Query数量": int(meta.get("query_count", 0)),
                    "Query序列（按时间从早到晚）": annotator_query_sequence(row),
                    "原始业务标签": common["source_business_label"],
                    "大模型预测标签": int(
                        int(aggregate.get("current_positive_votes", 0)) >= 2
                    ),
                    "大模型正类票数（3次）": aggregate.get("current_positive_votes", ""),
                    "Query是否支持正类（0/1）": "",
                    "人工最终标签（0/1）": "",
                    "人工置信度（高/中/低）": "",
                    "人工备注": "",
                }
            )
            audit_writer.writerow(
                {
                    **common,
                    "strict_eligible": review.get("strict_eligible"),
                    "selection_tier": review.get("selection_tier"),
                    "review_score": review.get("review_score"),
                    "current_positive_votes": aggregate.get("current_positive_votes"),
                    "observable_positive_votes": aggregate.get("observable_positive_votes"),
                    "counterfactual_negative_votes": aggregate.get("counterfactual_negative_votes"),
                    "density_only_votes": aggregate.get("density_only_votes"),
                    "self_directed_only_votes": aggregate.get("self_directed_only_votes"),
                    "mean_confidence": aggregate.get("mean_confidence"),
                    "proxy_positive_probability": review.get("proxy_positive_probability"),
                    "unlabeled_v1_domain_probability": review.get("unlabeled_v1_domain_probability"),
                    "evidence_event_ids": json.dumps(aggregate.get("evidence_event_ids", []), ensure_ascii=False),
                    "model_reasons": " | ".join(aggregate.get("reasons", [])),
                    "mobile_md5": meta.get("mobile_md5", ""),
                    "sequence_hash": meta.get("sequence_hash", ""),
                }
            )
    return annotator_path, audit_path


def judge_and_export(config: Mapping[str, Any], output_dir: Path) -> Record:
    LLM = _EARLY_VLLM_LLM
    if LLM is None:
        from vllm import LLM

    started = time.time()
    rows = read_jsonl(output_dir / "judge_candidates.jsonl")
    candidates = read_jsonl(Path(str(config["candidate_pool"])))
    embeddings = load_candidate_embeddings(config, candidates)
    current_rules = Path(str(config["current_rules"])).read_text(encoding="utf-8").strip()
    votes = int(config.get("judge_votes", 3))
    llm = LLM(
        model=str(config["judge_model"]),
        trust_remote_code=True,
        dtype="bfloat16",
        gpu_memory_utilization=float(config.get("gpu_memory_utilization", 0.90)),
        tensor_parallel_size=int(config.get("tensor_parallel_size", 2)),
        enable_prefix_caching=True,
        max_model_len=int(config.get("max_model_len", 4096)),
        enforce_eager=bool(config.get("enforce_eager", True)),
        max_num_seqs=int(config.get("batch_size", 256)),
    )
    prompts = make_chat_prompts(llm, rows, current_rules, votes)
    raw_outputs = safe_generate_batch(
        llm=llm,
        prompts=prompts,
        init_max_tokens=int(config.get("judge_max_tokens", 220)),
        temperature=float(config.get("judge_temperature", 0.2)),
        top_p=float(config.get("judge_top_p", 0.9)),
        max_limit=int(config.get("judge_max_tokens", 220)) * 2,
    )
    judged: List[Record] = []
    for row_index, row in enumerate(rows):
        vote_outputs = raw_outputs[row_index * votes : (row_index + 1) * votes]
        judgments = [parse_judgment(raw) for raw in vote_outputs]
        aggregate = aggregate_judgments(judgments)
        score, strict = review_score(row, aggregate)
        item = copy.deepcopy(row)
        review = item.setdefault("meta", {}).setdefault("query_observable_review", {})
        review["judge_aggregate"] = aggregate
        review["review_score"] = round(score, 6)
        review["strict_eligible"] = strict
        review["selection_tier"] = "strict" if strict else "fallback_candidate"
        review["judgments"] = judgments
        judged.append(item)
    write_jsonl(output_dir / "judged_candidates.jsonl", judged)

    seed = int(config.get("seed", 42))
    positive = select_diverse_review_rows(
        judged,
        embeddings,
        label=1,
        target=int(config.get("final_positive", 300)),
        clusters=int(config.get("final_positive_clusters", 40)),
        seed=seed,
    )
    negative = select_diverse_review_rows(
        judged,
        embeddings,
        label=0,
        target=int(config.get("final_hard_negative", 500)),
        clusters=int(config.get("final_negative_clusters", 60)),
        seed=seed,
    )
    selected = positive + negative
    selected_keys = {record_key(row) for row in selected}
    for row in selected:
        review = row["meta"]["query_observable_review"]
        review["selection_tier"] = "strict" if review["strict_eligible"] else "fallback"
    write_jsonl(output_dir / "selected_review_800.jsonl", selected)
    annotator_path, audit_path = export_csvs(selected, output_dir, seed)

    manifest = {
        "phase": "judge_and_export",
        "method": "three_query_only_qwen_judgments_plus_counterfactual_and_embedding_diversity",
        "business_label_visibility_to_judge": "hidden",
        "v1_label_usage": "none; only unlabeled temporal input features are used in preparation",
        "counts": {
            "judged": dict(Counter(str(sample_label(row)) for row in judged)),
            "strict_eligible": dict(
                Counter(
                    str(sample_label(row))
                    for row in judged
                    if row["meta"]["query_observable_review"]["strict_eligible"]
                )
            ),
            "selected": dict(Counter(str(sample_label(row)) for row in selected)),
            "selected_strict": dict(
                Counter(
                    str(sample_label(row))
                    for row in selected
                    if row["meta"]["query_observable_review"]["strict_eligible"]
                )
            ),
            "selected_fallback": dict(
                Counter(
                    str(sample_label(row))
                    for row in selected
                    if not row["meta"]["query_observable_review"]["strict_eligible"]
                )
            ),
            "unique_selected_keys": len(selected_keys),
        },
        "judge": {
            "model": config["judge_model"],
            "votes": votes,
            "temperature": config.get("judge_temperature", 0.2),
            "current_rules": str(Path(str(config["current_rules"])).resolve()),
        },
        "outputs": {
            "annotator_csv": str(annotator_path.resolve()),
            "selection_audit_csv": str(audit_path.resolve()),
            "selected_jsonl": str((output_dir / "selected_review_800.jsonl").resolve()),
            "judged_candidates": str((output_dir / "judged_candidates.jsonl").resolve()),
        },
        "elapsed_seconds": round(time.time() - started, 3),
    }
    write_json(output_dir / "selection_manifest.json", manifest)
    return manifest


def export_existing_judgments(config: Mapping[str, Any], output_dir: Path) -> Record:
    started = time.time()
    judged = read_jsonl(output_dir / "judged_candidates.jsonl")
    for row in judged:
        review = row.setdefault("meta", {}).setdefault("query_observable_review", {})
        score, strict = review_score(row, review.get("judge_aggregate") or {})
        review["review_score"] = round(score, 6)
        review["strict_eligible"] = strict
        review["selection_tier"] = "strict" if strict else "fallback_candidate"
    write_jsonl(output_dir / "judged_candidates.jsonl", judged)

    candidates = read_jsonl(Path(str(config["candidate_pool"])))
    embeddings = load_candidate_embeddings(config, candidates)
    seed = int(config.get("seed", 42))
    positive = select_diverse_review_rows(
        judged,
        embeddings,
        label=1,
        target=int(config.get("final_positive", 300)),
        clusters=int(config.get("final_positive_clusters", 40)),
        seed=seed,
    )
    negative = select_diverse_review_rows(
        judged,
        embeddings,
        label=0,
        target=int(config.get("final_hard_negative", 500)),
        clusters=int(config.get("final_negative_clusters", 60)),
        seed=seed,
    )
    selected = positive + negative
    selected_keys = {record_key(row) for row in selected}
    for row in selected:
        review = row["meta"]["query_observable_review"]
        review["selection_tier"] = "strict" if review["strict_eligible"] else "fallback"
    write_jsonl(output_dir / "selected_review_800.jsonl", selected)
    annotator_path, audit_path = export_csvs(selected, output_dir, seed)

    manifest_path = output_dir / "selection_manifest.json"
    manifest = read_json(manifest_path) if manifest_path.exists() else {}
    manifest.update(
        {
            "phase": "export_existing_judgments",
            "method": "three_query_only_qwen_judgments_plus_counterfactual_and_embedding_diversity",
            "positive_strict_definition": (
                "source_label=1 and >=2/3 observable/current/counterfactual support with evidence"
            ),
            "hard_negative_strict_definition": (
                "source_label=0 and current Prompt predicts 1 in >=2/3 votes and query_count>=5"
            ),
            "counts": {
                "judged": dict(Counter(str(sample_label(row)) for row in judged)),
                "strict_eligible": dict(
                    Counter(
                        str(sample_label(row))
                        for row in judged
                        if row["meta"]["query_observable_review"]["strict_eligible"]
                    )
                ),
                "selected": dict(Counter(str(sample_label(row)) for row in selected)),
                "selected_strict": dict(
                    Counter(
                        str(sample_label(row))
                        for row in selected
                        if row["meta"]["query_observable_review"]["strict_eligible"]
                    )
                ),
                "selected_fallback": dict(
                    Counter(
                        str(sample_label(row))
                        for row in selected
                        if not row["meta"]["query_observable_review"]["strict_eligible"]
                    )
                ),
                "unique_selected_keys": len(selected_keys),
            },
            "outputs": {
                "annotator_csv": str(annotator_path.resolve()),
                "selection_audit_csv": str(audit_path.resolve()),
                "selected_jsonl": str((output_dir / "selected_review_800.jsonl").resolve()),
                "judged_candidates": str((output_dir / "judged_candidates.jsonl").resolve()),
            },
            "export_elapsed_seconds": round(time.time() - started, 3),
        }
    )
    write_json(manifest_path, manifest)
    return manifest


def write_instructions(output_dir: Path) -> None:
    text = """# 人工复核说明

请主要阅读 `annotator_review_800.csv`，不要参考 `selection_audit_800.csv` 中的模型判断。

- `Query序列（按时间从早到晚）`：只保留原始 Query，并按真实发生顺序编号；编号越大，发生时间越晚。
- `原始业务标签`：P1 数据中的真实业务标签，只用于对照，不是模型生成标签。
- `大模型预测标签`：优化后 Prompt 的三次预测经过多数投票得到的标签。
- `大模型正类票数（3次）`：三次预测中判为正类的次数，用于区分 2:1 和 3:0。
- `Query是否支持正类（0/1）`：仅根据 Query 序列，正类业务标签是否有充分可观察依据，填写 0 或 1。
- `人工最终标签（0/1）`：人工建议用于 Prompt 优化的最终标签，填写 0 或 1。
- `人工置信度（高/中/低）`：填写高、中或低。
- `人工备注`：简要记录争议或疑似依赖 Query 外业务行为的原因。

判定重点：频繁查询证券、行情或个股研究本身不自动构成正类。正类应当能从序列中观察到外部建议/决策依赖、投教学习需求或持续痛点求助。若业务标签为 1 但 Query 无法支持，请将 `Query是否支持正类（0/1）` 填 0；不要为了匹配原标签强行解释。若业务标签为 0 但 Query 明确支持正类，也请如实将 `Query是否支持正类（0/1）` 和 `人工最终标签（0/1）` 填 1，这类标签冲突正是本批困难负例需要人工确认的重点。
"""
    (output_dir / "ANNOTATION_GUIDE.md").write_text(text, encoding="utf-8")


def main() -> int:
    args = parse_args()
    config = read_json(Path(args.config))
    output_dir = Path(str(config["output_dir"]))
    output_dir.mkdir(parents=True, exist_ok=True)
    write_instructions(output_dir)
    if args.phase in {"prepare", "all"}:
        print(json.dumps(prepare_candidates(config, output_dir), ensure_ascii=False, indent=2), flush=True)
    if args.phase in {"judge", "all"}:
        print(json.dumps(judge_and_export(config, output_dir), ensure_ascii=False, indent=2), flush=True)
    elif args.phase == "export":
        print(
            json.dumps(export_existing_judgments(config, output_dir), ensure_ascii=False, indent=2),
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
