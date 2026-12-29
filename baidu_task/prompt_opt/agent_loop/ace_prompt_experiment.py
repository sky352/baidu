#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""ACE-style free-form rule optimization with iterative dev feedback."""

import argparse
from collections import Counter
import hashlib
import json
import os
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

Record = Dict[str, Any]
SELECTION_PRECISION_WEIGHT: float | None = None
SELECTION_FP_PENALTY_ALPHA = 0.0
SELECTION_OBJECTIVE = "binary_f1"
PROMPT_OPT_DIR = Path(__file__).resolve().parents[1]
if str(PROMPT_OPT_DIR) not in sys.path:
    sys.path.insert(0, str(PROMPT_OPT_DIR))

from prompt_optimizer import (  # noqa: E402
    OptimizationConfig,
    PromptOptimizer,
    normalize_text,
    parse_model_json,
    rules_hash,
    safe_generate_batch,
)
from task_config import load_prompt_task  # noqa: E402

@dataclass
class RuleRewrite:
    action: str
    old_text: str
    new_text: str
    evidence_ids: List[str]
    rationale: str = ""


def make_sample_id(item: Record) -> str:
    raw = "\t".join(
        [
            normalize_text(item.get("gold", item.get("gold_l1", ""))),
            normalize_text(item.get("pred", item.get("prediction_l1", ""))),
            normalize_text(item.get("query", "")),
        ]
    )
    return hashlib.md5(raw.encode("utf-8")).hexdigest()[:12]


def nested_value(record: Any, dotted_path: str) -> Any:
    """Resolve a dotted object/list path used by task input configs."""
    value = record
    for part in dotted_path.split("."):
        if isinstance(value, dict):
            value = value.get(part)
        elif isinstance(value, list) and part.isdigit():
            index = int(part)
            value = value[index] if index < len(value) else None
        else:
            return None
    return value


def infer_shared_source_context(
    path: str,
    query_path: str,
    marker: str,
    min_coverage: float = 0.8,
    max_chars: int = 2400,
) -> Tuple[str, Record]:
    """Recover a stable task prefix that query transforms remove from P1 rows."""
    if not query_path:
        raise ValueError("source context induction requires a configured query_path")
    if not marker:
        raise ValueError("source context induction requires an after_marker transform")
    if not 0.0 < min_coverage <= 1.0:
        raise ValueError("source context minimum coverage must be in (0, 1]")

    prefixes: List[str] = []
    total = 0
    with open(path, "r", encoding="utf-8") as handle:
        if path.lower().endswith(".jsonl"):
            rows = (json.loads(line) for line in handle if line.strip())
        else:
            payload = json.load(handle)
            rows = payload if isinstance(payload, list) else [payload]
        for row in rows:
            total += 1
            raw_query = normalize_text(nested_value(row, query_path))
            if marker not in raw_query:
                continue
            prefix = normalize_text(raw_query.split(marker, 1)[0])
            if prefix:
                prefixes.append(prefix)

    if not prefixes:
        raise ValueError("no non-empty source task prefix was found before marker %r" % marker)
    context, count = Counter(prefixes).most_common(1)[0]
    coverage = count / total if total else 0.0
    if coverage < min_coverage:
        raise ValueError(
            "most common source task prefix coverage %.4f is below %.4f"
            % (coverage, min_coverage)
        )
    if len(context) > max_chars:
        raise ValueError(
            "shared source task prefix has %d chars, exceeding limit %d"
            % (len(context), max_chars)
        )
    report = {
        "source_input": str(Path(path).resolve()),
        "query_path": query_path,
        "marker": marker,
        "rows": total,
        "rows_with_selected_prefix": count,
        "coverage": round(coverage, 6),
        "context_chars": len(context),
        "context_hash": rules_hash(context),
    }
    return context, report


def compact_badcases(items: Sequence[Record], limit: int = 24) -> List[Record]:
    output: List[Record] = []
    seen = set()
    for item in items:
        query = normalize_text(item.get("query"))
        if not query or query in seen:
            continue
        seen.add(query)
        output.append(
            {
                "sample_id": make_sample_id(item),
                "query": query[:1200],
                "gold": normalize_text(item.get("gold", item.get("gold_l1", ""))),
                "pred": normalize_text(item.get("pred", item.get("prediction_l1", ""))),
                "error_type": normalize_text(item.get("type")),
                "trigger_tags": item.get("trigger_tags", []),
                "feedback_split": normalize_text(item.get("feedback_split", "source")),
            }
        )
        if len(output) >= limit:
            break
    return output


def select_balanced_badcases(items: Sequence[Record], limit: int, offset: int = 0) -> List[Record]:
    fp = [x for x in items if normalize_text(x.get("type")) == "误判(负->正)"]
    fn = [x for x in items if normalize_text(x.get("type")) == "漏判(正->负)"]
    other = [x for x in items if x not in fp and x not in fn]

    def rotate(values: Sequence[Record], n: int) -> List[Record]:
        if not values:
            return []
        start = offset % len(values)
        return (list(values[start:]) + list(values[:start]))[:n]

    fp_quota = limit // 2
    fn_quota = limit - fp_quota
    selected = rotate(fp, fp_quota)
    selected += rotate(fn, fn_quota)
    selected += rotate(other, max(0, limit - len(selected)))
    if len(selected) < limit:
        selected_ids = {make_sample_id(item) for item in selected}
        remaining = [item for item in list(fp) + list(fn) if make_sample_id(item) not in selected_ids]
        selected += rotate(remaining, limit - len(selected))
    return selected[:limit]


def proportional_quotas(counts: Dict[str, int], limit: int) -> Dict[str, int]:
    """Allocate a sample budget with largest remainders and no class weights."""
    positive_counts = {key: count for key, count in counts.items() if count > 0}
    total = sum(positive_counts.values())
    budget = min(max(0, limit), total)
    if not total or not budget:
        return {key: 0 for key in counts}

    exact = {key: budget * count / total for key, count in positive_counts.items()}
    quotas = {key: min(positive_counts[key], int(exact[key])) for key in positive_counts}
    remaining = budget - sum(quotas.values())
    order = sorted(
        positive_counts,
        key=lambda key: (exact[key] - int(exact[key]), positive_counts[key], key),
        reverse=True,
    )
    while remaining > 0:
        allocated = False
        for key in order:
            if quotas[key] >= positive_counts[key]:
                continue
            quotas[key] += 1
            remaining -= 1
            allocated = True
            if remaining == 0:
                break
        if not allocated:
            break
    return {key: quotas.get(key, 0) for key in counts}


def select_spread(items: Sequence[Record], count: int, offset: int = 0) -> List[Record]:
    """Take a deterministic rotating sample spread across an ordered bucket."""
    values = list(items)
    count = min(max(0, count), len(values))
    if not count:
        return []
    start = offset % len(values)
    rotated = values[start:] + values[:start]
    indices = [min(len(rotated) - 1, int(i * len(rotated) / count)) for i in range(count)]
    return [rotated[index] for index in indices]


def select_empirical_badcases(
    source_items: Sequence[Record],
    dev_items: Sequence[Record],
    limit: int,
    offset: int = 0,
) -> List[Record]:
    """Sample P1 errors in their observed split/error-type proportions."""
    buckets: Dict[str, List[Record]] = {}
    binary_types = {"误判(负->正)", "漏判(正->负)"}
    seen_feedback_queries = set()
    for split, items in (
        ("source/P1-opt", source_items),
        ("dev/P1-validation", dev_items),
    ):
        binary_items = [
            item for item in items
            if normalize_text(item.get("type")) in binary_types
        ]
        preferred_items = binary_items or list(items)
        unique_items: List[Record] = []
        seen_queries = set()
        for item in preferred_items:
            query = normalize_text(item.get("query"))
            dedup_key = query or make_sample_id(item)
            if dedup_key in seen_queries or dedup_key in seen_feedback_queries:
                continue
            seen_queries.add(dedup_key)
            seen_feedback_queries.add(dedup_key)
            unique_items.append(item)

        for item in unique_items:
            error_type = normalize_text(item.get("type")) or "other"
            key = "%s\t%s" % (split, error_type)
            buckets.setdefault(key, []).append(dict(item, feedback_split=split))

    quotas = proportional_quotas({key: len(values) for key, values in buckets.items()}, limit)
    selected: List[Record] = []
    for bucket_index, key in enumerate(sorted(buckets)):
        selected.extend(
            select_spread(
                buckets[key],
                quotas[key],
                offset=offset + bucket_index * 7,
            )
        )
    return selected


def _badcase_buckets(
    source_items: Sequence[Record],
    dev_items: Sequence[Record],
) -> Dict[str, List[Record]]:
    """Build the four binary-error buckets with global query deduplication."""
    buckets: Dict[str, List[Record]] = {}
    binary_types = {"误判(负->正)", "漏判(正->负)"}
    seen_queries = set()
    for split, items in (
        ("source/P1-opt", source_items),
        ("dev/P1-validation", dev_items),
    ):
        for item in items:
            error_type = normalize_text(item.get("type"))
            if error_type not in binary_types:
                continue
            query = normalize_text(item.get("query"))
            dedup_key = query or make_sample_id(item)
            if dedup_key in seen_queries:
                continue
            seen_queries.add(dedup_key)
            key = "%s\t%s" % (split, error_type)
            buckets.setdefault(key, []).append(dict(item, feedback_split=split))
    return buckets


def minimum_residual_quotas(
    counts: Dict[str, int],
    limit: int,
    minimum_per_bucket: int,
) -> Dict[str, int]:
    """Guarantee bucket coverage, then allocate the residual budget empirically."""
    budget = min(max(0, limit), sum(max(0, count) for count in counts.values()))
    quotas = {key: 0 for key in counts}
    if not budget:
        return quotas

    nonempty = [key for key in sorted(counts) if counts[key] > 0]
    requested_floor = max(0, minimum_per_bucket)
    for _ in range(requested_floor):
        for key in nonempty:
            if budget <= 0:
                return quotas
            if quotas[key] >= counts[key]:
                continue
            quotas[key] += 1
            budget -= 1

    residual_counts = {key: max(0, counts[key] - quotas[key]) for key in counts}
    residual = proportional_quotas(residual_counts, budget)
    return {key: quotas[key] + residual[key] for key in counts}


def select_stratified_badcases(
    source_items: Sequence[Record],
    dev_items: Sequence[Record],
    limit: int,
    offset: int = 0,
    minimum_per_bucket: int = 0,
    excluded_queries: Sequence[str] = (),
) -> List[Record]:
    """Select binary errors with minimum four-bucket coverage and empirical residuals."""
    excluded = {normalize_text(value) for value in excluded_queries if normalize_text(value)}
    buckets = {
        key: [row for row in values if normalize_text(row.get("query")) not in excluded]
        for key, values in _badcase_buckets(source_items, dev_items).items()
    }
    buckets = {key: values for key, values in buckets.items() if values}
    quotas = minimum_residual_quotas(
        {key: len(values) for key, values in buckets.items()},
        limit,
        minimum_per_bucket,
    )
    selected: List[Record] = []
    for bucket_index, key in enumerate(sorted(buckets)):
        selected.extend(
            select_spread(
                buckets[key],
                quotas[key],
                offset=offset + bucket_index * 7,
            )
        )
    return selected


def select_stratified_badcase_batches(
    source_items: Sequence[Record],
    dev_items: Sequence[Record],
    batch_count: int,
    batch_size: int,
    offset: int = 0,
    minimum_per_bucket: int = 0,
) -> List[List[Record]]:
    """Create deterministic, non-overlapping stratified feedback batches."""
    batches: List[List[Record]] = []
    used_queries = set()
    for batch_index in range(max(0, batch_count)):
        batch = select_stratified_badcases(
            source_items,
            dev_items,
            limit=batch_size,
            offset=offset + batch_index * 11,
            minimum_per_bucket=minimum_per_bucket,
            excluded_queries=sorted(used_queries),
        )
        batches.append(batch)
        used_queries.update(normalize_text(row.get("query")) for row in batch)
    return batches


def interleave_badcase_representatives(
    batches: Sequence[Sequence[Record]],
    limit: int,
) -> List[Record]:
    """Take representatives round-robin so every local diagnosis remains grounded."""
    output: List[Record] = []
    max_batch_len = max((len(batch) for batch in batches), default=0)
    for row_index in range(max_batch_len):
        for batch in batches:
            if row_index < len(batch):
                output.append(batch[row_index])
                if len(output) >= limit:
                    return output
    return output


def feedback_manifest(batches: Sequence[Sequence[Record]]) -> Record:
    rows: List[Record] = []
    bucket_counts: Dict[str, int] = {}
    for batch_index, batch in enumerate(batches):
        for item in batch:
            split = normalize_text(item.get("feedback_split"))
            error_type = normalize_text(item.get("type"))
            bucket = "%s\t%s" % (split, error_type)
            bucket_counts[bucket] = bucket_counts.get(bucket, 0) + 1
            rows.append(
                {
                    "sample_id": make_sample_id(item),
                    "feedback_split": split,
                    "error_type": error_type,
                    "batch_index": batch_index,
                    "query_hash": hashlib.md5(
                        normalize_text(item.get("query")).encode("utf-8")
                    ).hexdigest()[:12],
                }
            )
    return {
        "batch_count": len(batches),
        "selected_count": len(rows),
        "unique_count": len({row["query_hash"] for row in rows}),
        "bucket_counts": bucket_counts,
        "samples": rows,
    }


def select_dual_split_badcases(
    source_items: Sequence[Record],
    dev_items: Sequence[Record],
    limit: int,
    offset: int = 0,
    sampling_mode: str = "balanced",
) -> List[Record]:
    """Mix source and dev errors while preserving provenance and FP/FN balance."""
    if sampling_mode == "empirical":
        return select_empirical_badcases(source_items, dev_items, limit, offset)
    if sampling_mode != "balanced":
        raise ValueError("unknown feedback sampling mode: %s" % sampling_mode)
    source_limit = limit // 2
    dev_limit = limit - source_limit

    def tagged(items: Sequence[Record], split: str, quota: int) -> List[Record]:
        selected = select_balanced_badcases(items, quota, offset)
        return [dict(item, feedback_split=split) for item in selected]

    source_selected = tagged(source_items, "source/P1-opt", source_limit)
    dev_selected = tagged(dev_items, "dev/P1-validation", dev_limit)
    remaining = limit - len(source_selected) - len(dev_selected)
    if remaining > 0:
        source_seen = {make_sample_id(item) for item in source_selected}
        dev_seen = {make_sample_id(item) for item in dev_selected}
        source_extra = [item for item in source_items if make_sample_id(item) not in source_seen]
        dev_extra = [item for item in dev_items if make_sample_id(item) not in dev_seen]
        extras = tagged(source_extra, "source/P1-opt", remaining,)
        remaining -= len(extras)
        source_selected.extend(extras)
        if remaining > 0:
            dev_selected.extend(tagged(dev_extra, "dev/P1-validation", remaining))
    return (source_selected + dev_selected)[:limit]


def generate_json(llm: Any, prompt: str, max_tokens: int, temperature: float) -> Record:
    tokenizer = llm.get_tokenizer()
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    texts = safe_generate_batch(
        llm=llm,
        prompts=[prompt],
        init_max_tokens=max_tokens,
        temperature=temperature,
        top_p=0.9,
        max_limit=max_tokens * 2,
    )
    parsed = parse_model_json((texts[0] if texts else "").strip())
    return parsed if isinstance(parsed, dict) else {}


def select_labeled_examples(
    items: Sequence[Record],
    per_label: int = 12,
    max_query_chars: int = 900,
    sampling_mode: str = "balanced",
    limit: int = 0,
    offset: int = 0,
) -> List[Record]:
    """Select deterministic examples without semantic heuristics."""
    buckets: Dict[str, List[Record]] = {}
    for item in items:
        label = normalize_text(item.get("gold_l1", item.get("gold", "")))
        query = normalize_text(item.get("query", ""))
        if label and query:
            buckets.setdefault(label, []).append(item)

    if sampling_mode == "balanced":
        quotas = {label: min(per_label, len(bucket)) for label, bucket in buckets.items()}
    elif sampling_mode == "empirical":
        sample_limit = limit or per_label * max(1, len(buckets))
        quotas = proportional_quotas(
            {label: len(bucket) for label, bucket in buckets.items()},
            sample_limit,
        )
    else:
        raise ValueError("unknown labeled-example sampling mode: %s" % sampling_mode)

    selected: List[Record] = []
    for bucket_index, label in enumerate(sorted(buckets)):
        chosen = select_spread(
            buckets[label],
            quotas[label],
            offset=offset + bucket_index * 7,
        )
        selected.extend(
            {"input": normalize_text(item.get("query"))[:max_query_chars], "label": label}
            for item in chosen
        )
    return selected


def label_distribution(items: Sequence[Record]) -> Record:
    counts = Counter(
        normalize_text(item.get("gold_l1", item.get("gold", "")))
        for item in items
    )
    counts.pop("", None)
    total = sum(counts.values())
    return {
        "total": total,
        "counts": dict(sorted(counts.items())),
        "rates": {
            key: round(count / total, 6) if total else 0.0
            for key, count in sorted(counts.items())
        },
    }


def pairs_for_prompt(pairs: Sequence[Record]) -> List[Record]:
    """Keep pair identity/content while hiding retrieval-only metadata."""
    return [
        {
            "pair_id": normalize_text(pair.get("pair_id")),
            "positive": pair.get("positive", {}),
            "negative": pair.get("negative", {}),
        }
        for pair in pairs
    ]


def select_contrast_pairs(
    pairs: Sequence[Record],
    limit: int,
    offset: int = 0,
) -> List[Record]:
    """Select a deterministic rotating slice without breaking pair structure."""
    if limit <= 0 or not pairs:
        return []
    ordered = sorted(
        pairs,
        key=lambda item: (
            normalize_text(item.get("pair_id")),
            normalize_text((item.get("positive") or {}).get("input")),
            normalize_text((item.get("negative") or {}).get("input")),
        ),
    )
    count = min(limit, len(ordered))
    start = offset % len(ordered)
    return (ordered[start:] + ordered[:start])[:count]


def induce_initial_rules(
    llm: Any,
    train_items: Sequence[Record],
    contrast_pairs: Sequence[Record] = (),
    min_chars: int = 120,
    max_chars: int = 1400,
    max_attempts: int = 3,
    task_definition: str = "",
    temperature: float = 0.15,
    candidate_index: int = 1,
    sampling_mode: str = "balanced",
) -> Tuple[str, List[Record]]:
    """Induce one initial rule candidate from labeled and paired evidence."""
    labeled_examples = select_labeled_examples(
        train_items,
        per_label=6 if contrast_pairs else 12,
        max_query_chars=700 if contrast_pairs else 900,
        sampling_mode=sampling_mode,
        limit=12 if contrast_pairs else 24,
        offset=(candidate_index - 1) * (12 if contrast_pairs else 24),
    )
    attempts: List[Record] = []
    retry_feedback = ""
    for attempt in range(1, max_attempts + 1):
        payload = {
            "task_definition": task_definition,
            "p1_label_distribution": label_distribution(train_items),
            "p1_labeled_examples": labeled_examples,
            "p1_paired_cross_label_evidence": pairs_for_prompt(contrast_pairs),
            "initial_candidate_index": candidate_index,
            "length_limits": {"min_chars": min_chars, "max_chars": max_chars},
            "retry_feedback": retry_feedback,
        }
        prompt = """
根据 task_definition、P1 带标签样本和 P1 成对跨标签证据，独立归纳一份可泛化的分类规则。
task_definition 非空时，它是标签语义的权威定义；不得把“领域相关”本身等同于正类。
task_definition 为空时，不要假设标签具有输入以外的含义，也不要使用未由样本支持的领域定义。
成对证据中的 positive 和 negative 是由语义近邻检索得到且不可拆分的比较单元。
必须逐对比较相似输入为何标签不同，只保留被多组配对共同支持的边界；若配对无法支持稳定边界，需在规则中保守处理不确定性。
不要照抄样本，不要生成关键词清单。initial_candidate_index 只用于鼓励独立归纳，不代表预设优化方向。
只输出 JSON：{"rules_text":"归纳出的完整规则"}。
rules_text 字符数必须在 length_limits 范围内；JSON 外不得输出文字。
若 retry_feedback 非空，必须按其中的校验结果修正长度。

输入：
%s
""".strip() % json.dumps(payload, ensure_ascii=False)
        result = generate_json(
            llm,
            prompt,
            max_tokens=2200,
            temperature=temperature + (attempt - 1) * 0.03,
        )
        rules_text = normalize_text(result.get("rules_text"))
        validation = "ok"
        if len(rules_text) < min_chars:
            validation = "rules_too_short"
            retry_feedback = "上一次 rules_text 为 %d 字，至少需要 %d 字。" % (len(rules_text), min_chars)
        elif len(rules_text) > max_chars:
            validation = "rules_too_long"
            retry_feedback = "上一次 rules_text 为 %d 字，最多允许 %d 字。" % (len(rules_text), max_chars)
        attempts.append(
            {
                "attempt": attempt,
                "validation": validation,
                "rules_chars": len(rules_text),
                "raw_output": result,
            }
        )
        if validation == "ok":
            return rules_text, attempts
    raise ValueError("initial rule induction failed length validation after %d attempts" % max_attempts)


def load_contrast_pairs(path: str) -> List[Record]:
    if not path:
        return []
    pairs: List[Record] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError("%s:%d is not a JSON object" % (path, line_number))
            positive = value.get("positive")
            negative = value.get("negative")
            if not isinstance(positive, dict) or not isinstance(negative, dict):
                raise ValueError("%s:%d has no positive/negative pair" % (path, line_number))
            if normalize_text(positive.get("label")) != "1" or normalize_text(negative.get("label")) != "0":
                raise ValueError("%s:%d has invalid contrast labels" % (path, line_number))
            pairs.append(value)
    return pairs


def reflect(
    llm: Any,
    rules_text: str,
    metrics: Record,
    badcases: Sequence[Record],
    experience: Sequence[Record],
    paired_evidence: Sequence[Record] = (),
    task_definition: str = "",
) -> Record:
    payload = {
        "task_definition": task_definition,
        "metrics": metrics,
        "rules": rules_text,
        "badcases": compact_badcases(badcases, limit=len(badcases)),
        "p1_paired_cross_label_evidence": pairs_for_prompt(paired_evidence),
        "prior_delta_outcomes": list(experience)[-6:],
    }
    prompt = """
根据 task_definition、当前规则、带真实标签的错误样本、P1 成对跨标签证据、验证指标和历史改动结果，自主归纳错误原因及可泛化的改进经验。
task_definition 非空时必须遵守该定义，但不要自行扩展标签语义；为空时不要引入输入中没有提供的任务定义或标签语义。
prior_delta_outcomes 中 corrected_count 是历史改动修正的数量，regressed_count 是破坏的数量。
成对证据不可拆开解释；优先寻找同时解释当前 FP/FN 且被多组配对支持的边界。

只输出以下 JSON object：
{"diagnosis":"一句话根因","lessons":["细粒度经验"]}

同时分析两类错误；JSON 外不得输出文字。

输入：
%s
""".strip() % json.dumps(payload, ensure_ascii=False)
    return generate_json(llm, prompt, max_tokens=1800, temperature=0.1)


def reflect_local_badcase_batch(
    llm: Any,
    rules_text: str,
    metrics: Record,
    badcases: Sequence[Record],
    batch_index: int,
) -> Record:
    payload = {
        "batch_index": batch_index,
        "metrics": metrics,
        "rules": rules_text,
        "badcases": compact_badcases(badcases, limit=len(badcases)),
    }
    prompt = """
只根据本批带真实标签的错误样本、当前规则和指标，归纳本批同时涉及 FP/FN 的局部错误模式。
不要引入输入之外的标签语义，不要直接改写规则。
只输出 JSON object：
{"batch_index":0,"diagnosis":"局部根因","lessons":["有样本支持的经验"]}
batch_index 必须与输入一致；JSON 外不得输出文字。

输入：
%s
""".strip() % json.dumps(payload, ensure_ascii=False)
    return generate_json(llm, prompt, max_tokens=1200, temperature=0.1)


def map_reduce_reducer_payload(
    rules_text: str,
    metrics: Record,
    local_reflections: Sequence[Record],
    experience: Sequence[Record],
    paired_evidence: Sequence[Record] = (),
    task_definition: str = "",
) -> Record:
    return {
        "task_definition": task_definition,
        "metrics": metrics,
        "rules": rules_text,
        "local_reflections": list(local_reflections),
        "p1_paired_cross_label_evidence": pairs_for_prompt(paired_evidence),
        "prior_delta_outcomes": list(experience)[-6:],
    }


def reduce_badcase_reflections(
    llm: Any,
    rules_text: str,
    metrics: Record,
    local_reflections: Sequence[Record],
    experience: Sequence[Record],
    paired_evidence: Sequence[Record] = (),
    task_definition: str = "",
) -> Record:
    payload = map_reduce_reducer_payload(
        rules_text,
        metrics,
        local_reflections,
        experience,
        paired_evidence=paired_evidence,
        task_definition=task_definition,
    )
    prompt = """
综合所有 local_reflections、当前规则、指标、历史改动结果和未拆分的 P1 跨标签配对证据，形成统一反思。
每条局部反思都必须纳入比较；区分重复出现的稳定模式、仅单批出现的偶然模式以及互相冲突的结论。
task_definition 非空时必须遵守，但不得扩展其标签语义；为空时不得自行发明标签定义。
只输出 JSON object：
{"diagnosis":"跨批次统一根因","lessons":["有多批或配对证据支持的经验"],
 "stable_patterns":["稳定模式"],"conflicts":["冲突或弱证据"]}
JSON 外不得输出文字。

输入：
%s
""".strip() % json.dumps(payload, ensure_ascii=False)
    return generate_json(llm, prompt, max_tokens=2200, temperature=0.1)


def curate_delta(
    llm: Any,
    rules_text: str,
    reflection: Record,
    badcases: Sequence[Record],
    temperature: float,
    retry_feedback: str = "",
    min_length_ratio: float = 0.55,
    max_length_ratio: float = 1.35,
    paired_evidence: Sequence[Record] = (),
    task_definition: str = "",
) -> Record:
    current_chars = len(normalize_text(rules_text))
    min_chars = max(30, int(current_chars * min_length_ratio))
    max_chars = int(current_chars * max_length_ratio)
    payload = {
        "task_definition": task_definition,
        "current_rules": rules_text,
        "reflection": reflection,
        "evidence": compact_badcases(badcases, limit=len(badcases)),
        "p1_paired_cross_label_evidence": pairs_for_prompt(paired_evidence),
        "retry_feedback": retry_feedback,
        "length_limits": {
            "min_ratio": min_length_ratio,
            "max_ratio": max_length_ratio,
            "current_chars": current_chars,
            "min_chars": min_chars,
            "max_chars": max_chars,
            "recommended_max_chars": max(min_chars, max_chars - 40),
        },
    }
    prompt = """
根据 task_definition、当前规则、反思结果、带标签错误样本和未拆分的 P1 成对跨标签证据，自主生成一份完整候选规则。
task_definition 非空时必须遵守该定义，但不要自行扩展标签语义；为空时不要引入输入中没有提供的任务定义或标签语义。
候选规则必须能够解释引用的正负配对差异，不能只根据单侧样本扩大或缩小正类。
只输出：
{"new_rules_text":"完整的新规则文本",
 "evidence_ids":["样本ID"],"rationale":"修改理由"}

可以任意新增、删除、改名、合并、拆分或重排章节。
必须按照输入 length_limits 中的绝对字符数控制 new_rules_text；不得超过 max_chars，
建议不超过 recommended_max_chars。字符预算只计算 new_rules_text，不计算 JSON 字段名；JSON 外不得输出文字。
若 retry_feedback 非空，说明上一次 delta 未通过程序校验；必须针对该原因修正后重新输出。

输入：
%s
""".strip() % json.dumps(payload, ensure_ascii=False)
    output_token_budget = min(2200, max(640, int(max_chars * 1.25) + 96))
    return generate_json(llm, prompt, max_tokens=output_token_budget, temperature=temperature)


def validate_rule_rewrite(
    base_rules: str,
    raw_delta: Record,
    min_length_ratio: float = 0.55,
    max_length_ratio: float = 1.35,
) -> Tuple[str, List[RuleRewrite], str]:
    old_text = normalize_text(base_rules)
    new_text = normalize_text(raw_delta.get("new_rules_text"))
    if not new_text:
        return "", [], "missing_new_rules_text"
    if len(new_text) < max(30, int(len(old_text) * min_length_ratio)):
        return "", [], "rules_too_short"
    if len(new_text) > int(len(old_text) * max_length_ratio):
        return "", [], "rules_too_long"
    if new_text == old_text:
        return "", [], "no_change"
    rewrite = RuleRewrite(
        action="replace_all",
        old_text=old_text,
        new_text=new_text,
        evidence_ids=[normalize_text(x) for x in raw_delta.get("evidence_ids", [])][:12],
        rationale=normalize_text(raw_delta.get("rationale")),
    )
    return new_text, [rewrite], "ok"


def prediction_outcomes(results: Sequence[Record]) -> Dict[str, bool]:
    return {
        normalize_text(x.get("query")): normalize_text(x.get("prediction_l1")) == normalize_text(x.get("gold_l1"))
        for x in results
        if normalize_text(x.get("query"))
    }


def compare_outcomes(base_results: Sequence[Record], candidate_results: Sequence[Record]) -> Tuple[List[str], List[str]]:
    base = prediction_outcomes(base_results)
    candidate = prediction_outcomes(candidate_results)
    corrected = sorted(query for query, ok in candidate.items() if ok and base.get(query) is False)
    regressed = sorted(query for query, ok in candidate.items() if not ok and base.get(query) is True)
    return corrected, regressed


def enrich_hierarchical_metrics(metrics: Record, results: Sequence[Record]) -> Record:
    """Add hierarchy-aware metrics without changing the shared optimizer API."""
    enriched = dict(metrics)
    total = 0
    hierarchical_sum = 0.0
    l2_total = 0
    l2_cond_total = 0
    l2_cond_exact = 0
    per_l2: Dict[str, Dict[str, int]] = {}

    for row in results:
        gold_l1 = normalize_text(row.get("gold_l1"))
        pred_l1 = normalize_text(row.get("prediction_l1"))
        if not gold_l1:
            continue
        gold_l2 = normalize_text(row.get("gold_l2"))
        pred_l2 = normalize_text(row.get("prediction_l2"))
        total += 1

        true_path = {gold_l1}
        pred_path = {pred_l1}
        if gold_l2:
            true_path.add("%s\x1f%s" % (gold_l1, gold_l2))
        if pred_l2:
            pred_path.add("%s\x1f%s" % (pred_l1, pred_l2))
        overlap = len(true_path & pred_path)
        precision = overlap / len(pred_path) if pred_path else 0.0
        recall = overlap / len(true_path) if true_path else 0.0
        if precision + recall:
            hierarchical_sum += 2 * precision * recall / (precision + recall)

        if gold_l2:
            l2_total += 1
            if gold_l1 == pred_l1:
                l2_cond_total += 1
                if gold_l2 == pred_l2:
                    l2_cond_exact += 1
            counts = per_l2.setdefault(gold_l2, {"tp": 0, "fp": 0, "fn": 0})
            if gold_l2 == pred_l2:
                counts["tp"] += 1
            else:
                counts["fn"] += 1
            if pred_l2 and pred_l2 != gold_l2:
                pred_counts = per_l2.setdefault(pred_l2, {"tp": 0, "fp": 0, "fn": 0})
                pred_counts["fp"] += 1

    l2_f1_values = []
    for counts in per_l2.values():
        tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        l2_f1_values.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)

    enriched["hierarchical_f1"] = round(hierarchical_sum / total, 4) if total else 0.0
    enriched["l2_given_l1_accuracy"] = round(l2_cond_exact / l2_cond_total, 4) if l2_cond_total else 0.0
    enriched["l2_given_l1_total"] = l2_cond_total
    enriched["macro_f1_l2"] = round(sum(l2_f1_values) / len(l2_f1_values), 4) if l2_f1_values else 0.0
    enriched["l2_total"] = enriched.get("l2_total", l2_total)
    return enriched


def run_eval_collect_badcases(optimizer: Any, dataset: List[Record], rules_text: str):
    metrics, badcases, results, pred_map = optimizer.run_eval_collect_badcases(dataset, rules_text)
    return enrich_hierarchical_metrics(metrics, results), badcases, results, pred_map


def pareto_frontier(candidates: Sequence[Record]) -> List[Record]:
    axes = (
        ("hierarchical_f1", "joint_accuracy", "l2_accuracy", "macro_f1_l2")
        if SELECTION_OBJECTIVE == "hierarchical"
        else ("binary_precision", "binary_recall", "binary_f1")
    )

    def dominates(left: Record, right: Record) -> bool:
        lm, rm = left.get("dev_metrics", {}), right.get("dev_metrics", {})
        return all(float(lm.get(k, 0.0)) >= float(rm.get(k, 0.0)) for k in axes) and any(
            float(lm.get(k, 0.0)) > float(rm.get(k, 0.0)) for k in axes
        )

    return [x for x in candidates if not any(dominates(y, x) for y in candidates if y is not x)]


def configure_selection_objective(
    precision_weight: float | None,
    fp_penalty_alpha: float,
    objective: str = "binary_f1",
) -> None:
    global SELECTION_PRECISION_WEIGHT, SELECTION_FP_PENALTY_ALPHA, SELECTION_OBJECTIVE
    SELECTION_PRECISION_WEIGHT = precision_weight
    SELECTION_FP_PENALTY_ALPHA = fp_penalty_alpha
    SELECTION_OBJECTIVE = objective


def selection_objective_manifest() -> Record:
    if SELECTION_OBJECTIVE == "hierarchical":
        return {
            "mode": "hierarchical",
            "formula": "hierarchical_f1; tie_break=joint_accuracy,l2_accuracy,macro_f1_l2",
            "guards": {
                "l1_accuracy_drop": 0.002,
                "macro_f1_l1_drop": 0.002,
                "binary_f1_drop": 0.001,
            },
        }
    if SELECTION_PRECISION_WEIGHT is None:
        return {"mode": "binary_f1", "formula": "binary_f1"}
    return {
        "mode": "weighted_precision_recall",
        "precision_weight": SELECTION_PRECISION_WEIGHT,
        "recall_weight": 1.0 - SELECTION_PRECISION_WEIGHT,
        "fp_penalty_alpha": SELECTION_FP_PENALTY_ALPHA,
        "formula": "w*precision + (1-w)*recall - alpha*fp/total",
    }


def selection_score(metrics: Record) -> float:
    if SELECTION_OBJECTIVE == "hierarchical":
        return float(metrics.get("hierarchical_f1", 0.0))
    if SELECTION_PRECISION_WEIGHT is None:
        return float(metrics.get("binary_f1", 0.0))
    precision = float(metrics.get("binary_precision", 0.0))
    recall = float(metrics.get("binary_recall", 0.0))
    base_score = (
        SELECTION_PRECISION_WEIGHT * precision
        + (1.0 - SELECTION_PRECISION_WEIGHT) * recall
    )
    total = max(1, int(metrics.get("total", 0)))
    fp_penalty = SELECTION_FP_PENALTY_ALPHA * int(metrics.get("fp", 0)) / total
    return base_score - fp_penalty


def select_round_winner(
    parent: Record,
    candidates: Sequence[Record],
    min_score_gain: float = 0.0,
) -> Tuple[Record, List[Record], bool]:
    """Select a dev winner while making retaining the parent a first-class option."""
    evaluated = [parent]
    for candidate in candidates:
        metrics = candidate.get("dev_metrics") or {}
        if not metrics:
            continue
        if SELECTION_OBJECTIVE == "hierarchical":
            parent_metrics = parent.get("dev_metrics") or {}
            if (
                float(metrics.get("l1_accuracy", 0.0))
                < float(parent_metrics.get("l1_accuracy", 0.0)) - 0.002
                or float(metrics.get("macro_f1_l1", 0.0))
                < float(parent_metrics.get("macro_f1_l1", 0.0)) - 0.002
                or float(metrics.get("binary_f1", 0.0))
                < float(parent_metrics.get("binary_f1", 0.0)) - 0.001
            ):
                continue
        evaluated.append(candidate)
    frontier = pareto_frontier(evaluated)
    winner = max(frontier, key=lambda x: float(x.get("selection_score", -1.0)))
    parent_score = float(parent.get("selection_score", -1.0))
    winner_score = float(winner.get("selection_score", -1.0))
    accepted = winner is not parent and winner_score > parent_score + min_score_gain
    return (winner if accepted else parent), frontier, accepted


def read_json(path: str, default: Any) -> Any:
    if not path or not os.path.exists(path):
        return default
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)


def write_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        handle.write(value.rstrip() + "\n")


def load_resume_artifacts(out_dir: Path) -> Record:
    """Replay completed round artifacts without regenerating accepted candidates."""
    baseline_rules_path = out_dir / "baseline_rules.txt"
    baseline_metrics_path = out_dir / "baseline_metrics.json"
    if not baseline_rules_path.is_file() or not baseline_metrics_path.is_file():
        raise ValueError("--resume requires baseline_rules.txt and baseline_metrics.json")

    baseline_rules = baseline_rules_path.read_text(encoding="utf-8").strip()
    baseline_metrics = read_json(str(baseline_metrics_path), {})
    if not baseline_rules or not baseline_metrics.get("opt_train") or not baseline_metrics.get("dev"):
        raise ValueError("resume baseline artifacts are incomplete")

    induction = read_json(str(out_dir / "initial_rule_induction.json"), {})
    initial_candidates = induction.get("candidates", [])
    selected_initial_candidate = normalize_text(induction.get("selected_candidate"))
    round_history: List[Record] = []
    candidates: List[Record] = []
    experience: List[Record] = []
    current_parent_id = "baseline"
    current_rules = baseline_rules
    current_dev_metrics = baseline_metrics["dev"]
    last_frontier_ids = ["baseline"]

    round_index = 1
    while True:
        round_dir = out_dir / ("round_%02d" % round_index)
        summary_path = round_dir / "round_summary.json"
        if not summary_path.is_file():
            break
        summary = read_json(str(summary_path), {})
        if int(summary.get("round", -1)) != round_index:
            raise ValueError("resume round summary index mismatch: %s" % summary_path)
        if normalize_text(summary.get("parent_id")) != current_parent_id:
            raise ValueError("resume parent chain mismatch: %s" % summary_path)

        round_artifacts: Dict[str, Record] = {}
        for candidate_id in summary.get("candidate_ids", []):
            artifact_path = round_dir / (str(candidate_id) + ".json")
            if not artifact_path.is_file():
                raise ValueError("resume candidate artifact is missing: %s" % artifact_path)
            artifact = read_json(str(artifact_path), {})
            round_artifacts[str(candidate_id)] = artifact
            candidates.append(artifact)
            metrics = artifact.get("dev_metrics") or {}
            if metrics:
                experience.append(
                    {
                        "candidate_id": candidate_id,
                        "round": round_index,
                        "parent_id": artifact.get("parent_id"),
                        "status": "evaluated",
                        "corrected_count": artifact.get("corrected_count", 0),
                        "regressed_count": artifact.get("regressed_count", 0),
                        "precision": metrics.get("binary_precision"),
                        "recall": metrics.get("binary_recall"),
                        "f1": metrics.get("binary_f1"),
                    }
                )
            else:
                experience.append(
                    {
                        "candidate_id": candidate_id,
                        "round": round_index,
                        "parent_id": artifact.get("parent_id"),
                        "status": "invalid_delta",
                        "reason": artifact.get("delta_validation", "unknown"),
                    }
                )

        if summary.get("accepted"):
            winner_id = normalize_text(summary.get("winner_id"))
            winner = round_artifacts.get(winner_id)
            if not winner or not winner.get("rules_path") or not winner.get("dev_metrics"):
                raise ValueError("resume accepted winner artifact is incomplete: %s" % winner_id)
            winner_rules_path = Path(str(winner["rules_path"]))
            if not winner_rules_path.is_file():
                raise ValueError("resume winner rules are missing: %s" % winner_rules_path)
            current_rules = winner_rules_path.read_text(encoding="utf-8").strip()
            current_parent_id = winner_id
            current_dev_metrics = winner["dev_metrics"]

        last_frontier_ids = [str(value) for value in summary.get("pareto_frontier", [])]
        round_history.append(summary)
        round_index += 1

    return {
        "baseline_rules": baseline_rules,
        "baseline_metrics": baseline_metrics,
        "initial_candidates": initial_candidates,
        "selected_initial_candidate": selected_initial_candidate,
        "round_history": round_history,
        "candidates": candidates,
        "experience": experience,
        "current_parent_id": current_parent_id,
        "current_rules": current_rules,
        "current_dev_metrics": current_dev_metrics,
        "last_frontier_ids": last_frontier_ids,
        "next_round": round_index,
    }


def extract_summary_metrics(summary: Record) -> Record:
    if not isinstance(summary, dict):
        return {}
    for key in ("metrics", "best_valid_metrics", "holdout_metrics"):
        if isinstance(summary.get(key), dict):
            return summary[key]
    baseline = summary.get("baseline")
    if isinstance(baseline, dict) and isinstance(baseline.get("holdout_metrics"), dict):
        return baseline["holdout_metrics"]
    return summary if "binary_precision" in summary else {}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ACE-style free-form prompt optimization experiment")
    parser.add_argument("--task-config", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--source-input", required=True)
    parser.add_argument(
        "--dev-input",
        default="",
        help="Optional fixed dev JSON/JSONL. When set, source-input is used entirely for optimization.",
    )
    parser.add_argument("--holdout-input", required=True)
    parser.add_argument("--baseline-holdout-summary", default="")
    parser.add_argument(
        "--evaluate-baseline-holdout",
        action="store_true",
        help="Evaluate the parent rules on holdout for a strict same-run A/B comparison.",
    )
    parser.add_argument("--init-rules", default="")
    parser.add_argument(
        "--autonomous",
        action="store_true",
        help="Induce initial rules from labeled source examples and omit domain-specific candidate guidance.",
    )
    parser.add_argument("--initial-rule-min-chars", type=int, default=120)
    parser.add_argument("--initial-rule-max-chars", type=int, default=1400)
    parser.add_argument(
        "--initial-rule-candidates",
        type=int,
        default=1,
        help="Number of independently induced initial rules; the best is selected on dev.",
    )
    parser.add_argument(
        "--initial-contrast-input",
        default="",
        help="Legacy contrast-pair JSONL used during initial induction.",
    )
    parser.add_argument(
        "--paired-evidence-input",
        default="",
        help="Optional P1 cross-label pair JSONL kept intact during induction and every search round.",
    )
    parser.add_argument(
        "--paired-evidence-limit",
        type=int,
        default=6,
        help="Maximum intact P1 pairs supplied to each generation call.",
    )
    parser.add_argument(
        "--p1-sampling-mode",
        choices=("balanced", "empirical"),
        default="balanced",
        help=(
            "Sampling used for initial labeled examples and iterative P1 errors. "
            "Empirical preserves observed P1 label/error proportions."
        ),
    )
    parser.add_argument(
        "--badcase-feedback-mode",
        choices=("direct", "map_reduce"),
        default="direct",
        help="Use one direct error view or multiple local reflections followed by reduction.",
    )
    parser.add_argument(
        "--badcase-limit",
        type=int,
        default=0,
        help="Direct feedback size; zero preserves the legacy automatic 16/24 limit.",
    )
    parser.add_argument("--badcase-min-per-bucket", type=int, default=0)
    parser.add_argument("--badcase-map-batches", type=int, default=8)
    parser.add_argument("--badcase-map-batch-size", type=int, default=24)
    parser.add_argument(
        "--task-definition-file",
        default="",
        help="Optional authoritative label/task definition supplied to induction, reflection, and curation.",
    )
    parser.add_argument(
        "--infer-task-context-from-source",
        action="store_true",
        help=(
            "Recover the common prefix removed by the configured after_marker query transform "
            "and use it as P1-provided task context."
        ),
    )
    parser.add_argument("--task-context-min-coverage", type=float, default=0.8)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume after the last completed round in out-dir and preserve prior artifacts.",
    )
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--num-candidates", type=int, default=3)
    parser.add_argument("--max-candidate-attempts", type=int, default=2)
    parser.add_argument("--min-rule-length-ratio", type=float, default=0.55)
    parser.add_argument("--max-rule-length-ratio", type=float, default=1.35)
    parser.add_argument(
        "--min-dev-score-gain",
        type=float,
        default=0.0,
        help="Minimum strict binary-F1 gain required to replace the current parent.",
    )
    parser.add_argument("--valid-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--tp-size", type=int, default=2)
    parser.add_argument("--gpu-mem", type=float, default=0.9)
    parser.add_argument("--max-model-len", type=int, default=32768)
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--candidate-temperature", type=float, default=0.25)
    parser.add_argument(
        "--precision-weight",
        type=float,
        default=None,
        help="Use weighted precision/recall candidate selection instead of binary F1.",
    )
    parser.add_argument(
        "--fp-penalty-alpha",
        type=float,
        default=0.0,
        help="Subtract alpha * FP / total from the candidate selection score.",
    )
    parser.add_argument(
        "--selection-objective",
        choices=["binary_f1", "hierarchical"],
        default="binary_f1",
        help="Candidate selection objective; hierarchical uses hierarchy-aware metrics with L1/binary guards.",
    )
    return parser.parse_args()


def main() -> int:
    from vllm import LLM

    args = parse_args()
    if args.rounds < 1:
        raise ValueError("rounds must be at least 1")
    if args.num_candidates < 1:
        raise ValueError("num-candidates must be at least 1")
    if args.max_candidate_attempts < 1:
        raise ValueError("max-candidate-attempts must be at least 1")
    if not 0.0 < args.min_rule_length_ratio <= args.max_rule_length_ratio:
        raise ValueError("rule length ratios must satisfy 0 < min <= max")
    if args.autonomous and args.init_rules:
        raise ValueError("--autonomous cannot be combined with --init-rules")
    if not 0 < args.initial_rule_min_chars <= args.initial_rule_max_chars:
        raise ValueError("initial rule character limits must satisfy 0 < min <= max")
    if args.initial_rule_candidates < 1:
        raise ValueError("initial-rule-candidates must be at least 1")
    if args.initial_contrast_input and not args.autonomous:
        raise ValueError("--initial-contrast-input requires --autonomous")
    if args.initial_contrast_input and args.paired_evidence_input:
        raise ValueError("use either --initial-contrast-input or --paired-evidence-input, not both")
    if args.task_definition_file and args.infer_task_context_from_source:
        raise ValueError(
            "use either --task-definition-file or --infer-task-context-from-source, not both"
        )
    if args.paired_evidence_limit < 1:
        raise ValueError("paired-evidence-limit must be at least 1")
    if args.badcase_limit < 0 or args.badcase_min_per_bucket < 0:
        raise ValueError("badcase limits must be non-negative")
    if args.badcase_map_batches < 1 or args.badcase_map_batch_size < 1:
        raise ValueError("map-reduce batch count and size must be positive")
    if args.precision_weight is not None and not 0.0 <= args.precision_weight <= 1.0:
        raise ValueError("precision-weight must be in [0, 1]")
    if args.fp_penalty_alpha < 0.0:
        raise ValueError("fp-penalty-alpha must be non-negative")
    configure_selection_objective(args.precision_weight, args.fp_penalty_alpha, args.selection_objective)
    selection_objective = selection_objective_manifest()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    task = load_prompt_task(args.task_config)
    task_definition = ""
    task_context_source = "none"
    task_context_report: Record = {}
    if args.task_definition_file:
        with open(args.task_definition_file, "r", encoding="utf-8") as handle:
            task_definition = handle.read().strip()
        if not task_definition:
            raise ValueError("task definition file must not be empty")
        task_context_source = "manual_file"
    elif args.infer_task_context_from_source:
        after_markers = [
            normalize_text(item.get("marker"))
            for item in task.query_transforms
            if isinstance(item, dict) and normalize_text(item.get("type")) == "after_marker"
        ]
        marker = next((value for value in after_markers if value), "")
        task_definition, task_context_report = infer_shared_source_context(
            args.source_input,
            task.query_path,
            marker,
            min_coverage=args.task_context_min_coverage,
        )
        task_context_source = "p1_shared_source_prefix"
        write_json(out_dir / "inferred_task_context.json", {
            **task_context_report,
            "context": task_definition,
        })
    config = OptimizationConfig(
        rounds=args.rounds,
        batch_size=args.batch_size,
        valid_ratio=args.valid_ratio,
        seed=args.seed,
        n_candidates=args.num_candidates,
        out_dir=str(out_dir),
        objective_mode="metric",
        objective_metric="binary_f1",
    )
    llm = LLM(
        model=args.model_path,
        trust_remote_code=True,
        dtype="bfloat16",
        gpu_memory_utilization=args.gpu_mem,
        tensor_parallel_size=args.tp_size,
        enable_prefix_caching=True,
        max_model_len=args.max_model_len,
        enforce_eager=args.enforce_eager,
        max_num_seqs=args.batch_size,
    )
    optimizer = PromptOptimizer(llm=llm, task=task, config=config, faq_retriever=None)
    source_data = optimizer.load_data(args.source_input)
    if args.dev_input:
        train_set = source_data
        dev_set = optimizer.load_data(args.dev_input)
    else:
        train_set, dev_set = optimizer.split_train_valid(source_data)
    if not train_set or not dev_set:
        raise ValueError("source split must contain both opt_train and dev examples")
    holdout_data = optimizer.load_data(args.holdout_input)
    paired_evidence_path = args.paired_evidence_input or args.initial_contrast_input
    all_paired_evidence = load_contrast_pairs(paired_evidence_path)

    started = time.time()
    initial_candidates: List[Record] = []
    initial_dev_cache: Dict[str, Tuple[Record, Sequence[Record], Sequence[Record]]] = {}
    selected_initial_candidate = ""
    resume_state = load_resume_artifacts(out_dir) if args.resume else {}
    if args.resume:
        base_rules = str(resume_state["baseline_rules"])
        initial_candidates = list(resume_state["initial_candidates"])
        selected_initial_candidate = str(resume_state["selected_initial_candidate"])
        print(
            "[ACE] resuming after %d completed rounds; next=%s parent=%s"
            % (
                len(resume_state["round_history"]),
                "round_%02d" % int(resume_state["next_round"]),
                resume_state["current_parent_id"],
            ),
            flush=True,
        )
    elif args.autonomous:
        print(
            "[ACE] inducing %d initial rule candidates from P1 examples and %d intact P1 pairs"
            % (args.initial_rule_candidates, len(all_paired_evidence)),
            flush=True,
        )
        initial_dir = out_dir / "initial_candidates"
        initial_dir.mkdir(parents=True, exist_ok=True)
        for idx in range(args.initial_rule_candidates):
            candidate_id = "initial_candidate_%02d" % (idx + 1)
            contrast_pairs = select_contrast_pairs(
                all_paired_evidence,
                args.paired_evidence_limit,
                offset=idx * args.paired_evidence_limit,
            )
            try:
                candidate_rules, induction_attempts = induce_initial_rules(
                    llm,
                    train_set,
                    contrast_pairs=contrast_pairs,
                    min_chars=args.initial_rule_min_chars,
                    max_chars=args.initial_rule_max_chars,
                    task_definition=task_definition,
                    temperature=0.15 + idx * 0.12,
                    candidate_index=idx + 1,
                    sampling_mode=args.p1_sampling_mode,
                )
            except ValueError as error:
                artifact = {
                    "candidate_id": candidate_id,
                    "status": "invalid",
                    "error": str(error),
                    "dev_metrics": {},
                    "selection_score": -1.0,
                }
                initial_candidates.append(artifact)
                write_json(initial_dir / (candidate_id + ".json"), artifact)
                continue
            rules_path = initial_dir / (candidate_id + "_rules.txt")
            write_text(rules_path, candidate_rules)
            print("[ACE] %s dev evaluation" % candidate_id, flush=True)
            cand_metrics, cand_badcases, cand_results, _ = run_eval_collect_badcases(
                optimizer, dev_set, candidate_rules
            )
            artifact = {
                "candidate_id": candidate_id,
                "status": "evaluated",
                "rules_hash": rules_hash(candidate_rules),
                "rules_path": str(rules_path),
                "generation_temperature": round(0.15 + idx * 0.12, 4),
                "paired_evidence_ids": [row.get("pair_id") for row in contrast_pairs],
                "attempts": induction_attempts,
                "dev_metrics": cand_metrics,
                "selection_score": selection_score(cand_metrics),
            }
            initial_candidates.append(artifact)
            initial_dev_cache[candidate_id] = (cand_metrics, cand_badcases, cand_results)
            write_json(initial_dir / (candidate_id + ".json"), artifact)

        valid_initial = [row for row in initial_candidates if row.get("dev_metrics")]
        if not valid_initial:
            raise ValueError("all initial rule candidates failed")
        initial_winner = max(
            valid_initial,
            key=lambda row: (float(row["selection_score"]), row["candidate_id"]),
        )
        selected_initial_candidate = str(initial_winner["candidate_id"])
        with open(initial_winner["rules_path"], "r", encoding="utf-8") as handle:
            base_rules = handle.read().strip()
        write_json(
            out_dir / "initial_rule_induction.json",
            {
                "mode": "p1_examples_plus_intact_p1_boundary_pairs",
                "task_definition": task_definition,
                "task_definition_path": args.task_definition_file,
                "task_context_source": task_context_source,
                "task_context_report": task_context_report,
                "p1_sample_count": len(
                    select_labeled_examples(
                        train_set,
                        per_label=6 if all_paired_evidence else 12,
                        max_query_chars=700 if all_paired_evidence else 900,
                        sampling_mode=args.p1_sampling_mode,
                        limit=12 if all_paired_evidence else 24,
                    )
                ),
                "p1_label_distribution": label_distribution(train_set),
                "p1_sampling_mode": args.p1_sampling_mode,
                "paired_evidence_path": paired_evidence_path,
                "paired_evidence_total": len(all_paired_evidence),
                "paired_evidence_limit_per_candidate": args.paired_evidence_limit,
                "requested_candidates": args.initial_rule_candidates,
                "selected_candidate": selected_initial_candidate,
                "selected_rules_hash": rules_hash(base_rules),
                "min_chars": args.initial_rule_min_chars,
                "max_chars": args.initial_rule_max_chars,
                "candidates": initial_candidates,
            },
        )
    elif args.init_rules:
        with open(args.init_rules, "r", encoding="utf-8") as handle:
            base_rules = handle.read().strip()
    else:
        base_rules = task.default_rules_text
    if not args.resume:
        write_text(out_dir / "baseline_rules.txt", base_rules)

    if args.resume:
        stored_baseline_metrics = resume_state["baseline_metrics"]
        train_metrics = stored_baseline_metrics["opt_train"]
        dev_metrics = stored_baseline_metrics["dev"]
        train_badcases = []
        dev_badcases = []
        dev_results = []
    else:
        print("[ACE] baseline opt_train evaluation: n=%d" % len(train_set), flush=True)
        train_metrics, train_badcases, _, _ = run_eval_collect_badcases(optimizer, train_set, base_rules)
        if selected_initial_candidate:
            dev_metrics, dev_badcases, dev_results = initial_dev_cache[selected_initial_candidate]
        else:
            print("[ACE] baseline dev evaluation: n=%d" % len(dev_set), flush=True)
            dev_metrics, dev_badcases, dev_results, _ = run_eval_collect_badcases(optimizer, dev_set, base_rules)
    baseline = {
        "candidate_id": "baseline",
        "origin_candidate_id": selected_initial_candidate,
        "rules_hash": rules_hash(base_rules),
        "rules_path": str(out_dir / "baseline_rules.txt"),
        "dev_metrics": dev_metrics,
        "selection_score": selection_score(dev_metrics),
    }
    if not args.resume:
        write_json(out_dir / "baseline_metrics.json", {"opt_train": train_metrics, "dev": dev_metrics})

    if args.resume:
        current_parent_id = str(resume_state["current_parent_id"])
        current_rules = str(resume_state["current_rules"])
        print("[ACE] rebuilding current P1 opt/dev error state", flush=True)
        current_train_metrics, current_train_badcases, _, _ = run_eval_collect_badcases(
            optimizer, train_set, current_rules
        )
        current_dev_metrics, current_dev_badcases, current_dev_results, _ = (
            run_eval_collect_badcases(optimizer, dev_set, current_rules)
        )
        candidates = list(resume_state["candidates"])
        experience = list(resume_state["experience"])
        round_history = list(resume_state["round_history"])
        last_frontier = [
            {"candidate_id": candidate_id}
            for candidate_id in resume_state["last_frontier_ids"]
        ]
        start_round = int(resume_state["next_round"])
    else:
        current_parent_id = "baseline"
        current_rules = base_rules
        current_train_metrics = train_metrics
        current_train_badcases = train_badcases
        current_dev_metrics = dev_metrics
        current_dev_badcases = dev_badcases
        current_dev_results = dev_results
        candidates = []
        experience = []
        round_history = []
        last_frontier = [baseline]
        start_round = 1

    stop_reason = "max_rounds_reached"

    for round_index in range(start_round, args.rounds + 1):
        round_id = "round_%02d" % round_index
        round_dir = out_dir / round_id
        round_dir.mkdir(parents=True, exist_ok=True)
        parent_rules_path = round_dir / "parent_rules.txt"
        write_text(parent_rules_path, current_rules)
        write_json(
            round_dir / "parent_metrics.json",
            {"opt_train": current_train_metrics, "dev": current_dev_metrics},
        )
        print(
            "[ACE] %s parent=%s source_badcases=%d dev_badcases=%d"
            % (
                round_id,
                current_parent_id,
                len(current_train_badcases),
                len(current_dev_badcases),
            ),
            flush=True,
        )

        round_candidates: List[Record] = []
        candidate_dev_results: Dict[str, Sequence[Record]] = {}
        candidate_dev_badcases: Dict[str, Sequence[Record]] = {}
        for idx in range(args.num_candidates):
            candidate_id = "%s_candidate_%02d" % (round_id, idx + 1)
            offset = ((round_index - 1) * args.num_candidates + idx) * 7
            selected_pairs = select_contrast_pairs(
                all_paired_evidence,
                args.paired_evidence_limit,
                offset=offset,
            )
            feedback_metrics = {
                "source/P1-opt": current_train_metrics,
                "dev/P1-validation": current_dev_metrics,
            }
            if args.badcase_feedback_mode == "map_reduce":
                feedback_batches = select_stratified_badcase_batches(
                    current_train_badcases,
                    current_dev_badcases,
                    batch_count=args.badcase_map_batches,
                    batch_size=args.badcase_map_batch_size,
                    offset=offset,
                    minimum_per_bucket=args.badcase_min_per_bucket,
                )
                local_reflections = []
                for batch_index, batch in enumerate(feedback_batches):
                    print(
                        "[ACE] %s local reflector %d/%d"
                        % (candidate_id, batch_index + 1, len(feedback_batches)),
                        flush=True,
                    )
                    local_reflections.append(
                        reflect_local_badcase_batch(
                            llm,
                            current_rules,
                            feedback_metrics,
                            batch,
                            batch_index,
                        )
                    )
                print("[ACE] %s reducer" % candidate_id, flush=True)
                reflection = reduce_badcase_reflections(
                    llm,
                    current_rules,
                    feedback_metrics,
                    local_reflections,
                    experience,
                    paired_evidence=selected_pairs,
                    task_definition=task_definition,
                )
                selected_badcases = interleave_badcase_representatives(
                    feedback_batches,
                    limit=args.badcase_map_batch_size,
                )
            else:
                direct_limit = args.badcase_limit or (16 if all_paired_evidence else 24)
                if args.badcase_min_per_bucket:
                    selected_badcases = select_stratified_badcases(
                        current_train_badcases,
                        current_dev_badcases,
                        limit=direct_limit,
                        offset=offset,
                        minimum_per_bucket=args.badcase_min_per_bucket,
                    )
                else:
                    selected_badcases = select_dual_split_badcases(
                        current_train_badcases,
                        current_dev_badcases,
                        limit=direct_limit,
                        offset=offset,
                        sampling_mode=args.p1_sampling_mode,
                    )
                feedback_batches = [selected_badcases]
                local_reflections = []
                print("[ACE] %s reflector" % candidate_id, flush=True)
                reflection = reflect(
                    llm,
                    current_rules,
                    feedback_metrics,
                    selected_badcases,
                    experience,
                    paired_evidence=selected_pairs,
                    task_definition=task_definition,
                )
            manifest = feedback_manifest(feedback_batches)
            manifest_path = round_dir / (candidate_id + "_feedback_manifest.json")
            write_json(manifest_path, manifest)
            raw_delta: Record = {}
            raw_delta_attempts: List[Record] = []
            candidate_rules = ""
            operations: List[RuleRewrite] = []
            validation = "not_generated"
            retry_feedback = ""
            for attempt in range(1, args.max_candidate_attempts + 1):
                raw_delta = curate_delta(
                    llm,
                    current_rules,
                    reflection,
                    selected_badcases,
                    temperature=args.candidate_temperature + idx * 0.05,
                    retry_feedback=retry_feedback,
                    min_length_ratio=args.min_rule_length_ratio,
                    max_length_ratio=args.max_rule_length_ratio,
                    paired_evidence=selected_pairs,
                    task_definition=task_definition,
                )
                candidate_rules, operations, validation = validate_rule_rewrite(
                    current_rules,
                    raw_delta,
                    min_length_ratio=args.min_rule_length_ratio,
                    max_length_ratio=args.max_rule_length_ratio,
                )
                raw_delta_attempts.append(
                    {"attempt": attempt, "validation": validation, "raw_delta": raw_delta}
                )
                if candidate_rules:
                    break
                generated_chars = len(normalize_text(raw_delta.get("new_rules_text")))
                parent_chars = len(normalize_text(current_rules))
                min_chars = max(30, int(parent_chars * args.min_rule_length_ratio))
                max_chars = int(parent_chars * args.max_rule_length_ratio)
                if validation == "rules_too_long":
                    retry_feedback = (
                        "上一次 new_rules_text 为 %d 字，硬上限是 %d 字，至少删除 %d 字；"
                        "这次请压缩到不超过 %d 字。"
                        % (
                            generated_chars,
                            max_chars,
                            generated_chars - max_chars,
                            max(min_chars, max_chars - 20),
                        )
                    )
                elif validation == "rules_too_short":
                    retry_feedback = (
                        "上一次 new_rules_text 为 %d 字，硬下限是 %d 字；这次必须达到下限。"
                        % (generated_chars, min_chars)
                    )
                else:
                    retry_feedback = validation
                if attempt < args.max_candidate_attempts:
                    print(
                        "[ACE] %s retrying invalid delta: %s" % (candidate_id, validation),
                        flush=True,
                    )
            artifact: Record = {
                "candidate_id": candidate_id,
                "round": round_index,
                "parent_id": current_parent_id,
                "reflection": reflection,
                "local_reflections": local_reflections,
                "feedback_mode": args.badcase_feedback_mode,
                "feedback_manifest_path": str(manifest_path),
                "feedback_selected_count": manifest["selected_count"],
                "feedback_unique_count": manifest["unique_count"],
                "feedback_bucket_counts": manifest["bucket_counts"],
                "paired_evidence_ids": [row.get("pair_id") for row in selected_pairs],
                "raw_delta": raw_delta,
                "generation_attempts": len(raw_delta_attempts),
                "raw_delta_attempts": raw_delta_attempts,
                "delta_validation": validation,
                "operations": [asdict(x) for x in operations],
                "dev_metrics": {},
                "selection_score": -1.0,
            }
            if not candidate_rules:
                print("[ACE] %s rejected before eval: %s" % (candidate_id, validation), flush=True)
                experience.append(
                    {
                        "candidate_id": candidate_id,
                        "round": round_index,
                        "parent_id": current_parent_id,
                        "status": "invalid_delta",
                        "reason": validation,
                    }
                )
                round_candidates.append(artifact)
                candidates.append(artifact)
                write_json(round_dir / (candidate_id + ".json"), artifact)
                continue

            rules_path = round_dir / (candidate_id + "_rules.txt")
            write_text(rules_path, candidate_rules)
            print("[ACE] %s dev evaluation" % candidate_id, flush=True)
            cand_metrics, cand_badcases, cand_results, _ = run_eval_collect_badcases(
                optimizer, dev_set, candidate_rules
            )
            corrected, regressed = compare_outcomes(current_dev_results, cand_results)
            artifact.update(
                {
                    "rules_hash": rules_hash(candidate_rules),
                    "rules_path": str(rules_path),
                    "dev_metrics": cand_metrics,
                    "selection_score": selection_score(cand_metrics),
                    "corrected_count": len(corrected),
                    "regressed_count": len(regressed),
                    "corrected_query_hashes": [
                        hashlib.md5(x.encode("utf-8")).hexdigest()[:12] for x in corrected
                    ],
                    "regressed_query_hashes": [
                        hashlib.md5(x.encode("utf-8")).hexdigest()[:12] for x in regressed
                    ],
                }
            )
            candidate_dev_results[candidate_id] = cand_results
            candidate_dev_badcases[candidate_id] = cand_badcases
            experience.append(
                {
                    "candidate_id": candidate_id,
                    "round": round_index,
                    "parent_id": current_parent_id,
                    "status": "evaluated",
                    "corrected_count": len(corrected),
                    "regressed_count": len(regressed),
                    "precision": cand_metrics.get("binary_precision"),
                    "recall": cand_metrics.get("binary_recall"),
                    "f1": cand_metrics.get("binary_f1"),
                }
            )
            round_candidates.append(artifact)
            candidates.append(artifact)
            write_json(round_dir / (candidate_id + ".json"), artifact)

        parent_option: Record = {
            "candidate_id": current_parent_id,
            "option_type": "parent",
            "rules_hash": rules_hash(current_rules),
            "rules_path": str(parent_rules_path),
            "dev_metrics": current_dev_metrics,
            "selection_score": selection_score(current_dev_metrics),
        }
        winner, frontier, accepted = select_round_winner(
            parent_option,
            round_candidates,
            min_score_gain=args.min_dev_score_gain,
        )
        last_frontier = frontier
        round_summary: Record = {
            "round": round_index,
            "parent_id": current_parent_id,
            "candidate_ids": [x["candidate_id"] for x in round_candidates],
            "evaluated_candidate_ids": [
                x["candidate_id"] for x in round_candidates if x.get("dev_metrics")
            ],
            "pareto_frontier": [x["candidate_id"] for x in frontier],
            "winner_id": winner["candidate_id"],
            "accepted": accepted,
            "selection_objective": selection_objective,
            "parent_selection_score": parent_option["selection_score"],
            "winner_selection_score": winner["selection_score"],
            "score_gain": round(
                float(winner["selection_score"]) - float(parent_option["selection_score"]),
                8,
            ),
        }
        round_history.append(round_summary)
        write_json(round_dir / "round_summary.json", round_summary)

        if not accepted:
            print(
                "[ACE] %s retained parent=%s; continuing with a new error slice"
                % (round_id, current_parent_id),
                flush=True,
            )
            continue

        with open(winner["rules_path"], "r", encoding="utf-8") as handle:
            current_rules = handle.read().strip()
        current_parent_id = str(winner["candidate_id"])
        current_dev_metrics = winner["dev_metrics"]
        current_dev_badcases = candidate_dev_badcases[current_parent_id]
        current_dev_results = candidate_dev_results[current_parent_id]
        print(
            "[ACE] %s accepted=%s; refreshing P1 opt errors"
            % (round_id, current_parent_id),
            flush=True,
        )
        current_train_metrics, current_train_badcases, _, _ = run_eval_collect_badcases(
            optimizer,
            train_set,
            current_rules,
        )

    selected_rules = current_rules
    write_text(out_dir / "selected_rules.txt", selected_rules)

    print("[ACE] selected=%s; holdout evaluation: n=%d" % (current_parent_id, len(holdout_data)), flush=True)
    holdout_metrics, holdout_badcases, holdout_results, _ = run_eval_collect_badcases(
        optimizer, holdout_data, selected_rules
    )
    write_json(out_dir / "holdout_badcases.json", holdout_badcases)
    write_json(out_dir / "holdout_predictions.json", holdout_results)

    if args.evaluate_baseline_holdout:
        print("[ACE] baseline holdout evaluation: n=%d" % len(holdout_data), flush=True)
        baseline_holdout, baseline_holdout_badcases, baseline_holdout_results, _ = (
            run_eval_collect_badcases(optimizer, holdout_data, base_rules)
        )
        write_json(out_dir / "baseline_holdout_badcases.json", baseline_holdout_badcases)
        write_json(out_dir / "baseline_holdout_predictions.json", baseline_holdout_results)
    else:
        baseline_holdout = extract_summary_metrics(read_json(args.baseline_holdout_summary, {}))
    base_p = float(baseline_holdout.get("binary_precision", 0.0))
    base_r = float(baseline_holdout.get("binary_recall", 0.0))
    base_f1 = float(baseline_holdout.get("binary_f1", 0.0))
    final = {
        "workflow": "ace_delta_prompt_experiment",
        "version": (
            "v9_p1_hierarchical_badcase_search"
            if args.badcase_feedback_mode == "map_reduce"
            else "v9_p1_stratified_badcase_search"
            if args.badcase_limit or args.badcase_min_per_bucket
            else "v8_p1_empirical_feedback_iterative_search"
            if args.autonomous
            and args.paired_evidence_input
            and args.infer_task_context_from_source
            and args.p1_sampling_mode == "empirical"
            else "v7_p1_source_context_paired_iterative_search"
            if args.autonomous and args.paired_evidence_input and args.infer_task_context_from_source
            else "v6_p1_paired_boundary_iterative_search"
            if args.autonomous and args.paired_evidence_input
            else "v5_legacy_contrast_multi_initial_search"
            if args.autonomous and args.initial_contrast_input
            else "v4_task_defined_label_induction"
            if args.autonomous and task_definition
            else "v3_autonomous_label_induction"
            if args.autonomous
            else "v3_f1_parent_search"
        ),
        "task": task.name,
        "data_split": {
            "opt_train": len(train_set),
            "dev": len(dev_set),
            "holdout": len(holdout_data),
            "seed": args.seed,
            "source_input": args.source_input,
            "dev_input": args.dev_input,
            "holdout_input": args.holdout_input,
            "split_mode": "fixed_dev_input" if args.dev_input else "stratified_internal_split",
        },
        "search": {
            "requested_rounds": args.rounds,
            "completed_rounds": len(round_history),
            "num_candidates_per_round": args.num_candidates,
            "max_candidate_attempts": args.max_candidate_attempts,
            "min_dev_score_gain": args.min_dev_score_gain,
            "rewrite_mode": "free_text_length_only",
            "min_rule_length_ratio": args.min_rule_length_ratio,
            "max_rule_length_ratio": args.max_rule_length_ratio,
            "stop_reason": stop_reason,
            "autonomous": args.autonomous,
            "task_context_source": task_context_source,
            "task_context_report": task_context_report,
            "task_definition_path": args.task_definition_file,
            "task_definition_hash": rules_hash(task_definition) if task_definition else "",
            "initial_contrast_input": args.initial_contrast_input,
            "paired_evidence_input": args.paired_evidence_input,
            "paired_evidence_total": len(all_paired_evidence),
            "paired_evidence_limit": args.paired_evidence_limit,
            "p1_sampling_mode": args.p1_sampling_mode,
            "badcase_feedback_mode": args.badcase_feedback_mode,
            "badcase_limit": args.badcase_limit,
            "badcase_min_per_bucket": args.badcase_min_per_bucket,
            "badcase_map_batches": args.badcase_map_batches,
            "badcase_map_batch_size": args.badcase_map_batch_size,
            "p1_train_label_distribution": label_distribution(train_set),
            "p1_dev_label_distribution": label_distribution(dev_set),
            "initial_rule_candidates": args.initial_rule_candidates,
        },
        "selection_objective": selection_objective,
        "baseline": baseline,
        "initial_candidates": initial_candidates,
        "baseline_holdout_metrics": baseline_holdout,
        "candidates": candidates,
        "rounds": round_history,
        "pareto_frontier": [x["candidate_id"] for x in last_frontier],
        "selected_candidate": current_parent_id,
        "selected_dev_metrics": current_dev_metrics,
        "selected_holdout_metrics": holdout_metrics,
        "baseline_holdout_selection_score": selection_score(baseline_holdout),
        "selected_holdout_selection_score": selection_score(holdout_metrics),
        "holdout_selection_score_gain": round(
            selection_score(holdout_metrics) - selection_score(baseline_holdout), 8
        ),
        "holdout_delta": {
            "binary_precision": round(float(holdout_metrics.get("binary_precision", 0.0)) - base_p, 6),
            "binary_recall": round(float(holdout_metrics.get("binary_recall", 0.0)) - base_r, 6),
            "binary_f1": round(float(holdout_metrics.get("binary_f1", 0.0)) - base_f1, 6),
            "l1_accuracy": round(float(holdout_metrics.get("l1_accuracy", 0.0)) - float(baseline_holdout.get("l1_accuracy", 0.0)), 6),
            "joint_accuracy": round(float(holdout_metrics.get("joint_accuracy", 0.0)) - float(baseline_holdout.get("joint_accuracy", 0.0)), 6),
            "l2_accuracy": round(float(holdout_metrics.get("l2_accuracy", 0.0)) - float(baseline_holdout.get("l2_accuracy", 0.0)), 6),
            "l2_given_l1_accuracy": round(float(holdout_metrics.get("l2_given_l1_accuracy", 0.0)) - float(baseline_holdout.get("l2_given_l1_accuracy", 0.0)), 6),
            "macro_f1_l1": round(float(holdout_metrics.get("macro_f1_l1", 0.0)) - float(baseline_holdout.get("macro_f1_l1", 0.0)), 6),
            "macro_f1_l2": round(float(holdout_metrics.get("macro_f1_l2", 0.0)) - float(baseline_holdout.get("macro_f1_l2", 0.0)), 6),
            "hierarchical_f1": round(float(holdout_metrics.get("hierarchical_f1", 0.0)) - float(baseline_holdout.get("hierarchical_f1", 0.0)), 6),
        },
        "holdout_f1_improved": bool(baseline_holdout)
        and float(holdout_metrics.get("binary_f1", 0.0)) > base_f1,
        "experience": experience,
        "elapsed_sec": round(time.time() - started, 2),
        "selected_rules_path": str(out_dir / "selected_rules.txt"),
    }
    write_json(out_dir / "final_summary.json", final)
    print(json.dumps(final, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
