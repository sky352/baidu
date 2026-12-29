#!/usr/bin/env python
"""Resumable, sharded A/B evaluation on the full query-observable V1 set.

V1 is treated as a final test set: this module evaluates already selected
prompts and never feeds V1 errors back into prompt generation or selection.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

PROMPT_OPT_DIR = Path(__file__).resolve().parents[1]
if str(PROMPT_OPT_DIR) not in sys.path:
    sys.path.insert(0, str(PROMPT_OPT_DIR))

from prompt_optimizer import (  # noqa: E402
    OptimizationConfig,
    PromptOptimizer,
    normalize_text,
    parse_model_json,
)
from task_config import load_prompt_task  # noqa: E402

Record = Dict[str, Any]

LABEL_ONLY_INSTRUCTION = (
    "\n\n[BATCH_EVAL_OUTPUT]\n"
    "按照上面的任务定义和规则完成判断。不要输出理由、JSON 或其他文字，"
    "只输出一个字符：0 或 1。\n"
    "[/BATCH_EVAL_OUTPUT]"
)


def read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name("%s.tmp.%d" % (path.name, os.getpid()))
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def atomic_write_jsonl(path: Path, rows: Iterable[Record]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name("%s.tmp.%d" % (path.name, os.getpid()))
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(temporary, path)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def safe_name(value: str) -> str:
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip()).strip("._")
    if not name:
        raise ValueError("prompt name is empty after normalization")
    return name


def parse_prompt_specs(values: Sequence[str]) -> List[Tuple[str, Path]]:
    output: List[Tuple[str, Path]] = []
    seen = set()
    for value in values:
        if "=" not in value:
            raise ValueError("--prompt must use NAME=RULES_PATH: %s" % value)
        raw_name, raw_path = value.split("=", 1)
        name = safe_name(raw_name)
        path = Path(raw_path).resolve()
        if name in seen:
            raise ValueError("duplicate prompt name: %s" % name)
        if not path.is_file():
            raise FileNotFoundError(path)
        seen.add(name)
        output.append((name, path))
    if not output:
        raise ValueError("at least one --prompt NAME=RULES_PATH is required")
    return output


def source_identity(path: Path) -> Record:
    stat = path.stat()
    return {
        "path": str(path.resolve()),
        "size_bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


def build_dataset_manifest(
    input_path: Path,
    task_config_path: Path,
    task: Any,
    manifest_path: Path,
    shard_size: int,
) -> Record:
    """Index byte ranges without duplicating the 321 MB normalized dataset."""
    if shard_size < 1:
        raise ValueError("shard_size must be positive")
    identity = source_identity(input_path)
    task_hash = file_sha256(task_config_path)
    existing = read_json(manifest_path, {})
    expected = {
        **identity,
        "task_config_path": str(task_config_path.resolve()),
        "task_config_sha256": task_hash,
        "shard_size": shard_size,
    }
    if existing:
        actual = {
            key: existing.get("source", {}).get(key)
            for key in ("path", "size_bytes", "mtime_ns")
        }
        actual.update(
            {
                "task_config_path": existing.get("task_config_path"),
                "task_config_sha256": existing.get("task_config_sha256"),
                "shard_size": existing.get("shard_size"),
            }
        )
        if actual != expected:
            raise ValueError(
                "dataset manifest no longer matches input/config; use a new out-dir"
            )
        return existing

    started = time.time()
    whole_digest = hashlib.sha256()
    shards: List[Record] = []
    total_labels: Counter[str] = Counter()
    skipped_empty_query = 0
    line_index = 0
    with input_path.open("rb") as handle:
        while True:
            byte_start = handle.tell()
            shard_digest = hashlib.sha256()
            shard_labels: Counter[str] = Counter()
            valid_rows = 0
            source_rows = 0
            for _ in range(shard_size):
                raw = handle.readline()
                if not raw:
                    break
                source_rows += 1
                whole_digest.update(raw)
                shard_digest.update(raw)
                try:
                    source = json.loads(raw)
                except Exception as exc:
                    raise ValueError(
                        "%s:%d is not valid JSON: %s"
                        % (input_path, line_index + source_rows, exc)
                    ) from exc
                item = task.normalize_record(source)
                if normalize_text(item.get("query")):
                    label = normalize_text(item.get("gold_l1")) or "其他"
                    shard_labels[label] += 1
                    total_labels[label] += 1
                    valid_rows += 1
                else:
                    skipped_empty_query += 1
            byte_end = handle.tell()
            if source_rows == 0:
                break
            shard_id = len(shards)
            shards.append(
                {
                    "shard_id": shard_id,
                    "byte_start": byte_start,
                    "byte_end": byte_end,
                    "source_line_start": line_index,
                    "source_line_end": line_index + source_rows,
                    "source_rows": source_rows,
                    "row_count": valid_rows,
                    "label_distribution": dict(sorted(shard_labels.items())),
                    "sha256": shard_digest.hexdigest(),
                }
            )
            line_index += source_rows

    manifest = {
        "workflow": "full_v1_query_observable_manifest",
        "source": {**identity, "sha256": whole_digest.hexdigest()},
        "task_config_path": str(task_config_path.resolve()),
        "task_config_sha256": task_hash,
        "shard_size": shard_size,
        "source_rows": line_index,
        "query_observable_rows": sum(x["row_count"] for x in shards),
        "skipped_empty_query": skipped_empty_query,
        "label_distribution": dict(sorted(total_labels.items())),
        "shard_count": len(shards),
        "shards": shards,
        "elapsed_sec": round(time.time() - started, 3),
    }
    atomic_write_json(manifest_path, manifest)
    return manifest


def read_source_shard(input_path: Path, shard: Record, task: Any) -> List[Record]:
    rows: List[Record] = []
    digest = hashlib.sha256()
    with input_path.open("rb") as handle:
        handle.seek(int(shard["byte_start"]))
        for source_line in range(
            int(shard["source_line_start"]), int(shard["source_line_end"])
        ):
            raw = handle.readline()
            if not raw:
                raise ValueError("unexpected EOF while reading shard %s" % shard["shard_id"])
            digest.update(raw)
            item = task.normalize_record(json.loads(raw))
            if not normalize_text(item.get("query")):
                continue
            item["row_id"] = source_line
            rows.append(item)
    if digest.hexdigest() != shard["sha256"]:
        raise ValueError("source content changed for shard %s" % shard["shard_id"])
    if len(rows) != int(shard["row_count"]):
        raise ValueError("row count mismatch for shard %s" % shard["shard_id"])
    return rows


class BinaryMetricsAccumulator:
    def __init__(self, labels: Sequence[str], positive_labels: Sequence[str]):
        self.labels = list(labels)
        self.positive_labels = set(positive_labels)
        self.total = self.tp = self.fp = self.fn = self.tn = 0
        self.exact = 0
        self.gt_distribution: Counter[str] = Counter()
        self.pred_distribution: Counter[str] = Counter()
        self.confusion: Counter[str] = Counter()
        self.per_class: Dict[str, Counter[str]] = {
            label: Counter(tp=0, fp=0, fn=0) for label in self.labels
        }

    def update(self, gold: Any, prediction: Any) -> None:
        gold_text = normalize_text(gold)
        pred_text = normalize_text(prediction)
        if not gold_text:
            return
        self.total += 1
        self.gt_distribution[
            gold_text if gold_text in self.labels else "其他"
        ] += 1
        self.pred_distribution[
            pred_text if pred_text in self.labels else "其他"
        ] += 1
        if gold_text == pred_text:
            self.exact += 1
        else:
            self.confusion["%s -> %s" % (gold_text, pred_text)] += 1

        gold_positive = gold_text in self.positive_labels
        pred_positive = pred_text in self.positive_labels
        if gold_positive and pred_positive:
            self.tp += 1
        elif gold_positive:
            self.fn += 1
        elif pred_positive:
            self.fp += 1
        else:
            self.tn += 1

        for label in self.labels:
            if gold_text == label and pred_text == label:
                self.per_class[label]["tp"] += 1
            elif gold_text != label and pred_text == label:
                self.per_class[label]["fp"] += 1
            elif gold_text == label and pred_text != label:
                self.per_class[label]["fn"] += 1

    @staticmethod
    def _prf(counts: Counter[str]) -> Record:
        tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        return {
            "precision": round(precision, 6),
            "recall": round(recall, 6),
            "f1": round(f1, 6),
        }

    def finalize(self) -> Record:
        precision = self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0
        recall = self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        false_positive_rate = self.fp / (self.fp + self.tn) if self.fp + self.tn else 0.0
        specificity = 1.0 - false_positive_rate
        prevalence = (self.tp + self.fn) / self.total if self.total else 0.0
        predicted_positive_rate = (self.tp + self.fp) / self.total if self.total else 0.0
        per_class = {
            label: self._prf(self.per_class[label]) for label in self.labels
        }
        macro_f1 = sum(x["f1"] for x in per_class.values()) / max(len(per_class), 1)
        return {
            "total": self.total,
            "binary_accuracy": round((self.tp + self.tn) / self.total, 6) if self.total else 0.0,
            "binary_precision": round(precision, 6),
            "binary_recall": round(recall, 6),
            "binary_f1": round(f1, 6),
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "tn": self.tn,
            "prevalence": round(prevalence, 8),
            "predicted_positive_rate": round(predicted_positive_rate, 8),
            "false_positive_rate": round(false_positive_rate, 8),
            "specificity": round(specificity, 8),
            "balanced_accuracy": round((recall + specificity) / 2.0, 6),
            "precision_lift_over_prevalence": round(precision / prevalence, 6) if prevalence else None,
            "fp_per_tp": round(self.fp / self.tp, 6) if self.tp else None,
            "l1_accuracy": round(self.exact / self.total, 6) if self.total else 0.0,
            "macro_f1_l1": round(macro_f1, 6),
            "per_class_metrics": per_class,
            "gt_distribution": dict(sorted(self.gt_distribution.items())),
            "pred_distribution": dict(sorted(self.pred_distribution.items())),
            "confusion_top": dict(self.confusion.most_common(10)),
        }


def binary_business_metrics(tp: int, fp: int, fn: int, tn: int) -> Record:
    total = tp + fp + fn + tn
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    prevalence = (tp + fn) / total if total else 0.0
    predicted_positive_rate = (tp + fp) / total if total else 0.0
    false_positive_rate = fp / (fp + tn) if fp + tn else 0.0
    specificity = tn / (fp + tn) if fp + tn else 0.0
    return {
        "total": total,
        "binary_accuracy": round((tp + tn) / total, 6) if total else 0.0,
        "binary_precision": round(precision, 6),
        "binary_recall": round(recall, 6),
        "binary_f1": round(f1, 6),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "prevalence": round(prevalence, 8),
        "predicted_positive_rate": round(predicted_positive_rate, 8),
        "false_positive_rate": round(false_positive_rate, 8),
        "specificity": round(specificity, 8),
        "balanced_accuracy": round((recall + specificity) / 2.0, 6),
        "precision_lift_over_prevalence": round(precision / prevalence, 6) if prevalence else None,
        "fp_per_tp": round(fp / tp, 6) if tp else None,
    }


def load_population_adjustment(path: Optional[Path], dataset_manifest: Record) -> Optional[Record]:
    if path is None:
        return None
    payload = read_json(path, {})
    stats = payload.get("stats", payload) if isinstance(payload, dict) else {}
    required = (
        "label_0_matched",
        "label_1_matched",
        "label_0_empty_after_security_filter",
        "label_1_empty_after_security_filter",
        "eligible_label_0",
        "eligible_label_1",
    )
    missing = [key for key in required if key not in stats]
    if missing:
        raise ValueError("population stats missing fields: %s" % ", ".join(missing))
    eligible = {
        "0": int(stats["eligible_label_0"]),
        "1": int(stats["eligible_label_1"]),
    }
    manifest_distribution = {
        str(key): int(value)
        for key, value in dataset_manifest["label_distribution"].items()
    }
    if eligible != manifest_distribution:
        raise ValueError(
            "population eligible counts do not match query-observable manifest"
        )
    return {
        "stats_path": str(path.resolve()),
        "policy": "security-filtered empty sequences default to negative without LLM inference",
        "full_population": {
            "0": int(stats["label_0_matched"]),
            "1": int(stats["label_1_matched"]),
        },
        "query_observable": eligible,
        "default_negative_excluded": {
            "0": int(stats["label_0_empty_after_security_filter"]),
            "1": int(stats["label_1_empty_after_security_filter"]),
        },
    }


def apply_population_adjustment(metrics: Record, adjustment: Optional[Record]) -> Optional[Record]:
    if adjustment is None or int(metrics.get("total", 0)) == 0:
        return None
    excluded = adjustment["default_negative_excluded"]
    return binary_business_metrics(
        tp=int(metrics["tp"]),
        fp=int(metrics["fp"]),
        fn=int(metrics["fn"]) + int(excluded["1"]),
        tn=int(metrics["tn"]) + int(excluded["0"]),
    )


def prediction_paths(prompt_dir: Path, shard_id: int) -> Tuple[Path, Path]:
    stem = "shard_%05d" % shard_id
    return (
        prompt_dir / "predictions" / (stem + ".jsonl"),
        prompt_dir / "predictions" / (stem + ".summary.json"),
    )


def completed_shard(
    prompt_dir: Path, shard: Record, evaluation_hash: str
) -> bool:
    predictions_path, summary_path = prediction_paths(prompt_dir, int(shard["shard_id"]))
    summary = read_json(summary_path, {})
    return bool(
        predictions_path.is_file()
        and summary.get("status") == "complete"
        and summary.get("evaluation_sha256") == evaluation_hash
        and summary.get("source_shard_sha256") == shard["sha256"]
        and int(summary.get("row_count", -1)) == int(shard["row_count"])
    )


def write_prompt_manifest(
    prompt_dir: Path,
    name: str,
    rules_path: Path,
    rules_text: str,
    decode_protocol: str,
) -> Record:
    rules_hash = hashlib.sha256(rules_text.encode("utf-8")).hexdigest()
    evaluation_hash = hashlib.sha256(
        (rules_hash + "\0" + decode_protocol).encode("utf-8")
    ).hexdigest()
    value = {
        "name": name,
        "rules_path": str(rules_path.resolve()),
        "rules_sha256": rules_hash,
        "decode_protocol": decode_protocol,
        "evaluation_sha256": evaluation_hash,
        "rules_chars": len(rules_text),
    }
    path = prompt_dir / "prompt_manifest.json"
    existing = read_json(path, {})
    if existing and existing.get("rules_sha256") != rules_hash:
        raise ValueError(
            "prompt %s changed inside an existing run; use a new prompt name/out-dir"
            % name
        )
    if existing == value:
        return existing
    atomic_write_json(path, value)
    return value


def parse_label_only_prediction(raw: str, task: Any) -> Tuple[str, str]:
    """Parse short JSON output, with a strict fallback for formatting noise."""
    pred_l1, pred_l2 = task.parse_prediction(parse_model_json(raw))
    if pred_l1:
        return pred_l1, pred_l2

    match = re.search(
        r"(?:\"label\"|'label'|label)\s*[:=]\s*[\"']?([01])[\"']?",
        raw or "",
        flags=re.IGNORECASE,
    )
    if not match:
        match = re.fullmatch(r"\s*([01])\s*", raw or "")
    if not match:
        return "", ""
    return task.parse_prediction({"label": match.group(1)})


def infer_label_only_batch(
    optimizer: PromptOptimizer,
    batch: List[Record],
    rules_text: str,
    sampling_params: Any,
) -> List[Record]:
    """Run one short vLLM generation without long-output truncation retries."""
    tokenizer = optimizer.llm.get_tokenizer()
    prompts: List[str] = []
    for item in batch:
        content = optimizer.task.build_prompt(
            normalize_text(item.get("query")), rules_text
        )
        content = re.sub(
            r"(?m)^[^\n]*只输出合法 JSON[^\n]*$", "", content
        ).rstrip() + LABEL_ONLY_INSTRUCTION
        prompts.append(
            tokenizer.apply_chat_template(
                [{"role": "user", "content": content}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        )

    requests = optimizer.llm.generate(prompts, sampling_params, use_tqdm=False)
    if len(requests) != len(batch):
        raise RuntimeError("label-only inference result count mismatch")

    results: List[Record] = []
    for item, request in zip(batch, requests):
        raw = request.outputs[0].text.strip() if request.outputs else ""
        pred_l1, pred_l2 = parse_label_only_prediction(raw, optimizer.task)
        results.append(
            {
                "query": item.get("query", ""),
                "gold_l1": item.get("gold_l1", ""),
                "gold_l2": item.get("gold_l2", ""),
                "prediction_l1": pred_l1,
                "prediction_l2": pred_l2,
                "raw_output": raw,
            }
        )
    return results


def evaluate_prompt_shard(
    optimizer: PromptOptimizer,
    rows: List[Record],
    rules_text: str,
    prompt_dir: Path,
    prompt_manifest: Record,
    shard: Record,
    batch_size: int,
    decode_mode: str,
    sampling_params: Any,
) -> None:
    started = time.time()
    output: List[Record] = []
    accumulator = BinaryMetricsAccumulator(
        optimizer.task.label_schema.l1_labels,
        optimizer.task.label_schema.positive_l1_labels,
    )
    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        if decode_mode == "label_only":
            results = infer_label_only_batch(
                optimizer, batch, rules_text, sampling_params
            )
        else:
            results = optimizer.infer_batch(
                batch, rules_text, max_tokens=128, temperature=0.0, top_p=1.0
            )
        if len(results) != len(batch):
            raise RuntimeError("inference result count mismatch")
        for source, result in zip(batch, results):
            gold = normalize_text(source.get("gold_l1"))
            prediction = normalize_text(result.get("prediction_l1"))
            accumulator.update(gold, prediction)
            output.append(
                {
                    "row_id": source["row_id"],
                    "gold_l1": gold,
                    "prediction_l1": prediction,
                    "prediction_l2": normalize_text(result.get("prediction_l2")),
                    "raw_output": normalize_text(result.get("raw_output")),
                }
            )
    predictions_path, summary_path = prediction_paths(
        prompt_dir, int(shard["shard_id"])
    )
    atomic_write_jsonl(predictions_path, output)
    atomic_write_json(
        summary_path,
        {
            "status": "complete",
            "shard_id": shard["shard_id"],
            "row_count": len(output),
            "source_shard_sha256": shard["sha256"],
            "rules_sha256": prompt_manifest["rules_sha256"],
            "decode_protocol": prompt_manifest["decode_protocol"],
            "evaluation_sha256": prompt_manifest["evaluation_sha256"],
            "metrics": accumulator.finalize(),
            "elapsed_sec": round(time.time() - started, 3),
        },
    )
    optimizer.pred_cache.clear()


def deterministic_badcase_sample(
    buckets: Dict[str, List[Tuple[str, Record]]], limit: int
) -> List[Record]:
    output: List[Record] = []
    for bucket in sorted(buckets):
        for _, row in sorted(buckets[bucket])[:limit]:
            output.append({"error_type": bucket, **row})
    return output


def aggregate_prompt(
    prompt_dir: Path,
    prompt_manifest: Record,
    dataset_manifest: Record,
    labels: Sequence[str],
    positive_labels: Sequence[str],
    badcase_sample_per_type: int,
) -> Record:
    accumulator = BinaryMetricsAccumulator(labels, positive_labels)
    completed: List[int] = []
    badcase_buckets: Dict[str, List[Tuple[str, Record]]] = defaultdict(list)
    positive = set(positive_labels)
    for shard in dataset_manifest["shards"]:
        if not completed_shard(
            prompt_dir, shard, prompt_manifest["evaluation_sha256"]
        ):
            continue
        predictions_path, _ = prediction_paths(prompt_dir, int(shard["shard_id"]))
        with predictions_path.open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                gold = normalize_text(row.get("gold_l1"))
                pred = normalize_text(row.get("prediction_l1"))
                accumulator.update(gold, pred)
                if gold == pred:
                    continue
                if gold in positive and pred not in positive:
                    error_type = "fn"
                elif gold not in positive and pred in positive:
                    error_type = "fp"
                else:
                    error_type = "other"
                compact = {
                    "row_id": row["row_id"],
                    "gold_l1": gold,
                    "prediction_l1": pred,
                    "raw_snippet": normalize_text(row.get("raw_output"))[:240],
                }
                rank = hashlib.sha256(
                    (str(row["row_id"]) + "\t" + error_type).encode("utf-8")
                ).hexdigest()
                bucket = badcase_buckets[error_type]
                bucket.append((rank, compact))
                if len(bucket) > badcase_sample_per_type * 4:
                    del bucket[badcase_sample_per_type:]
        completed.append(int(shard["shard_id"]))
    summary = {
        "status": (
            "complete"
            if len(completed) == int(dataset_manifest["shard_count"])
            else "partial"
        ),
        "completed_shards": len(completed),
        "total_shards": dataset_manifest["shard_count"],
        "completed_shard_ids": completed,
        "metrics": accumulator.finalize(),
        "badcase_sample": deterministic_badcase_sample(
            badcase_buckets, badcase_sample_per_type
        ),
    }
    atomic_write_json(prompt_dir / "aggregate_summary.json", summary)
    return summary


def iter_prediction_shard(path: Path) -> Iterator[Record]:
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def compare_prompt_predictions(
    baseline_dir: Path,
    candidate_dir: Path,
    baseline_manifest: Record,
    candidate_manifest: Record,
    dataset_manifest: Record,
    positive_labels: Sequence[str],
) -> Record:
    positive = set(positive_labels)
    transitions: Counter[str] = Counter()
    business_changes: Counter[str] = Counter()
    compared_rows = 0
    common_shards: List[int] = []
    for shard in dataset_manifest["shards"]:
        if not completed_shard(
            baseline_dir, shard, baseline_manifest["evaluation_sha256"]
        ) or not completed_shard(
            candidate_dir, shard, candidate_manifest["evaluation_sha256"]
        ):
            continue
        left_path, _ = prediction_paths(baseline_dir, int(shard["shard_id"]))
        right_path, _ = prediction_paths(candidate_dir, int(shard["shard_id"]))
        for left, right in itertools.zip_longest(
            iter_prediction_shard(left_path), iter_prediction_shard(right_path)
        ):
            if left is None or right is None:
                raise ValueError("paired prediction shard length mismatch")
            if left["row_id"] != right["row_id"] or left["gold_l1"] != right["gold_l1"]:
                raise ValueError("paired prediction rows are not aligned")
            gold = normalize_text(left["gold_l1"])
            left_pred = normalize_text(left["prediction_l1"])
            right_pred = normalize_text(right["prediction_l1"])
            transitions["gold=%s:%s->%s" % (gold, left_pred, right_pred)] += 1
            compared_rows += 1
            gold_pos = gold in positive
            left_pos = left_pred in positive
            right_pos = right_pred in positive
            if not gold_pos and left_pos and not right_pos:
                business_changes["fp_fixed"] += 1
            elif not gold_pos and not left_pos and right_pos:
                business_changes["new_fp"] += 1
            elif gold_pos and not left_pos and right_pos:
                business_changes["fn_fixed"] += 1
            elif gold_pos and left_pos and not right_pos:
                business_changes["new_fn"] += 1
            elif left_pos == right_pos:
                business_changes["binary_unchanged"] += 1
        common_shards.append(int(shard["shard_id"]))
    return {
        "status": (
            "complete"
            if len(common_shards) == int(dataset_manifest["shard_count"])
            else "partial"
        ),
        "compared_rows": compared_rows,
        "common_shards": len(common_shards),
        "business_changes": dict(sorted(business_changes.items())),
        "prediction_transitions": dict(transitions.most_common()),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-config", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument(
        "--population-stats",
        default="",
        help="Optional build stats used to add filtered-out users as default negatives.",
    )
    parser.add_argument(
        "--prompt",
        action="append",
        default=[],
        help="Prompt rules to evaluate, formatted as NAME=RULES_PATH; repeatable.",
    )
    parser.add_argument("--baseline-name", default="baseline")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--shard-size", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--tp-size", type=int, default=2)
    parser.add_argument("--gpu-mem", type=float, default=0.90)
    parser.add_argument("--max-model-len", type=int, default=16384)
    parser.add_argument(
        "--decode-mode",
        choices=("label_only", "explained"),
        default="label_only",
        help="label_only performs one short vLLM generation without retries.",
    )
    parser.add_argument("--label-max-tokens", type=int, default=2)
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--max-shards", type=int, default=0)
    parser.add_argument(
        "--evaluate-prompt",
        action="append",
        default=[],
        help="Restrict inference to named prompts while still aggregating all prompts.",
    )
    parser.add_argument("--badcase-sample-per-type", type=int, default=50)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--aggregate-only", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.prepare_only and args.aggregate_only:
        raise ValueError("--prepare-only and --aggregate-only are mutually exclusive")
    if (
        args.batch_size < 1
        or args.tp_size < 1
        or args.max_shards < 0
        or args.label_max_tokens < 1
    ):
        raise ValueError("invalid runtime size")
    decode_protocol = (
        "label_only_digit_v2_max%d" % args.label_max_tokens
        if args.decode_mode == "label_only"
        else "explained_json_v1_max128_retry512"
    )
    prompt_specs = parse_prompt_specs(args.prompt)
    prompt_names = [name for name, _ in prompt_specs]
    baseline_name = safe_name(args.baseline_name)
    if baseline_name not in prompt_names:
        raise ValueError("--baseline-name must match one --prompt name")
    evaluate_names = [safe_name(name) for name in args.evaluate_prompt]
    unknown_evaluate_names = sorted(set(evaluate_names) - set(prompt_names))
    if unknown_evaluate_names:
        raise ValueError(
            "--evaluate-prompt does not match --prompt: %s"
            % ", ".join(unknown_evaluate_names)
        )
    evaluate_name_set = set(evaluate_names or prompt_names)

    started = time.time()
    input_path = Path(args.input).resolve()
    task_config_path = Path(args.task_config).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    task = load_prompt_task(str(task_config_path))
    dataset_manifest = build_dataset_manifest(
        input_path,
        task_config_path,
        task,
        out_dir / "dataset_manifest.json",
        args.shard_size,
    )
    population_adjustment = load_population_adjustment(
        Path(args.population_stats).resolve() if args.population_stats else None,
        dataset_manifest,
    )

    manifests: Dict[str, Record] = {}
    rules_by_name: Dict[str, str] = {}
    for name, rules_path in prompt_specs:
        rules_text = rules_path.read_text(encoding="utf-8").strip()
        if not rules_text:
            raise ValueError("empty rules: %s" % rules_path)
        prompt_dir = out_dir / "prompts" / name
        manifests[name] = write_prompt_manifest(
            prompt_dir, name, rules_path, rules_text, decode_protocol
        )
        rules_by_name[name] = rules_text

    if args.prepare_only:
        print(json.dumps(dataset_manifest, ensure_ascii=False, indent=2))
        return 0

    selected_shards = list(dataset_manifest["shards"])
    if args.max_shards:
        selected_shards = selected_shards[: args.max_shards]
    pending = [
        (name, shard)
        for name, _ in prompt_specs
        if name in evaluate_name_set
        for shard in selected_shards
        if not completed_shard(
            out_dir / "prompts" / name,
            shard,
            manifests[name]["evaluation_sha256"],
        )
    ]

    if pending and not args.aggregate_only:
        from vllm import LLM, SamplingParams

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
        optimizer = PromptOptimizer(
            llm=llm,
            task=task,
            config=OptimizationConfig(
                rounds=1,
                batch_size=args.batch_size,
                valid_ratio=0.0,
                seed=42,
                n_candidates=1,
                out_dir=str(out_dir),
                objective_mode="metric",
                objective_metric="binary_f1",
            ),
            faq_retriever=None,
        )
        label_sampling_params = SamplingParams(
            max_tokens=args.label_max_tokens,
            temperature=0.0,
            top_p=1.0,
        )
        for name, rules_path in prompt_specs:
            if name not in evaluate_name_set:
                continue
            prompt_dir = out_dir / "prompts" / name
            for shard in selected_shards:
                if completed_shard(
                    prompt_dir, shard, manifests[name]["evaluation_sha256"]
                ):
                    print(
                        "[full-v1] prompt=%s shard=%05d already complete"
                        % (name, shard["shard_id"]),
                        flush=True,
                    )
                    continue
                print(
                    "[full-v1] prompt=%s shard=%05d rows=%d"
                    % (name, shard["shard_id"], shard["row_count"]),
                    flush=True,
                )
                rows = read_source_shard(input_path, shard, task)
                evaluate_prompt_shard(
                    optimizer,
                    rows,
                    rules_by_name[name],
                    prompt_dir,
                    manifests[name],
                    shard,
                    args.batch_size,
                    args.decode_mode,
                    label_sampling_params,
                )

    summaries: Dict[str, Record] = {}
    for name, _ in prompt_specs:
        summaries[name] = aggregate_prompt(
            out_dir / "prompts" / name,
            manifests[name],
            dataset_manifest,
            task.label_schema.l1_labels,
            task.label_schema.positive_l1_labels,
            args.badcase_sample_per_type,
        )
        summaries[name]["full_population_metrics"] = apply_population_adjustment(
            summaries[name]["metrics"], population_adjustment
        )

    comparisons: Dict[str, Record] = {}
    for name, _ in prompt_specs:
        if name == baseline_name:
            continue
        comparison = compare_prompt_predictions(
            out_dir / "prompts" / baseline_name,
            out_dir / "prompts" / name,
            manifests[baseline_name],
            manifests[name],
            dataset_manifest,
            task.label_schema.positive_l1_labels,
        )
        metric_keys = (
            "binary_precision",
            "binary_recall",
            "binary_f1",
            "false_positive_rate",
            "predicted_positive_rate",
        )
        comparison["query_observable_metric_delta"] = {
            key: round(
                float(summaries[name]["metrics"].get(key, 0.0))
                - float(summaries[baseline_name]["metrics"].get(key, 0.0)),
                8,
            )
            for key in metric_keys
        }
        comparisons["%s_vs_%s" % (name, baseline_name)] = comparison
    final = {
        "workflow": "full_v1_resumable_prompt_ab_eval",
        "holdout_policy": "final_evaluation_only_no_prompt_feedback",
        "dataset": {
            key: dataset_manifest[key]
            for key in (
                "source",
                "source_rows",
                "query_observable_rows",
                "skipped_empty_query",
                "label_distribution",
                "shard_count",
            )
        },
        "population_adjustment": population_adjustment,
        "baseline_name": baseline_name,
        "prompts": {
            name: {"manifest": manifests[name], **summaries[name]}
            for name in prompt_names
        },
        "paired_comparisons": comparisons,
        "elapsed_sec_this_invocation": round(time.time() - started, 3),
    }
    atomic_write_json(out_dir / "final_summary.json", final)
    print(json.dumps(final, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
