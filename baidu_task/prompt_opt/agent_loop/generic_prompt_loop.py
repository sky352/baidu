#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Generic prompt-optimization agent loop harness.

This module keeps the workflow task-agnostic:
- read source/P1 badcases and optional holdout/P2 guardrails
- curate representative FP/FN cases
- infer a narrow error signal from config-defined rules
- render one reversible prompt patch from config-defined templates
- optionally evaluate source and holdout through the existing PromptOptimizer/vLLM path

Task/domain knowledge belongs in config["agent_loop"], not in this file.
"""

import argparse
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

Record = Dict[str, Any]
PROMPT_OPT_DIR = Path(__file__).resolve().parents[1]

DEFAULT_AGENT_SCHEMAS: Dict[str, Sequence[str]] = {
    "curator": ("status", "selected_samples", "bucket_summary"),
    "hypothesis": ("status", "root_cause", "boundary_to_change", "expected_metric_effect"),
    "evidence": ("status", "supporting_cases", "counter_cases", "confidence"),
    "rule_patch": ("status", "patch_type", "target_boundary", "patch_text", "expected_effect", "rollback_condition"),
    "critic": ("status", "risk_cases", "recall_guard_cases", "risk_level"),
    "evaluator": ("status", "source_metrics", "holdout_metrics", "accept_decision"),
}


class TraceSpan:
    def __init__(self, agent_name: str, start_time: float, input_size: int = 0):
        self.agent_name = agent_name
        self.start_time = start_time
        self.end_time = 0.0
        self.status = "running"
        self.input_size = input_size
        self.output_size = 0
        self.issues: List[str] = []

    @property
    def duration_ms(self) -> float:
        if self.end_time <= 0:
            return 0.0
        return round((self.end_time - self.start_time) * 1000, 1)

    def to_dict(self) -> Record:
        return {
            "agent_name": self.agent_name,
            "status": self.status,
            "duration_ms": self.duration_ms,
            "input_size": self.input_size,
            "output_size": self.output_size,
            "issues": self.issues,
        }


class TraceRecorder:
    def __init__(self, round_id: str):
        self.round_id = round_id
        self.created_at = datetime.now().isoformat(timespec="seconds")
        self.spans: List[TraceSpan] = []

    def start(self, agent_name: str, input_payload: Any) -> TraceSpan:
        span = TraceSpan(
            agent_name=agent_name,
            start_time=time.time(),
            input_size=len(json.dumps(input_payload, ensure_ascii=False, default=str)),
        )
        self.spans.append(span)
        return span

    def end(self, span: TraceSpan, output_payload: Any, status: str = "success", issues: Optional[List[str]] = None) -> None:
        span.end_time = time.time()
        span.status = status
        span.output_size = len(json.dumps(output_payload, ensure_ascii=False, default=str))
        span.issues = issues or []

    def to_dict(self) -> Record:
        total = 0.0
        if self.spans:
            start = min(s.start_time for s in self.spans)
            end = max((s.end_time or s.start_time) for s in self.spans)
            total = round((end - start) * 1000, 1)
        return {
            "round_id": self.round_id,
            "created_at": self.created_at,
            "total_duration_ms": total,
            "success_count": sum(1 for s in self.spans if s.status == "success"),
            "error_count": sum(1 for s in self.spans if s.status == "error"),
            "spans": [s.to_dict() for s in self.spans],
        }


class OutputValidator:
    def __init__(self, schemas: Optional[Dict[str, Sequence[str]]] = None):
        self.schemas = schemas or DEFAULT_AGENT_SCHEMAS

    def validate(self, agent_name: str, output: Record) -> Tuple[bool, List[str]]:
        issues: List[str] = []
        if not isinstance(output, dict):
            return False, ["output_not_object"]
        for field_name in self.schemas.get(agent_name, ("status",)):
            if field_name not in output:
                issues.append("missing_field:%s" % field_name)
        if output.get("status") not in {"success", "skipped", "error"}:
            issues.append("invalid_status")
        return len(issues) == 0, issues


def parse_args(default_config: Optional[Path] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generic prompt agent loop harness")
    parser.add_argument("--config", default=str(default_config or ""))
    parser.add_argument("--round-id", default="", help="Round id, e.g. round_001. Auto-generated if empty.")
    parser.add_argument("--agent-backend", choices=["deterministic", "llm"], default="llm")
    parser.add_argument(
        "--candidate-family",
        default="auto",
        help="Patch family to evaluate. auto chooses the dominant source/P1 FP signal from config.",
    )
    parser.add_argument("--llm-temperature", type=float, default=0.2, help="Sampling temperature for llm backend.")
    parser.add_argument("--llm-top-p", type=float, default=0.9, help="Top-p for llm backend.")
    parser.add_argument("--llm-max-tokens", type=int, default=1600, help="Max tokens for llm backend agent responses.")
    parser.add_argument("--run-eval", action="store_true", help="Run vLLM evaluation on source and holdout.")
    parser.add_argument("--cuda-visible-devices", default="", help="Optional CUDA_VISIBLE_DEVICES override for metadata only.")
    return parser.parse_args()


def read_json(path: str, default: Any) -> Any:
    if not path or not os.path.exists(path):
        return default
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def read_jsonl(path: str) -> List[Record]:
    if not path or not os.path.exists(path):
        return []
    rows: List[Record] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                rows.append(obj)
    return rows


def read_text(path: str) -> str:
    if not path or not os.path.exists(path):
        return ""
    with open(path, "r", encoding="utf-8") as f:
        return f.read().strip()


def validate_config_paths(config: Record, run_eval: bool) -> None:
    missing: List[str] = []

    def require_path(label: str, path: str, required: bool = True) -> None:
        if not path:
            if required:
                missing.append(f"{label}:empty")
            return
        if not os.path.exists(path):
            missing.append(f"{label}:{path}")

    require_path("task_config", normalize_text(config.get("task_config")))
    require_path("current_rules", normalize_text(config.get("current_rules")))
    require_path("source.summary", normalize_text(config.get("source", {}).get("summary", "")))
    require_path("holdout.summary", normalize_text(config.get("holdout", {}).get("summary", "")))

    source_inputs = [
        normalize_text(config.get("source", {}).get("history_log", "")),
        normalize_text(config.get("source", {}).get("badcases", "")),
        normalize_text(config.get("source", {}).get("candidates", "")),
    ]
    if not any(path and os.path.exists(path) for path in source_inputs):
        missing.append("source.badcase_inputs:none_exist")
    for idx, path in enumerate(source_inputs):
        if path and not os.path.exists(path):
            missing.append(f"source.input_{idx}:{path}")

    holdout_inputs = [
        normalize_text(config.get("holdout", {}).get("badcases", "")),
        normalize_text(config.get("holdout", {}).get("candidates", "")),
    ]
    if not any(path and os.path.exists(path) for path in holdout_inputs):
        missing.append("holdout.badcase_inputs:none_exist")
    for idx, path in enumerate(holdout_inputs):
        if path and not os.path.exists(path):
            missing.append(f"holdout.input_{idx}:{path}")

    if run_eval:
        require_path("source.input", normalize_text(config.get("source", {}).get("input", "")))
        require_path("holdout.input", normalize_text(config.get("holdout", {}).get("input", "")))

    if missing:
        raise ValueError("Missing required prompt-opt artifacts: %s" % ", ".join(missing))


def write_json(path: Path, obj: Any) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def write_jsonl(path: Path, rows: Iterable[Record]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def write_text(path: Path, text: str) -> None:
    with path.open("w", encoding="utf-8") as f:
        f.write(text)


def normalize_text(value: Any) -> str:
    return str(value or "").strip()


def sample_hash(query: str, gold: str, pred: str) -> str:
    return hashlib.md5(("%s\t%s\t%s" % (gold, pred, query)).encode("utf-8")).hexdigest()[:12]


def ensure_list(value: Any) -> List[Any]:
    if isinstance(value, list):
        return value
    if isinstance(value, dict):
        for key in ("errors", "badcases", "items", "data", "regression_badcases"):
            if isinstance(value.get(key), list):
                return value[key]
    return []


def agent_loop_config(config: Record) -> Record:
    loop_cfg = config.get("agent_loop", {})
    return loop_cfg if isinstance(loop_cfg, dict) else {}


def normalize_badcase(raw: Record, stage: str, source_path: str) -> Optional[Record]:
    query = normalize_text(raw.get("query") or raw.get("q") or raw.get("text"))
    gold = normalize_text(raw.get("gold") or raw.get("gt") or raw.get("gold_l1") or raw.get("label"))
    pred = normalize_text(raw.get("pred") or raw.get("prediction") or raw.get("prediction_l1") or raw.get("prev_pred"))
    if not query or not gold or not pred or gold == pred:
        return None
    return {
        "sample_id": raw.get("sample_id") or sample_hash(query, gold, pred),
        "query": query,
        "gold": gold,
        "pred": pred,
        "type": normalize_text(raw.get("type") or raw.get("err_type") or raw.get("error_type") or "classification_error"),
        "trigger_tags": raw.get("trigger_tags") if isinstance(raw.get("trigger_tags"), list) else [],
        "model_reason": normalize_text(raw.get("raw_snippet") or raw.get("raw_output") or raw.get("reason")),
        "stage": stage,
        "source_path": source_path,
    }


def load_history_badcases(path: str, stage: str) -> List[Record]:
    events = read_json(path, [])
    if not isinstance(events, list):
        return []
    rows: List[Record] = []
    for event in events:
        if not isinstance(event, dict):
            continue
        for key in ("regression_badcases", "badcases", "recent_badcases"):
            for item in ensure_list(event.get(key)):
                if isinstance(item, dict):
                    row = normalize_badcase(item, stage, path)
                    if row:
                        rows.append(row)
    return rows


def load_flat_badcases(path: str, stage: str) -> List[Record]:
    if not path:
        return []
    data = read_json(path, None) if path.endswith(".json") else read_jsonl(path)
    rows: List[Record] = []
    for item in ensure_list(data):
        if isinstance(item, dict):
            row = normalize_badcase(item, stage, path)
            if row:
                rows.append(row)
    return rows


def load_candidate_evidence(path: str, stage: str) -> List[Record]:
    rows: List[Record] = []
    for candidate in read_jsonl(path):
        for item in candidate.get("evidence") or []:
            if not isinstance(item, dict):
                continue
            row = normalize_badcase(item, stage, path)
            if row:
                row["candidate_question"] = candidate.get("question", "")
                rows.append(row)
    return rows


def dedupe_rows(rows: Iterable[Record]) -> List[Record]:
    seen = set()
    out: List[Record] = []
    for row in rows:
        sig = (row.get("query"), row.get("gold"), row.get("pred"))
        if sig in seen:
            continue
        seen.add(sig)
        out.append(row)
    return out


def bucket_name(row: Record, config: Record) -> str:
    labels = agent_loop_config(config).get("labels", {})
    negative_label = normalize_text(labels.get("negative", "0"))
    positive_label = normalize_text(labels.get("positive", "1"))
    if row.get("gold") == negative_label and row.get("pred") == positive_label:
        return "hard_negative_fp"
    if row.get("gold") == positive_label and row.get("pred") == negative_label:
        return "missed_positive_fn"
    return "other_error"


def classify_category(query: str, trigger_tags: Any, config: Record) -> Tuple[str, str, List[str]]:
    loop_cfg = agent_loop_config(config)
    q = normalize_text(query).lower()
    for item in loop_cfg.get("category_patterns", []):
        if not isinstance(item, dict):
            continue
        name = normalize_text(item.get("name") or item.get("category"))
        title = normalize_text(item.get("title") or name)
        terms = [normalize_text(x) for x in item.get("terms", []) if normalize_text(x)]
        hits = [term for term in terms if term.lower() in q]
        if name and hits:
            return name, title, hits[:8]
    tag_text = "/".join(normalize_text(x) for x in (trigger_tags or []) if normalize_text(x))
    for item in loop_cfg.get("tag_fallbacks", []):
        if not isinstance(item, dict):
            continue
        tag_terms = [normalize_text(x) for x in item.get("terms", []) if normalize_text(x)]
        if any(term in tag_text for term in tag_terms):
            name = normalize_text(item.get("name") or "tag_signal_other")
            title = normalize_text(item.get("title") or name)
            return name, title, []
    return "other", "other", []


def enrich_rows(rows: Sequence[Record], config: Record) -> List[Record]:
    out: List[Record] = []
    for row in rows:
        category, title, hits = classify_category(row.get("query", ""), row.get("trigger_tags"), config)
        y = dict(row)
        y["category"] = category
        y["category_title"] = title
        y["matched_terms"] = hits
        y["bucket"] = bucket_name(y, config)
        out.append(y)
    return out


def rank_sample(row: Record) -> Tuple[int, int, str]:
    reason = normalize_text(row.get("model_reason"))
    query = normalize_text(row.get("query"))
    return (-len(reason), -len(query), query)


def count_query_lines(query: str) -> int:
    return len([line for line in normalize_text(query).splitlines() if line.strip()])


def has_any(text: str, terms: Sequence[str]) -> bool:
    lowered = normalize_text(text).lower()
    return any(normalize_text(term).lower() in lowered for term in terms if normalize_text(term))


def signal_group_matches(row: Record, group: Record) -> bool:
    field = normalize_text(group.get("field", "query"))
    terms = [normalize_text(x) for x in group.get("terms", []) if normalize_text(x)]
    return has_any(row.get(field, ""), terms)


def signal_matches(row: Record, signal: Record) -> bool:
    bucket = normalize_text(signal.get("bucket"))
    if bucket and row.get("bucket") != bucket:
        return False
    category_in = signal.get("category_in")
    if isinstance(category_in, list) and category_in and row.get("category") not in category_in:
        return False
    max_lines = signal.get("max_query_lines")
    if max_lines is not None:
        try:
            if count_query_lines(row.get("query", "")) > int(max_lines):
                return False
        except (TypeError, ValueError):
            return False
    for group in signal.get("require_any", []):
        if isinstance(group, dict) and not signal_group_matches(row, group):
            return False
    for group in signal.get("forbid_any", []):
        if isinstance(group, dict) and signal_group_matches(row, group):
            return False
    return True


def infer_error_signals(row: Record, config: Record) -> List[str]:
    signals: List[str] = []
    for signal in agent_loop_config(config).get("signals", []):
        if not isinstance(signal, dict):
            continue
        name = normalize_text(signal.get("name"))
        if name and signal_matches(row, signal):
            signals.append(name)
    fallback = normalize_text(agent_loop_config(config).get("fallback_signal", "generic_boundary_error"))
    return signals or [fallback]


def attach_error_signals(rows: Sequence[Record], config: Record) -> List[Record]:
    out: List[Record] = []
    for row in rows:
        y = dict(row)
        y["error_signals"] = infer_error_signals(y, config)
        y["query_line_count"] = count_query_lines(y.get("query", ""))
        out.append(y)
    return out


def signal_summary(rows: Sequence[Record]) -> List[Record]:
    signal_to_rows: Dict[str, List[Record]] = defaultdict(list)
    for row in rows:
        for signal in row.get("error_signals", []):
            signal_to_rows[signal].append(row)
    out: List[Record] = []
    for signal, items in sorted(signal_to_rows.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        out.append({
            "signal": signal,
            "count": len(items),
            "fp_count": sum(1 for x in items if x.get("bucket") == "hard_negative_fp"),
            "fn_count": sum(1 for x in items if x.get("bucket") == "missed_positive_fn"),
            "sample_ids": [x.get("sample_id") for x in sorted(items, key=rank_sample)[:6]],
        })
    return out


def collect_source_rows(config: Record) -> List[Record]:
    source = config.get("source", {})
    rows: List[Record] = []
    rows.extend(load_history_badcases(source.get("history_log", ""), "source_history"))
    rows.extend(load_flat_badcases(source.get("badcases", ""), "source_badcases"))
    rows.extend(load_candidate_evidence(source.get("candidates", ""), "source_candidates"))
    return attach_error_signals(enrich_rows(dedupe_rows(rows), config), config)


def collect_holdout_rows(config: Record) -> List[Record]:
    holdout = config.get("holdout", {})
    rows: List[Record] = []
    rows.extend(load_flat_badcases(holdout.get("badcases", ""), "holdout_badcases"))
    rows.extend(load_candidate_evidence(holdout.get("candidates", ""), "holdout_candidates"))
    return attach_error_signals(enrich_rows(dedupe_rows(rows), config), config)


def summarize_buckets(rows: Sequence[Record]) -> List[Record]:
    buckets: Dict[Tuple[str, str], List[Record]] = defaultdict(list)
    for row in rows:
        buckets[(row.get("bucket", ""), row.get("category", ""))].append(row)
    output: List[Record] = []
    for (bucket, category), items in sorted(buckets.items(), key=lambda kv: (-len(kv[1]), kv[0][0], kv[0][1])):
        top_terms = Counter(term for item in items for term in item.get("matched_terms", [])).most_common(12)
        output.append({
            "bucket": bucket,
            "category": category,
            "category_title": items[0].get("category_title", category) if items else category,
            "count": len(items),
            "top_terms": dict(top_terms),
            "sample_ids": [x.get("sample_id") for x in sorted(items, key=rank_sample)[:5]],
        })
    return output


def select_samples(rows: Sequence[Record], max_per_category: int, max_fn_samples: int) -> List[Record]:
    fp_groups: Dict[str, List[Record]] = defaultdict(list)
    fn_items: List[Record] = []
    for row in rows:
        if row.get("bucket") == "hard_negative_fp":
            fp_groups[row.get("category", "other")].append(row)
        elif row.get("bucket") == "missed_positive_fn":
            fn_items.append(row)
    selected: List[Record] = []
    for _, items in sorted(fp_groups.items(), key=lambda kv: -len(kv[1])):
        selected.extend(sorted(items, key=rank_sample)[:max_per_category])
    selected.extend(sorted(fn_items, key=rank_sample)[:max_fn_samples])
    return selected


def compact_metrics_for_prompt(metrics: Record) -> Record:
    keep = [
        "total", "binary_precision", "binary_recall", "binary_f1", "lift",
        "tp", "fp", "fn", "tn", "binary_positive_rate", "pred_positive_rate",
        "gt_distribution", "pred_distribution",
    ]
    return {k: metrics.get(k) for k in keep if k in metrics}


def compact_row_for_prompt(row: Record) -> Record:
    keep = [
        "sample_id", "bucket", "category", "category_title", "query", "gold", "pred",
        "type", "trigger_tags", "model_reason", "matched_terms", "error_signals", "query_line_count",
    ]
    return {k: row.get(k) for k in keep if row.get(k) not in (None, "", [], {})}


def compact_rows_for_prompt(rows: Sequence[Record], limit: int = 80) -> List[Record]:
    return [compact_row_for_prompt(row) for row in list(rows)[:limit]]


def safe_list(value: Any) -> List[Any]:
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    return []


def safe_dict_list(value: Any) -> List[Record]:
    items = safe_list(value)
    return [item for item in items if isinstance(item, dict)]


def json_for_prompt(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2, default=str)


def llm_stage_instruction(agent_name: str) -> str:
    base = (
        "你在一个通用 prompt 优化闭环中工作。只允许根据 source/P1 的 badcase、当前规则和上游阶段输出做诊断；"
        "holdout/P2 只能用于最后确定性评估，不能用于生成或优化补丁。"
        "主指标是 binary_precision、binary_recall、binary_f1 和 lift，不要围绕 accuracy 做判断。"
        "输出必须是一个 JSON object，不能输出 Markdown 或解释性正文。"
    )
    if agent_name == "curator":
        return base + (
            "\n你的角色是 curator：自主阅读 source_rows，归纳错误簇，选择少量最能代表边界问题的样本。"
            "不要只按预置关键词或计数筛样本；要同时保留会压 precision 的 FP 和会伤 recall 的 FN。"
            "JSON 必须包含 status、selected_samples、bucket_summary、signal_summary、sampling_reason。"
            "selected_samples 应直接来自 source_rows，可保留关键字段。"
        )
    if agent_name == "hypothesis":
        return base + (
            "\n你的角色是 hypothesis：根据 curator 输出自主判断根因和应该改哪条边界。"
            "不要从固定模板里机械选择；如果多个错误信号互相牵制，要明确说明为什么只改一个小边界。"
            "JSON 必须包含 status、root_cause、boundary_to_change、expected_metric_effect，"
            "可额外包含 patch_family、source_fp_clusters、source_fn_clusters、risk_summary。"
        )
    if agent_name == "evidence":
        return base + (
            "\n你的角色是 evidence：从已选择样本中挑出支持当前假设的样本和会被误伤的反例。"
            "支持样本必须说明为什么能提升 precision；反例必须保护 recall。"
            "JSON 必须包含 status、supporting_cases、counter_cases、confidence、evidence_note。"
        )
    if agent_name == "rule_patch":
        return base + (
            "\n你的角色是 rule_patch：基于 hypothesis 和 evidence 自主写一个最小、可回滚的 prompt 补丁。"
            "不要直接复用配置里的固定 patch_text；可以参考任务背景，但补丁文本必须由你根据样本重新生成。"
            "补丁要同时包含收紧 FP 的条件和不误伤 TP 的召回保护，避免单边压低 predicted positive rate。"
            "JSON 必须包含 status、patch_type、target_boundary、patch_text、expected_effect、rollback_condition。"
        )
    if agent_name == "critic":
        return base + (
            "\n你的角色是 critic：对补丁做反例审查，找出会导致 recall 下跌或 label/reason 不一致的风险。"
            "如果补丁过窄、过宽或不可验证，要明确指出并给出召回保护文字。"
            "JSON 必须包含 status、risk_cases、recall_guard_cases、risk_level、critic_note。"
        )
    return base


def llm_task_background(config: Record) -> Record:
    loop_cfg = agent_loop_config(config)
    return {
        "task_name": config.get("task_name", ""),
        "labels": loop_cfg.get("labels", {}),
        "acceptance": config.get("acceptance", {}),
        "selection": config.get("selection", {}),
        "hints": {
            "sampling_reason": loop_cfg.get("sampling_reason", ""),
            "evidence_note": loop_cfg.get("evidence_note", ""),
            "default_root_cause": loop_cfg.get("default_root_cause", ""),
            "critic_note": loop_cfg.get("critic_note", ""),
        },
    }


def build_llm_agent_prompt(agent_name: str, context: Record, outputs: Record) -> str:
    payload = {
        "agent_name": agent_name,
        "objective": {
            "primary_metrics": ["binary_precision", "binary_recall", "binary_f1", "lift"],
            "holdout_usage": "validation_only_do_not_tune_on_holdout",
            "acceptance": context.get("config", {}).get("acceptance", {}),
        },
        "background": llm_task_background(context.get("config", {})),
        "baseline_source_metrics": compact_metrics_for_prompt(context.get("baseline_source_metrics", {})),
        "baseline_holdout_metrics": compact_metrics_for_prompt(context.get("baseline_holdout_metrics", {})),
        "current_rules": context.get("base_rules", ""),
        "source_rows": compact_rows_for_prompt(context.get("source_rows", [])),
        "previous_outputs": outputs,
    }
    return "%s\n\n输入数据如下：\n%s\n\n只输出严格 JSON。" % (
        llm_stage_instruction(agent_name),
        json_for_prompt(payload),
    )


def call_llm_agent_json(llm: Any, prompt: str, args: argparse.Namespace) -> Tuple[Record, str]:
    sys.path.insert(0, str(PROMPT_OPT_DIR))
    from prompt_optimizer import parse_model_json, safe_generate_batch

    raw = safe_generate_batch(
        llm=llm,
        prompts=[prompt],
        init_max_tokens=max(256, int(getattr(args, "llm_max_tokens", 1600))),
        temperature=float(getattr(args, "llm_temperature", 0.2)),
        top_p=float(getattr(args, "llm_top_p", 0.9)),
        max_limit=max(512, int(getattr(args, "llm_max_tokens", 1600)) * 2),
    )[0]
    parsed = parse_model_json(raw)
    return (parsed if isinstance(parsed, dict) else {}), raw


def build_agent_llm(config: Record) -> Any:
    sys.path.insert(0, str(PROMPT_OPT_DIR))
    from vllm import LLM

    runtime = config.get("runtime", {})
    return LLM(
        model=config["model_path"],
        trust_remote_code=True,
        dtype="bfloat16",
        gpu_memory_utilization=float(runtime.get("gpu_memory_utilization", 0.9)),
        tensor_parallel_size=int(runtime.get("tp_size", 2)),
        enable_prefix_caching=True,
        max_model_len=int(runtime.get("max_model_len", 32768)),
        enforce_eager=bool(runtime.get("enforce_eager", True)),
        max_num_seqs=1,
    )


def run_llm_agent(agent_name: str, context: Record, outputs: Record, args: argparse.Namespace, llm: Any) -> Record:
    prompt = build_llm_agent_prompt(agent_name, context, outputs)
    parsed, raw = call_llm_agent_json(llm, prompt, args)
    result = dict(parsed)
    if not normalize_text(result.get("status")):
        result["status"] = "success"
    result["backend_used"] = "llm"
    result["llm_raw_chars"] = len(raw)
    return result


def curator_agent(context: Record) -> Record:
    rows = context["source_rows"]
    selection_cfg = context["config"].get("selection", {})
    selected = select_samples(
        rows,
        max_per_category=int(selection_cfg.get("max_per_category", 8)),
        max_fn_samples=int(selection_cfg.get("max_fn_samples", 16)),
    )
    return {
        "status": "success",
        "selected_samples": selected,
        "bucket_summary": summarize_buckets(rows),
        "signal_summary": signal_summary(rows),
        "sampling_reason": agent_loop_config(context["config"]).get(
            "sampling_reason",
            "Select representative source/P1 FP hard negatives and FN recall guards for one minimal prompt patch.",
        ),
    }


def patch_family_map(config: Record) -> Dict[str, Record]:
    families = agent_loop_config(config).get("patch_families", [])
    out: Dict[str, Record] = {}
    for item in families:
        if isinstance(item, dict):
            name = normalize_text(item.get("name"))
            if name:
                out[name] = item
    return out


def patch_family_boundary(config: Record, signal: str) -> str:
    family = patch_family_map(config).get(signal, {})
    return normalize_text(family.get("target_boundary") or family.get("title") or signal or "generic_boundary_error")


def choose_patch_family(context: Record, curator: Record) -> Tuple[str, str]:
    override = normalize_text(context.get("candidate_family")) or "auto"
    config = context["config"]
    families = patch_family_map(config)
    fallback = normalize_text(agent_loop_config(config).get("fallback_signal", "generic_boundary_error"))
    if override and override != "auto":
        return override, patch_family_boundary(config, override)
    summaries = curator.get("signal_summary", [])
    fp_signals = [x for x in summaries if int(x.get("fp_count", 0) or 0) > 0]
    if not fp_signals:
        return fallback, patch_family_boundary(config, fallback)
    for item in sorted(fp_signals, key=lambda x: (-int(x.get("fp_count", 0) or 0), x.get("signal", ""))):
        signal = normalize_text(item.get("signal"))
        if signal in families:
            return signal, patch_family_boundary(config, signal)
    signal = normalize_text(fp_signals[0].get("signal") or fallback)
    return signal, patch_family_boundary(config, signal)


def hypothesis_agent(context: Record, curator: Record) -> Record:
    summary = safe_dict_list(curator.get("bucket_summary", []))
    fp_items = [x for x in summary if x.get("bucket") == "hard_negative_fp"]
    fn_items = [x for x in summary if x.get("bucket") == "missed_positive_fn"]
    patch_family, boundary = choose_patch_family(context, curator)
    family = patch_family_map(context["config"]).get(patch_family, {})
    loop_cfg = agent_loop_config(context["config"])
    return {
        "status": "success",
        "root_cause": normalize_text(family.get("root_cause") or loop_cfg.get("default_root_cause") or "Source/P1 badcases show one repeated prompt boundary error. Make one narrow reversible patch instead of rewriting the whole prompt."),
        "boundary_to_change": boundary,
        "patch_family": patch_family,
        "expected_metric_effect": family.get("expected_effect") or {"precision": "up", "recall": "flat_or_small_down", "f1": "up_if_guard_holds"},
        "source_fp_clusters": fp_items[:5],
        "source_fn_clusters": fn_items[:3],
        "signal_summary": safe_list(curator.get("signal_summary", []))[:8],
    }


def evidence_agent(context: Record, curator: Record, hypothesis: Record) -> Record:
    selected = safe_dict_list(curator.get("selected_samples", []))
    patch_family = hypothesis.get("patch_family", agent_loop_config(context["config"]).get("fallback_signal", "generic_boundary_error"))
    supporting = [
        x for x in selected
        if x.get("bucket") == "hard_negative_fp" and patch_family in safe_list(x.get("error_signals", []))
    ]
    if not supporting:
        supporting = [x for x in selected if x.get("bucket") == "hard_negative_fp"][:12]
    counter = [x for x in selected if x.get("bucket") == "missed_positive_fn"][:8]
    confidence = 0.78 if len(supporting) >= 3 else 0.62 if supporting else 0.4
    return {
        "status": "success",
        "supporting_cases": supporting[:12],
        "counter_cases": counter,
        "confidence": confidence,
        "evidence_note": agent_loop_config(context["config"]).get(
            "evidence_note",
            "Use source/P1 support cases to change one FP pattern; keep FN cases as recall guards.",
        ),
    }


def build_patch_text(config: Record, patch_family: str) -> str:
    family = patch_family_map(config).get(patch_family, {})
    patch_text = normalize_text(family.get("patch_text"))
    if patch_text:
        return patch_text
    fallback = patch_family_map(config).get(agent_loop_config(config).get("fallback_signal", "generic_boundary_error"), {})
    return normalize_text(fallback.get("patch_text") or "Add a minimal boundary clarification based on the dominant source/P1 false-positive pattern.")


def rule_patch_agent(context: Record, hypothesis: Record, evidence: Record) -> Record:
    config = context["config"]
    patch_family = hypothesis.get("patch_family", agent_loop_config(config).get("fallback_signal", "generic_boundary_error"))
    family = patch_family_map(config).get(patch_family, {})
    return {
        "status": "success",
        "patch_type": normalize_text(family.get("patch_type") or "minimal_reversible_boundary_patch"),
        "target_boundary": hypothesis.get("boundary_to_change", patch_family_boundary(config, patch_family)),
        "patch_family": patch_family,
        "patch_text": build_patch_text(config, patch_family),
        "expected_effect": family.get("expected_effect") or {"precision": "up", "recall": "flat_or_small_down"},
        "rollback_condition": normalize_text(family.get("rollback_condition") or "Reject if holdout precision/F1 does not improve or recall drops below the configured guardrail."),
    }


def critic_agent(context: Record, patch: Record, evidence: Record) -> Record:
    counter_cases = safe_dict_list(evidence.get("counter_cases", []))
    supporting = safe_dict_list(evidence.get("supporting_cases", []))
    risk_level = "medium" if len(counter_cases) >= len(supporting) else "low"
    loop_cfg = agent_loop_config(context["config"])
    return {
        "status": "success",
        "risk_level": risk_level,
        "risk_cases": counter_cases[:6],
        "recall_guard_cases": counter_cases[:8],
        "critic_note": normalize_text(loop_cfg.get("critic_note") or "Keep explicit positive-intent recall guards while applying the narrow boundary patch."),
    }


def render_rules(base_rules: str, patch: Record, critic: Record, config: Record) -> str:
    loop_cfg = agent_loop_config(config)
    patch_text = normalize_text(patch.get("patch_text"))
    critic_note = normalize_text(critic.get("critic_note"))
    patch_title = normalize_text(loop_cfg.get("patch_section_title") or "【5. 本轮候选补丁】")
    critic_title = normalize_text(loop_cfg.get("critic_section_title") or "【6. 召回保护】")
    parts = [base_rules.strip(), "", patch_title, patch_text]
    if critic_note:
        parts.extend(["", critic_title, critic_note])
    return "\n".join(parts).strip() + "\n"


def metric_value(metrics: Record, name: str) -> float:
    try:
        return float(metrics.get(name, 0.0))
    except (TypeError, ValueError):
        return 0.0


def pred_positive_rate(metrics: Record) -> float:
    total = metric_value(metrics, "total")
    pred_dist = metrics.get("pred_distribution", {}) if isinstance(metrics.get("pred_distribution"), dict) else {}
    pred_pos = float(pred_dist.get("1", 0) or 0)
    return pred_pos / total if total else 0.0


def positive_base_rate(metrics: Record) -> float:
    total = metric_value(metrics, "total")
    gt_dist = metrics.get("gt_distribution", {}) if isinstance(metrics.get("gt_distribution"), dict) else {}
    positives = float(gt_dist.get("1", 0) or 0)
    return positives / total if total else 0.0


def enrich_derived_metrics(metrics: Record) -> Record:
    if not isinstance(metrics, dict):
        return {}
    out = dict(metrics)
    base_rate = positive_base_rate(out)
    precision = metric_value(out, "binary_precision")
    out["binary_positive_rate"] = round(base_rate, 6)
    out["pred_positive_rate"] = round(pred_positive_rate(out), 6)
    out["lift"] = round(precision / base_rate, 6) if base_rate else 0.0
    return out


def acceptance_decision(config: Record, baseline_holdout: Record, candidate_holdout: Record) -> Record:
    rules = config.get("acceptance", {})
    base_p = metric_value(baseline_holdout, "binary_precision")
    base_r = metric_value(baseline_holdout, "binary_recall")
    base_f1 = metric_value(baseline_holdout, "binary_f1")
    cand_p = metric_value(candidate_holdout, "binary_precision")
    cand_r = metric_value(candidate_holdout, "binary_recall")
    cand_f1 = metric_value(candidate_holdout, "binary_f1")
    base_rate = pred_positive_rate(baseline_holdout)
    cand_rate = pred_positive_rate(candidate_holdout)

    checks = {
        "precision_gain_ok": cand_p >= base_p + float(rules.get("min_holdout_precision_gain", 0.02)),
        "recall_guard_ok": cand_r >= base_r * float(rules.get("min_holdout_recall_ratio", 0.7)),
        "f1_ok": cand_f1 >= base_f1 + float(rules.get("min_holdout_f1_gain", 0.0)),
        "pred_positive_rate_ok": cand_rate <= base_rate * float(rules.get("max_holdout_pred_positive_rate_ratio", 1.0)),
    }
    accepted = all(checks.values())
    return {
        "accepted": accepted,
        "checks": checks,
        "baseline": {
            "precision": base_p,
            "recall": base_r,
            "f1": base_f1,
            "pred_positive_rate": round(base_rate, 6),
        },
        "candidate": {
            "precision": cand_p,
            "recall": cand_r,
            "f1": cand_f1,
            "pred_positive_rate": round(cand_rate, 6),
        },
        "reject_reason": "" if accepted else ",".join(k for k, ok in checks.items() if not ok),
    }


def load_baseline_metrics(config: Record) -> Tuple[Record, Record]:
    source_summary = read_json(config.get("source", {}).get("summary", ""), {})
    holdout_summary = read_json(config.get("holdout", {}).get("summary", ""), {})

    def extract_metrics(summary: Record, keys: Sequence[str]) -> Record:
        if not isinstance(summary, dict):
            return {}
        for key in keys:
            value = summary.get(key)
            if isinstance(value, dict) and value:
                return value
        baseline = summary.get("baseline")
        if isinstance(baseline, dict):
            for key in keys:
                value = baseline.get(key)
                if isinstance(value, dict) and value:
                    return value
        return {}

    source_metrics = extract_metrics(source_summary, ("selected_dev_metrics", "best_valid_metrics", "dev_metrics", "metrics"))
    holdout_metrics = extract_metrics(
        holdout_summary,
        ("selected_holdout_metrics", "holdout_metrics", "baseline_holdout_metrics", "best_valid_metrics", "dev_metrics", "metrics"),
    )
    if not source_metrics:
        raise ValueError("Could not load source metrics from %s" % config.get("source", {}).get("summary", ""))
    if not holdout_metrics:
        raise ValueError("Could not load holdout metrics from %s" % config.get("holdout", {}).get("summary", ""))
    return enrich_derived_metrics(source_metrics), enrich_derived_metrics(holdout_metrics)


def evaluate_candidate(config: Record, rules_path: Path, round_dir: Path) -> Record:
    sys.path.insert(0, str(PROMPT_OPT_DIR))
    from vllm import LLM
    from prompt_optimizer import OptimizationConfig, PromptOptimizer
    from task_config import load_prompt_task

    runtime = config.get("runtime", {})
    task = load_prompt_task(config["task_config"])
    opt_config = OptimizationConfig(
        rounds=0,
        batch_size=int(runtime.get("batch_size", 512)),
        valid_ratio=0.0,
        out_dir=str(round_dir),
        objective_mode="fbeta",
        objective_beta=1.0,
    )
    llm = LLM(
        model=config["model_path"],
        trust_remote_code=True,
        dtype="bfloat16",
        gpu_memory_utilization=float(runtime.get("gpu_memory_utilization", 0.9)),
        tensor_parallel_size=int(runtime.get("tp_size", 2)),
        enable_prefix_caching=True,
        max_model_len=int(runtime.get("max_model_len", 32768)),
        enforce_eager=bool(runtime.get("enforce_eager", True)),
        max_num_seqs=int(runtime.get("max_num_seqs", runtime.get("batch_size", 512))),
    )
    optimizer = PromptOptimizer(llm=llm, task=task, config=opt_config, faq_retriever=None)
    rules = read_text(str(rules_path))
    source_data = optimizer.load_data(config["source"]["input"])
    holdout_data = optimizer.load_data(config["holdout"]["input"])
    source_metrics, source_badcases, source_results, _ = optimizer.run_eval_collect_badcases(source_data, rules, return_pred_map=True)
    holdout_metrics, holdout_badcases, holdout_results, _ = optimizer.run_eval_collect_badcases(holdout_data, rules, return_pred_map=True)
    source_metrics = enrich_derived_metrics(source_metrics)
    holdout_metrics = enrich_derived_metrics(holdout_metrics)
    write_json(round_dir / "source_badcases.json", source_badcases)
    write_json(round_dir / "holdout_badcases.json", holdout_badcases)
    write_jsonl(round_dir / "source_predictions.jsonl", source_results)
    write_jsonl(round_dir / "holdout_predictions.jsonl", holdout_results)
    return {
        "status": "success",
        "source_metrics": source_metrics,
        "holdout_metrics": holdout_metrics,
        "source_badcase_count": len(source_badcases),
        "holdout_badcase_count": len(holdout_badcases),
    }


def next_round_id(out_root: Path) -> str:
    out_root.mkdir(parents=True, exist_ok=True)
    max_num = 0
    for child in out_root.iterdir():
        if child.is_dir():
            m = re.match(r"round_(\d+)$", child.name)
            if m:
                max_num = max(max_num, int(m.group(1)))
    return "round_%03d" % (max_num + 1)


def run_loop(config: Record, args: argparse.Namespace) -> Record:
    validate_config_paths(config, run_eval=bool(args.run_eval))
    out_root = Path(config.get("out_root") or PROMPT_OPT_DIR / "agent_loop_out")
    round_id = args.round_id or next_round_id(out_root)
    round_dir = out_root / round_id
    round_dir.mkdir(parents=True, exist_ok=True)
    trace = TraceRecorder(round_id=round_id)
    validator = OutputValidator()
    base_rules = read_text(config["current_rules"])
    source_rows = collect_source_rows(config)
    holdout_rows = collect_holdout_rows(config)
    if not source_rows:
        raise ValueError("No source badcases were loaded; check source.history_log/source.badcases/source.candidates")
    if not holdout_rows:
        raise ValueError("No holdout badcases were loaded; check holdout.badcases/holdout.candidates")
    base_source_metrics, base_holdout_metrics = load_baseline_metrics(config)

    context: Record = {
        "config": config,
        "round_id": round_id,
        "candidate_family": args.candidate_family,
        "source_rows": source_rows,
        "holdout_rows": holdout_rows,
        "base_rules": base_rules,
        "base_rules_chars": len(base_rules),
        "baseline_source_metrics": base_source_metrics,
        "baseline_holdout_metrics": base_holdout_metrics,
    }

    outputs: Record = {}
    schedule = ["curator", "hypothesis", "evidence", "rule_patch", "critic"]
    deterministic_agent_funcs = {
        "curator": lambda: curator_agent(context),
        "hypothesis": lambda: hypothesis_agent(context, outputs["curator"]),
        "evidence": lambda: evidence_agent(context, outputs["curator"], outputs["hypothesis"]),
        "rule_patch": lambda: rule_patch_agent(context, outputs["hypothesis"], outputs["evidence"]),
        "critic": lambda: critic_agent(context, outputs["rule_patch"], outputs["evidence"]),
    }
    agent_llm = build_agent_llm(config) if args.agent_backend == "llm" else None

    for agent_name in schedule:
        span = trace.start(agent_name, {"available_keys": list(outputs.keys()), "round_id": round_id, "backend": args.agent_backend})
        try:
            if args.agent_backend == "llm":
                result = run_llm_agent(agent_name, context, outputs, args, agent_llm)
                ok, issues = validator.validate(agent_name, result)
                if not ok:
                    fallback = deterministic_agent_funcs[agent_name]()
                    fallback["backend_used"] = "deterministic_fallback"
                    fallback["llm_validation_issues"] = issues
                    result = fallback
                    ok, issues = validator.validate(agent_name, result)
                    issues = issues + ["llm_fallback_used"]
            else:
                result = deterministic_agent_funcs[agent_name]()
                result["backend_used"] = "deterministic"
                ok, issues = validator.validate(agent_name, result)
            status = "success" if ok else "error"
            outputs[agent_name] = result
            trace.end(span, result, status=status, issues=issues)
            if not ok:
                break
        except Exception as exc:
            result = {"status": "error", "error": str(exc)}
            outputs[agent_name] = result
            trace.end(span, result, status="error", issues=[str(exc)])
            break

    selected_samples = outputs.get("curator", {}).get("selected_samples", [])
    write_jsonl(round_dir / "curated_samples.jsonl", selected_samples)
    write_json(round_dir / "patch.json", {
        "hypothesis": outputs.get("hypothesis", {}),
        "evidence": outputs.get("evidence", {}),
        "rule_patch": outputs.get("rule_patch", {}),
        "critic": outputs.get("critic", {}),
    })
    candidate_rules = render_rules(base_rules, outputs.get("rule_patch", {}), outputs.get("critic", {}), config)
    rules_path = round_dir / "rules_candidate.txt"
    write_text(rules_path, candidate_rules)

    evaluator_result: Record = {
        "status": "skipped",
        "source_metrics": {},
        "holdout_metrics": {},
        "accept_decision": {"accepted": False, "reject_reason": "eval_not_run"},
    }
    if args.run_eval:
        span = trace.start("evaluator", {"rules_path": str(rules_path), "run_eval": True})
        try:
            evaluator_result = evaluate_candidate(config, rules_path, round_dir)
            decision = acceptance_decision(config, base_holdout_metrics, evaluator_result.get("holdout_metrics", {}))
            evaluator_result["accept_decision"] = decision
            ok, issues = validator.validate("evaluator", evaluator_result)
            trace.end(span, evaluator_result, status="success" if ok else "error", issues=issues)
        except Exception as exc:
            evaluator_result = {
                "status": "error",
                "source_metrics": {},
                "holdout_metrics": {},
                "accept_decision": {"accepted": False, "reject_reason": str(exc)},
            }
            trace.end(span, evaluator_result, status="error", issues=[str(exc)])
    outputs["evaluator"] = evaluator_result

    write_json(round_dir / "eval_summary.json", evaluator_result)
    write_json(round_dir / "trace.json", trace.to_dict())

    manifest = {
        "workflow": "generic_prompt_agent_loop",
        "version": "v2",
        "task_name": config.get("task_name", ""),
        "round_id": round_id,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "agent_backend": args.agent_backend,
        "candidate_family": args.candidate_family,
        "run_eval": bool(args.run_eval),
        "inputs": {
            "config": os.path.abspath(args.config),
            "current_rules": config.get("current_rules"),
            "source_input": config.get("source", {}).get("input"),
            "holdout_input": config.get("holdout", {}).get("input"),
            "source_history_log": config.get("source", {}).get("history_log"),
            "holdout_badcases": config.get("holdout", {}).get("badcases"),
        },
        "outputs": {
            "round_dir": str(round_dir),
            "manifest": str(round_dir / "manifest.json"),
            "trace": str(round_dir / "trace.json"),
            "curated_samples": str(round_dir / "curated_samples.jsonl"),
            "patch": str(round_dir / "patch.json"),
            "rules_candidate": str(rules_path),
            "eval_summary": str(round_dir / "eval_summary.json"),
        },
        "baseline": {
            "source_metrics": base_source_metrics,
            "holdout_metrics": base_holdout_metrics,
        },
        "counts": {
            "source_error_rows": len(source_rows),
            "holdout_error_rows": len(holdout_rows),
            "curated_samples": len(selected_samples),
        },
        "acceptance": evaluator_result.get("accept_decision", {}),
    }
    write_json(round_dir / "manifest.json", manifest)
    return manifest


def main(default_config: Optional[Path] = None) -> int:
    args = parse_args(default_config=default_config)
    config = read_json(args.config, {})
    if not config:
        raise ValueError("Missing config: %s" % args.config)
    manifest = run_loop(config, args)
    print(json.dumps({
        "round_dir": manifest["outputs"]["round_dir"],
        "files": manifest["outputs"],
        "counts": manifest["counts"],
        "accepted": manifest.get("acceptance", {}).get("accepted", False),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
