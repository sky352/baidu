#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Generic prompt optimizer for structured classification tasks.

The optimizer follows a practical blend of ProTeGi/TextGrad/OPRO/GEPA ideas:
- collect errors from the current prompt rules
- ask an LLM for textual gradients
- rewrite only the relevant rule sections
- score candidates on validation, anchor, and regression sets
- feed historical candidate scores and gradients back into later rounds
"""

import argparse
import difflib
import hashlib
import json
import math
import os
import random
import re
import time
from collections import Counter, defaultdict
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, TYPE_CHECKING

if TYPE_CHECKING:
    from vllm import LLM


Record = Dict[str, Any]
PredMap = Dict[str, Dict[str, str]]


def normalize_parsed_json(parsed: Any) -> Any:
    if isinstance(parsed, list):
        objects = [x for x in parsed if isinstance(x, dict)]
        non_empty = [x for x in objects if x]
        if non_empty:
            return non_empty[-1]
        if objects:
            return objects[-1]
    return parsed


def parse_model_json(text: str) -> Any:
    if not text:
        return {}

    cleaned = text.strip()
    if cleaned.startswith("```"):
        first_newline = cleaned.find("\n")
        last_ticks = cleaned.rfind("```")
        if first_newline != -1 and last_ticks != -1 and last_ticks > first_newline:
            cleaned = cleaned[first_newline + 1:last_ticks].strip()

    try:
        return normalize_parsed_json(json.loads(cleaned))
    except Exception:
        pass

    try:
        from json_repair import repair_json  # type: ignore
        repaired = repair_json(cleaned, return_objects=False)
        return normalize_parsed_json(json.loads(repaired))
    except Exception:
        pass

    candidates: List[str] = []
    depth = 0
    start_idx: Optional[int] = None
    in_string = False
    escape = False
    for i, ch in enumerate(cleaned):
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            if depth == 0:
                start_idx = i
            depth += 1
        elif ch == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and start_idx is not None:
                    candidates.append(cleaned[start_idx:i + 1])
                    start_idx = None

    last_valid: Dict[str, Any] = {}
    for cand in candidates:
        try:
            parsed = json.loads(cand)
            if isinstance(parsed, dict):
                last_valid = parsed
            continue
        except Exception:
            pass
        try:
            from json_repair import repair_json  # type: ignore
            repaired = repair_json(cand, return_objects=False)
            parsed = json.loads(repaired)
            if isinstance(parsed, dict):
                last_valid = parsed
        except Exception:
            continue
    return last_valid


def extract_json_string_field(text: str, field: str) -> str:
    if not text or not field:
        return ""
    m = re.search(r'"' + re.escape(field) + r'"\s*:\s*"', text)
    if not m:
        return ""
    i = m.end()
    out: List[str] = []
    esc = False
    while i < len(text):
        ch = text[i]
        if esc:
            out.append(ch)
            esc = False
        else:
            if ch == "\\":
                out.append(ch)
                esc = True
            elif ch == '"':
                return "".join(out)
            else:
                out.append(ch)
        i += 1
    return ""


def safe_generate_batch(
    llm: "LLM",
    prompts: List[str],
    init_max_tokens: int,
    temperature: float,
    top_p: float,
    max_limit: int = 2048,
    stop: Optional[List[str]] = None,
) -> List[str]:
    from vllm import SamplingParams

    remaining_indices = list(range(len(prompts)))
    results = [""] * len(prompts)
    max_tokens = init_max_tokens
    current_prompts = prompts[:]

    while remaining_indices:
        sampling_params = SamplingParams(
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stop=stop,
        )
        outputs = llm.generate(current_prompts, sampling_params)

        next_prompts: List[str] = []
        next_indices: List[int] = []
        for i, output in enumerate(outputs):
            global_idx = remaining_indices[i]
            raw = output.outputs[0].text if output.outputs else ""
            finish_reason = output.outputs[0].finish_reason if output.outputs else None
            if finish_reason == "length" and max_tokens < max_limit:
                next_prompts.append(prompts[global_idx])
                next_indices.append(global_idx)
            else:
                results[global_idx] = raw

        if not next_prompts:
            break
        current_prompts = next_prompts
        remaining_indices = next_indices
        max_tokens = min(max_tokens * 2, max_limit)

    return results


def rules_hash(text: str) -> str:
    return hashlib.md5((text or "").encode("utf-8")).hexdigest()


def normalize_text(value: Any) -> str:
    return str(value or "").strip()


def get_by_path(value: Any, path: str, default: Any = "") -> Any:
    if value is None:
        return default
    current = value
    if not path:
        return current if current is not None else default
    for raw_part in str(path).split("."):
        part = raw_part.strip()
        if not part:
            continue
        m = re.fullmatch(r"([A-Za-z0-9_\-]+)(?:\[(\d+)\])?", part)
        if not m:
            return default
        key = m.group(1)
        idx = m.group(2)
        if isinstance(current, dict):
            current = current.get(key, default)
        elif isinstance(current, list):
            if not key.isdigit():
                return default
            pos = int(key)
            if pos < 0 or pos >= len(current):
                return default
            current = current[pos]
        else:
            return default
        if idx is not None:
            if not isinstance(current, list):
                return default
            pos = int(idx)
            if pos < 0 or pos >= len(current):
                return default
            current = current[pos]
    return current if current is not None else default


def apply_text_transforms(text: Any, transforms: Optional[List[Any]]) -> str:
    value = normalize_text(text)
    if not transforms:
        return value
    for item in transforms:
        if isinstance(item, str):
            if item == "strip":
                value = value.strip()
            elif item == "lower":
                value = value.lower()
            continue
        if not isinstance(item, dict):
            continue
        t = normalize_text(item.get("type"))
        if t in {"strip", "trim"}:
            value = value.strip()
        elif t == "lower":
            value = value.lower()
        elif t == "after_marker":
            marker = normalize_text(item.get("marker"))
            if marker:
                pos = value.find(marker)
                if pos >= 0:
                    value = value[pos + len(marker):]
                    if item.get("strip", True):
                        value = value.strip()
        elif t == "before_marker":
            marker = normalize_text(item.get("marker"))
            if marker:
                pos = value.find(marker)
                if pos >= 0:
                    value = value[:pos]
                    if item.get("strip", True):
                        value = value.strip()
        elif t == "replace":
            pattern = normalize_text(item.get("pattern"))
            repl = normalize_text(item.get("repl", item.get("replacement", "")))
            if pattern:
                value = re.sub(pattern, repl, value)
        elif t == "regex_extract":
            pattern = normalize_text(item.get("pattern"))
            group = int(item.get("group", 1))
            if pattern:
                m = re.search(pattern, value, flags=re.S)
                if m:
                    try:
                        value = m.group(group)
                    except Exception:
                        value = m.group(0)
        elif t == "slice":
            start = item.get("start")
            end = item.get("end")
            value = value[slice(start, end)]
        elif t == "prefix_strip":
            prefix = normalize_text(item.get("prefix"))
            if prefix and value.startswith(prefix):
                value = value[len(prefix):]
        elif t == "suffix_strip":
            suffix = normalize_text(item.get("suffix"))
            if suffix and value.endswith(suffix):
                value = value[:-len(suffix)]
    return value.strip()


def split_rules_text_sections(rules_text: str) -> Tuple[str, Dict[str, str], List[str]]:
    text = (rules_text or "").strip()
    if not text:
        return "", {}, []

    lines = text.splitlines()
    header_lines: List[str] = []
    sections: Dict[str, List[str]] = {}
    order: List[str] = []
    current_key: Optional[str] = None

    for line in lines:
        m = re.match(r"^\s*(\d+)\.\s*", line)
        if m:
            current_key = m.group(1)
            if current_key not in sections:
                sections[current_key] = []
                order.append(current_key)
            sections[current_key].append(line)
            continue
        if current_key is None:
            header_lines.append(line)
        else:
            sections[current_key].append(line)

    return (
        "\n".join(header_lines).strip(),
        {k: "\n".join(v).strip() for k, v in sections.items()},
        order,
    )


def merge_rules_text_sections(header: str, sections: Dict[str, str], order: List[str]) -> str:
    parts: List[str] = []
    if header.strip():
        parts.append(header.strip())
    for key in order:
        value = (sections.get(key) or "").strip()
        if value:
            parts.append(value)
    return "\n\n".join(parts).strip()


def changed_section_keys(old_rules: str, new_rules: str) -> List[str]:
    _, old_sections, old_order = split_rules_text_sections(old_rules)
    _, new_sections, _ = split_rules_text_sections(new_rules)
    keys = old_order or sorted(set(old_sections) | set(new_sections))
    return [k for k in keys if (old_sections.get(k) or "").strip() != (new_sections.get(k) or "").strip()]


def line_diff_stats(old_text: str, new_text: str) -> Dict[str, int]:
    diff = list(difflib.ndiff(old_text.splitlines(), new_text.splitlines()))
    added = sum(1 for x in diff if x.startswith("+ "))
    removed = sum(1 for x in diff if x.startswith("- "))
    return {"added_lines": added, "removed_lines": removed, "changed_lines": added + removed}


class LabelSchema:
    def __init__(
        self,
        l1_labels: List[str],
        positive_l1_labels: List[str],
        l2_labels_by_l1: Optional[Dict[str, List[str]]] = None,
        l1_aliases: Optional[Dict[str, str]] = None,
        l2_aliases: Optional[Dict[str, str]] = None,
        query_trigger_patterns: Optional[List[Tuple[str, str]]] = None,
    ):
        self.l1_labels = l1_labels
        self.positive_l1_labels = positive_l1_labels
        self.l2_labels_by_l1 = l2_labels_by_l1 or {}
        self.l1_aliases = l1_aliases or {}
        self.l2_aliases = l2_aliases or {}
        self.query_trigger_patterns = query_trigger_patterns or []

    @property
    def all_l2_labels(self) -> List[str]:
        out: List[str] = []
        for labels in self.l2_labels_by_l1.values():
            out.extend(labels)
        return sorted(set(out))

    def normalize_l1(self, label: Any) -> str:
        value = normalize_text(label)
        if value in self.l1_labels:
            return value
        compact = value.replace(" ", "")
        alias_map = {k.replace(" ", ""): v for k, v in self.l1_aliases.items()}
        return alias_map.get(compact, "")

    def normalize_l2(self, label: Any, l1: str) -> str:
        value = normalize_text(label)
        if not value:
            return ""
        valid = set(self.l2_labels_by_l1.get(l1, []))
        if value in valid:
            return value
        compact = value.replace(" ", "")
        for raw, alias in self.l2_aliases.items():
            if raw.replace(" ", "") == compact and alias in valid:
                return alias
        for item in valid:
            if item.replace(" ", "") == compact:
                return item
        return value if value in self.all_l2_labels else ""

    def is_positive(self, label: str) -> bool:
        return normalize_text(label) in set(self.positive_l1_labels)

    def detect_triggers(self, query: str) -> List[str]:
        q = normalize_text(query)
        tags = [name for name, pattern in self.query_trigger_patterns if re.search(pattern, q)]
        return tags or ["其他"]


class OptimizationConfig:
    def __init__(
        self,
        rounds: int = 5,
        batch_size: int = 128,
        valid_ratio: float = 0.3,
        seed: int = 42,
        n_candidates: int = 6,
        out_dir: str = "./prompt_opt_out",
        search_mode: str = "mcts",
        mcts_iterations: int = 0,
        mcts_ucb_c: float = 1.4,
        mcts_max_depth: int = 2,
        max_memory_bank_size: int = 300,
        max_prescreen_samples: int = 160,
        max_badcases_for_llm: int = 48,
        max_error_clusters: int = 8,
        anchor_per_l1_label: int = 24,
        max_rule_expand_ratio: float = 2.1,
        complexity_penalty_alpha: float = 0.003,
        false_positive_penalty_alpha: float = 0.012,
        regression_l2_soft_penalty: float = 0.002,
        max_regression_l1_abs: int = 3,
        max_regression_l2_abs: int = 8,
        max_anchor_l1_drop: int = 1,
        max_anchor_l2_drop: int = 3,
        accept_score_l1: float = 0.35,
        accept_score_binary: float = 0.20,
        accept_score_l2: float = 0.45,
        binary_gain_for_l1_slack: float = 0.005,
        l2_gain_for_l1_slack: float = 0.005,
        l1_slack_samples: int = 2,
        l1_hard_reject_samples: int = 3,
        explore_temperature: float = 0.7,
        refine_temperature: float = 0.2,
        enable_regression_refine: bool = True,
        max_refine_attempts: int = 2,
        pareto_frontier_size: int = 5,
        objective_mode: str = "auto",
        objective_metric: str = "",
        objective_beta: float = 1.0,
        objective_weights: Optional[Dict[str, float]] = None,
        min_binary_precision: float = 0.0,
        min_binary_recall: float = 0.0,
        debug: bool = False,
    ):
        self.rounds = rounds
        self.batch_size = batch_size
        self.valid_ratio = valid_ratio
        self.seed = seed
        self.n_candidates = n_candidates
        self.out_dir = out_dir
        self.search_mode = search_mode
        self.mcts_iterations = mcts_iterations
        self.mcts_ucb_c = mcts_ucb_c
        self.mcts_max_depth = mcts_max_depth
        self.max_memory_bank_size = max_memory_bank_size
        self.max_prescreen_samples = max_prescreen_samples
        self.max_badcases_for_llm = max_badcases_for_llm
        self.max_error_clusters = max_error_clusters
        self.anchor_per_l1_label = anchor_per_l1_label
        self.max_rule_expand_ratio = max_rule_expand_ratio
        self.complexity_penalty_alpha = complexity_penalty_alpha
        self.false_positive_penalty_alpha = false_positive_penalty_alpha
        self.regression_l2_soft_penalty = regression_l2_soft_penalty
        self.max_regression_l1_abs = max_regression_l1_abs
        self.max_regression_l2_abs = max_regression_l2_abs
        self.max_anchor_l1_drop = max_anchor_l1_drop
        self.max_anchor_l2_drop = max_anchor_l2_drop
        self.accept_score_l1 = accept_score_l1
        self.accept_score_binary = accept_score_binary
        self.accept_score_l2 = accept_score_l2
        self.binary_gain_for_l1_slack = binary_gain_for_l1_slack
        self.l2_gain_for_l1_slack = l2_gain_for_l1_slack
        self.l1_slack_samples = l1_slack_samples
        self.l1_hard_reject_samples = l1_hard_reject_samples
        self.explore_temperature = explore_temperature
        self.refine_temperature = refine_temperature
        self.enable_regression_refine = enable_regression_refine
        self.max_refine_attempts = max_refine_attempts
        self.pareto_frontier_size = pareto_frontier_size
        self.objective_mode = objective_mode
        self.objective_metric = objective_metric
        self.objective_beta = objective_beta
        self.objective_weights = objective_weights or {}
        self.min_binary_precision = min_binary_precision
        self.min_binary_recall = min_binary_recall
        self.debug = debug


class PromptOptimizationTask:
    def __init__(
        self,
        name: str,
        prompt_template: str,
        default_rules_text: str,
        label_schema: LabelSchema,
        query_field: str = "query",
        gold_l1_field: str = "人工确认",
        gold_l2_field: str = "人工确认二级",
        output_l1_fields: Tuple[str, ...] = ("一级", "label"),
        output_l2_fields: Tuple[str, ...] = ("二级",),
        required_rule_markers: Optional[List[str]] = None,
        candidate_goals: Optional[List[str]] = None,
        input_format: str = "json",
        query_path: str = "",
        gold_l1_path: str = "",
        gold_l2_path: str = "",
        query_transforms: Optional[List[Any]] = None,
        gold_l1_transforms: Optional[List[Any]] = None,
        gold_l2_transforms: Optional[List[Any]] = None,
    ):
        self.name = name
        self.prompt_template = prompt_template
        self.default_rules_text = default_rules_text
        self.label_schema = label_schema
        self.query_field = query_field
        self.gold_l1_field = gold_l1_field
        self.gold_l2_field = gold_l2_field
        self.output_l1_fields = output_l1_fields
        self.output_l2_fields = output_l2_fields
        self.required_rule_markers = required_rule_markers or []
        self.candidate_goals = candidate_goals or []
        self.input_format = normalize_text(input_format).lower() or "json"
        self.query_path = normalize_text(query_path)
        self.gold_l1_path = normalize_text(gold_l1_path)
        self.gold_l2_path = normalize_text(gold_l2_path)
        self.query_transforms = query_transforms or []
        self.gold_l1_transforms = gold_l1_transforms or []
        self.gold_l2_transforms = gold_l2_transforms or []

    def build_prompt(self, query: str, rules_text: str) -> str:
        return self.prompt_template.format(query=normalize_text(query), rules_text=rules_text)

    def _extract_value(
        self,
        record: Record,
        field_name: str,
        path: str,
        transforms: Optional[List[Any]] = None,
        fallback_key: str = "",
    ) -> str:
        raw: Any
        if path:
            raw = get_by_path(record, path, "")
        else:
            raw = record.get(field_name, record.get(fallback_key, ""))
        return apply_text_transforms(raw, transforms)

    def normalize_record(self, x: Record) -> Record:
        query = self._extract_value(x, self.query_field, self.query_path, self.query_transforms)
        l1_raw = self._extract_value(x, self.gold_l1_field, self.gold_l1_path, self.gold_l1_transforms, fallback_key="gold")
        l1 = self.label_schema.normalize_l1(l1_raw)
        l2_raw = self._extract_value(x, self.gold_l2_field, self.gold_l2_path, self.gold_l2_transforms, fallback_key="gold_l2")
        l2 = normalize_text(l2_raw)
        if l2:
            l2 = self.label_schema.normalize_l2(l2, l1)
        return {
            "query": query,
            "gold_l1": l1,
            "gold_l2": l2,
            "raw": x,
        }

    def parse_prediction(self, parsed: Any) -> Tuple[str, str]:
        parsed = normalize_parsed_json(parsed)
        if not isinstance(parsed, dict):
            parsed = {}

        l1_raw = ""
        for key in self.output_l1_fields:
            if parsed.get(key) is not None:
                l1_raw = str(parsed.get(key))
                break
        pred_l1 = self.label_schema.normalize_l1(l1_raw)
        l2_raw = ""
        for key in self.output_l2_fields:
            if parsed.get(key) is not None:
                l2_raw = str(parsed.get(key))
                break
        pred_l2 = self.label_schema.normalize_l2(l2_raw, pred_l1) if self.output_l2_fields else ""
        return pred_l1, pred_l2

    def default_candidate_goal(self, idx: int) -> str:
        if self.candidate_goals:
            return self.candidate_goals[idx % len(self.candidate_goals)]
        return "围绕高频错误簇做局部修补，只改最相关的规则边界，不要重写整个规则。"


class MemoryBank:
    def __init__(self, max_size: int):
        self.max_size = max_size
        self.items: Dict[Tuple[str, str, str, str, str], Record] = {}
        self.counts: Dict[Tuple[str, str, str, str, str], int] = defaultdict(int)
        self.seen_rounds: Dict[Tuple[str, str, str, str, str], int] = {}

    @staticmethod
    def signature(x: Record) -> Tuple[str, str, str, str, str]:
        return (
            normalize_text(x.get("query")),
            normalize_text(x.get("gold")),
            normalize_text(x.get("pred")),
            normalize_text(x.get("gold_l2")),
            normalize_text(x.get("pred_l2")),
        )

    def update(self, badcases: List[Record], round_idx: int) -> None:
        for x in badcases:
            sig = self.signature(x)
            item = dict(x)
            item["last_seen_round"] = round_idx
            item["seen_count"] = self.counts[sig] + 1
            self.items[sig] = item
            self.seen_rounds[sig] = round_idx
            self.counts[sig] += 1

        if len(self.items) <= self.max_size:
            return
        items = list(self.items.items())
        items.sort(key=lambda kv: (-self.counts[kv[0]], -int(kv[1].get("last_seen_round", -1))))
        kept = dict(items[: self.max_size])
        self.items = kept
        self.counts = defaultdict(int, {k: self.counts[k] for k in kept})
        self.seen_rounds = {k: self.seen_rounds[k] for k in kept}

    def get_persistent(self, min_seen: int = 2) -> List[Record]:
        out: List[Record] = []
        for sig, item in self.items.items():
            if self.counts.get(sig, 0) >= min_seen:
                x = dict(item)
                x["memory_seen_count"] = self.counts.get(sig, 0)
                out.append(x)
        out.sort(key=lambda z: z.get("memory_seen_count", 0), reverse=True)
        return out


def dedup_errors(items: Iterable[Record]) -> List[Record]:
    out: List[Record] = []
    seen = set()
    for x in items:
        sig = MemoryBank.signature(x)
        if sig in seen:
            continue
        seen.add(sig)
        out.append(x)
    return out


class GradientMemory:
    def __init__(self, max_items: int = 30):
        self.max_items = max_items
        self.counter: Counter[str] = Counter()
        self.bad_directions: Counter[str] = Counter()
        self.last_items: List[Record] = []

    def update_from_analysis(self, analysis: Dict[str, Any], accepted: bool = False, rejected: bool = False) -> None:
        gradient = analysis.get("textual_gradient", {}) if isinstance(analysis, dict) else {}
        if not isinstance(gradient, dict):
            return
        values: List[str] = []
        for key in ("over_general_rules", "under_covered_cases", "conflict_rules", "l2_boundary_errors"):
            val = gradient.get(key, [])
            if isinstance(val, list):
                values.extend([normalize_text(x) for x in val if normalize_text(x)])
        edit_direction = normalize_text(gradient.get("edit_direction"))
        if edit_direction:
            values.append(edit_direction)
        for value in values:
            if rejected:
                self.bad_directions[value] += 1
            else:
                self.counter[value] += 2 if accepted else 1
        self.last_items.append({"accepted": accepted, "rejected": rejected, "gradient": gradient})
        self.last_items = self.last_items[-self.max_items:]

    def summary(self, limit: int = 8) -> str:
        stable = [x for x, _ in self.counter.most_common(limit)]
        risky = [x for x, _ in self.bad_directions.most_common(max(3, limit // 2))]
        return json.dumps(
            {
                "stable_textual_gradients": stable,
                "risky_or_rejected_directions": risky,
            },
            ensure_ascii=False,
        )


class PromptOptimizer:
    def __init__(self, llm: "LLM", task: PromptOptimizationTask, config: OptimizationConfig, faq_retriever: Optional[Any] = None):
        self.llm = llm
        self.task = task
        self.config = config
        self.faq_retriever = faq_retriever
        self.pred_cache: Dict[str, Record] = {}
        self.gradient_memory = GradientMemory()
        self.history_log: List[Record] = []

    def build_faq_context(self, badcases: List[Record], top_k: int = 6) -> str:
        if not self.faq_retriever:
            return "无"
        try:
            return self.faq_retriever.format_context(badcases, top_k=top_k)
        except Exception as e:
            if self.config.debug:
                print(f"[debug] FAQ_CONTEXT_FAILED: {e}")
            return "无"

    def load_data(self, input_path: str) -> List[Record]:
        input_format = normalize_text(getattr(self.task, "input_format", "json")).lower()
        if input_format == "jsonl" or input_path.endswith(".jsonl"):
            data: List[Any] = []
            with open(input_path, "r", encoding="utf-8") as f:
                for line_no, line in enumerate(f, start=1):
                    text = line.strip()
                    if not text:
                        continue
                    try:
                        data.append(json.loads(text))
                    except Exception as e:
                        raise ValueError(f"{input_path}:{line_no} 不是合法 JSONL 行: {e}") from e
        else:
            with open(input_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        if not isinstance(data, list):
            raise ValueError(f"{input_path} 内容不是 list")
        out: List[Record] = []
        for x in data:
            if not isinstance(x, dict):
                continue
            item = self.task.normalize_record(x)
            if item["query"]:
                out.append(item)
        return out

    def load_prior_errors(self, path: str) -> List[Record]:
        if not path or not os.path.exists(path):
            return []
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as e:
            print(f"[警告] 加载 prior_errors 失败: {e}")
            return []
        errors_list = data.get("errors", []) if isinstance(data, dict) else []
        out: List[Record] = []
        for x in errors_list:
            if not isinstance(x, dict):
                continue
            q = normalize_text(x.get("query"))
            gold = self.task.label_schema.normalize_l1(x.get("gt", x.get("gold", "")))
            pred = self.task.label_schema.normalize_l1(x.get("pred", ""))
            if not q or not gold or not pred or gold == pred:
                continue
            out.append({
                "query": q,
                "gold": gold,
                "pred": pred,
                "gold_l2": normalize_text(x.get("gold_l2", "")),
                "pred_l2": normalize_text(x.get("pred_l2", "")),
                "type": "历史错误",
                "trigger_tags": self.task.label_schema.detect_triggers(q),
            })
        return out

    def split_train_valid(self, data: List[Record]) -> Tuple[List[Record], List[Record]]:
        labeled = [x for x in data if x.get("gold_l1")]
        unlabeled = [x for x in data if not x.get("gold_l1")]
        rnd = random.Random(self.config.seed)
        buckets: Dict[str, List[Record]] = {label: [] for label in self.task.label_schema.l1_labels}
        buckets["其他"] = []
        for x in labeled:
            gt = normalize_text(x.get("gold_l1"))
            buckets[gt if gt in buckets else "其他"].append(x)
        train: List[Record] = []
        valid: List[Record] = []
        for arr in buckets.values():
            rnd.shuffle(arr)
            n_valid = int(len(arr) * self.config.valid_ratio)
            if len(arr) > 0 and n_valid == 0 and self.config.valid_ratio > 0:
                n_valid = 1 if len(arr) >= 4 else 0
            valid.extend(arr[:n_valid])
            train.extend(arr[n_valid:])
        rnd.shuffle(train)
        rnd.shuffle(valid)
        if unlabeled:
            print(f"[提示] 发现无标注样本 {len(unlabeled)} 条，这些样本不会参与 train/valid 评估闭环。")
        return train, valid

    def pred_cache_key(self, query: str, rules_text: str) -> str:
        s = f"{rules_hash(rules_text)}\t{query}"
        return hashlib.md5(s.encode("utf-8")).hexdigest()

    def infer_batch(
        self,
        batch: List[Record],
        rules_text: str,
        max_tokens: int = 128,
        temperature: float = 0.0,
        top_p: float = 1.0,
    ) -> List[Record]:
        tokenizer = self.llm.get_tokenizer()
        prompts: List[str] = []
        miss_indices: List[int] = []
        out: List[Optional[Record]] = [None] * len(batch)

        for i, item in enumerate(batch):
            q = normalize_text(item.get("query"))
            ck = self.pred_cache_key(q, rules_text)
            if ck in self.pred_cache:
                cached = dict(self.pred_cache[ck])
                cached["query"] = q
                cached["gold_l1"] = item.get("gold_l1", "")
                cached["gold_l2"] = item.get("gold_l2", "")
                out[i] = cached
                continue
            messages = [{"role": "user", "content": self.task.build_prompt(q, rules_text)}]
            prompt_text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            prompts.append(prompt_text)
            miss_indices.append(i)

        if prompts:
            texts = safe_generate_batch(
                llm=self.llm,
                prompts=prompts,
                init_max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                max_limit=512,
                stop=None,
            )
            fixed_texts: List[str] = []
            for text in texts:
                t = (text or "").strip()
                if t.count("{") > t.count("}"):
                    t += "}"
                fixed_texts.append(t)

            for idx, raw in zip(miss_indices, fixed_texts):
                parsed = parse_model_json(raw)
                pred_l1, pred_l2 = self.task.parse_prediction(parsed)
                item = batch[idx]
                result = {
                    "query": item.get("query", ""),
                    "gold_l1": item.get("gold_l1", ""),
                    "gold_l2": item.get("gold_l2", ""),
                    "prediction_l1": pred_l1,
                    "prediction_l2": pred_l2,
                    "raw_output": raw,
                }
                out[idx] = result
                ck = self.pred_cache_key(item.get("query", ""), rules_text)
                self.pred_cache[ck] = {
                    "prediction_l1": pred_l1,
                    "prediction_l2": pred_l2,
                    "raw_output": raw,
                }
        return [x for x in out if x is not None]

    def evaluate(self, results: List[Record]) -> Tuple[Dict[str, Any], List[Record]]:
        schema = self.task.label_schema
        tp = fp = fn = tn = 0
        total = 0
        exact_l1 = 0
        joint_exact = 0
        binary_correct = 0
        l2_total = 0
        l2_exact = 0
        errors: List[Record] = []
        error_sigs = set()

        pred_dist = {label: 0 for label in schema.l1_labels}
        pred_dist["其他"] = 0
        gt_dist = {label: 0 for label in schema.l1_labels}
        gt_dist["其他"] = 0
        confusion: Dict[str, int] = defaultdict(int)
        binary_confusion: Dict[str, int] = defaultdict(int)
        per_l1 = {label: {"tp": 0, "fp": 0, "fn": 0} for label in schema.l1_labels}
        per_l2: Dict[str, Dict[str, int]] = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})

        def append_error(r: Record, err_type: str, gold_l2: str = "", pred_l2: str = "") -> None:
            sig = (r.get("query", ""), r.get("gold_l1", ""), r.get("prediction_l1", ""), gold_l2, pred_l2, err_type)
            if sig in error_sigs:
                return
            error_sigs.add(sig)
            item = {
                "query": r.get("query", ""),
                "gold": r.get("gold_l1", ""),
                "pred": r.get("prediction_l1", ""),
                "gold_l2": gold_l2,
                "pred_l2": pred_l2,
                "type": err_type,
                "trigger_tags": schema.detect_triggers(r.get("query", "")),
                "raw_snippet": normalize_text(r.get("raw_output"))[:240],
            }
            errors.append(item)

        for r in results:
            gt = normalize_text(r.get("gold_l1"))
            pred = normalize_text(r.get("prediction_l1"))
            if not gt:
                continue
            gt_l2 = normalize_text(r.get("gold_l2"))
            pred_l2 = normalize_text(r.get("prediction_l2"))
            total += 1
            gt_dist[gt if gt in gt_dist else "其他"] += 1
            pred_dist[pred if pred in pred_dist else "其他"] += 1

            l1_ok = gt == pred
            l2_required = bool(gt_l2)
            l2_ok = (pred_l2 == gt_l2) if l2_required else True
            if l1_ok:
                exact_l1 += 1
            else:
                confusion[f"{gt} -> {pred}"] += 1
            if l1_ok and l2_ok:
                joint_exact += 1

            gt_pos = schema.is_positive(gt)
            pred_pos = schema.is_positive(pred)
            gt_bin = "正类" if gt_pos else "负类"
            pred_bin = "正类" if pred_pos else "负类"
            if gt_bin == pred_bin:
                binary_correct += 1
            else:
                binary_confusion[f"{gt_bin} -> {pred_bin}"] += 1

            if gt_pos and pred_pos:
                tp += 1
                if gt != pred:
                    append_error(r, "正类内部混淆", gt_l2, pred_l2)
            elif gt_pos and not pred_pos:
                fn += 1
                append_error(r, "漏判(正->负)", gt_l2, pred_l2)
            elif not gt_pos and pred_pos:
                fp += 1
                append_error(r, "误判(负->正)", gt_l2, pred_l2)
            else:
                tn += 1

            if gt != pred:
                append_error(r, "L1错分", gt_l2, pred_l2)

            for label in schema.l1_labels:
                if gt == label and pred == label:
                    per_l1[label]["tp"] += 1
                elif gt != label and pred == label:
                    per_l1[label]["fp"] += 1
                elif gt == label and pred != label:
                    per_l1[label]["fn"] += 1

            if gt_l2:
                l2_total += 1
                if pred_l2 == gt_l2:
                    l2_exact += 1
                else:
                    append_error(r, "L2错分", gt_l2, pred_l2)
                for label in schema.all_l2_labels:
                    if gt_l2 == label and pred_l2 == label:
                        per_l2[label]["tp"] += 1
                    elif gt_l2 != label and pred_l2 == label:
                        per_l2[label]["fp"] += 1
                    elif gt_l2 == label and pred_l2 != label:
                        per_l2[label]["fn"] += 1

        def prf(counts: Dict[str, int]) -> Dict[str, float]:
            ctp, cfp, cfn = counts["tp"], counts["fp"], counts["fn"]
            precision = ctp / (ctp + cfp) if ctp + cfp else 0.0
            recall = ctp / (ctp + cfn) if ctp + cfn else 0.0
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
            return {"precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4)}

        per_class_metrics = {label: prf(per_l1[label]) for label in schema.l1_labels}
        macro_f1 = sum(v["f1"] for v in per_class_metrics.values()) / max(len(per_class_metrics), 1)
        per_l2_class_metrics = {
            label: prf(counts)
            for label, counts in per_l2.items()
            if counts["tp"] + counts["fp"] + counts["fn"] > 0
        }
        binary_precision = tp / (tp + fp) if tp + fp else 0.0
        binary_recall = tp / (tp + fn) if tp + fn else 0.0
        binary_f1 = 2 * binary_precision * binary_recall / (binary_precision + binary_recall) if binary_precision + binary_recall else 0.0

        metrics = {
            "total": total,
            "l1_accuracy": round(exact_l1 / total, 4) if total else 0.0,
            "joint_accuracy": round(joint_exact / total, 4) if total else 0.0,
            "binary_accuracy": round(binary_correct / total, 4) if total else 0.0,
            "binary_precision": round(binary_precision, 4),
            "binary_recall": round(binary_recall, 4),
            "binary_f1": round(binary_f1, 4),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "l1_exact_match": exact_l1,
            "joint_exact_match": joint_exact,
            "l2_accuracy": round(l2_exact / l2_total, 4) if l2_total else 0.0,
            "l2_exact_match": l2_exact,
            "l2_total": l2_total,
            "macro_f1_l1": round(macro_f1, 4),
            "per_class_metrics": per_class_metrics,
            "per_l2_class_metrics": per_l2_class_metrics,
            "gt_distribution": gt_dist,
            "pred_distribution": pred_dist,
            "confusion_top": dict(sorted(confusion.items(), key=lambda kv: kv[1], reverse=True)[:10]),
            "binary_confusion_top": dict(sorted(binary_confusion.items(), key=lambda kv: kv[1], reverse=True)[:10]),
        }
        # 兼容原脚本日志字段名
        metrics["三分类精确匹配准确率"] = metrics["l1_accuracy"]
        metrics["exact_match"] = metrics["l1_exact_match"]
        return metrics, errors

    def score_metrics(self, metrics: Dict[str, Any]) -> float:
        mode = normalize_text(getattr(self.config, "objective_mode", "auto")).lower()
        if mode in {"metric", "single"}:
            metric_name = normalize_text(getattr(self.config, "objective_metric", "")) or "binary_f1"
            return float(metrics.get(metric_name, 0.0))
        if mode in {"weighted", "weighted_sum"}:
            weights = getattr(self.config, "objective_weights", {}) or {"binary_precision": 0.5, "binary_recall": 0.5}
            score = 0.0
            for key, weight in weights.items():
                score += float(weight) * float(metrics.get(str(key), 0.0))
            precision = float(metrics.get("binary_precision", 0.0))
            recall = float(metrics.get("binary_recall", 0.0))
            score -= max(0.0, float(getattr(self.config, "min_binary_precision", 0.0)) - precision)
            score -= max(0.0, float(getattr(self.config, "min_binary_recall", 0.0)) - recall)
            return score
        if mode in {"fbeta", "binary_fbeta"}:
            precision = float(metrics.get("binary_precision", 0.0))
            recall = float(metrics.get("binary_recall", 0.0))
            beta = max(float(getattr(self.config, "objective_beta", 1.0)), 1e-6)
            denom = beta * beta * precision + recall
            score = ((1 + beta * beta) * precision * recall / denom) if denom else 0.0
            score -= max(0.0, float(getattr(self.config, "min_binary_precision", 0.0)) - precision)
            score -= max(0.0, float(getattr(self.config, "min_binary_recall", 0.0)) - recall)
            return score

        l1 = float(metrics.get("l1_accuracy", metrics.get("三分类精确匹配准确率", 0.0)))
        binary = float(metrics.get("binary_accuracy", 0.0))
        l2 = float(metrics.get("l2_accuracy", 0.0))
        if int(metrics.get("l2_total", 0)) == 0:
            denom = self.config.accept_score_l1 + self.config.accept_score_binary
            alpha = self.config.accept_score_l1 + self.config.accept_score_l2 * self.config.accept_score_l1 / denom
            beta = self.config.accept_score_binary + self.config.accept_score_l2 * self.config.accept_score_binary / denom
            return alpha * l1 + beta * binary
        return self.config.accept_score_l1 * l1 + self.config.accept_score_binary * binary + self.config.accept_score_l2 * l2

    def run_eval_collect_badcases(
        self,
        dataset: List[Record],
        rules_text: str,
        batch_size: Optional[int] = None,
        return_pred_map: bool = False,
    ) -> Tuple[Dict[str, Any], List[Record], List[Record], Optional[PredMap]]:
        all_results: List[Record] = []
        bs = batch_size or self.config.batch_size
        for start in range(0, len(dataset), bs):
            batch = dataset[start:start + bs]
            all_results.extend(self.infer_batch(batch, rules_text, max_tokens=128, temperature=0.0, top_p=1.0))
        metrics, errors = self.evaluate(all_results)
        pred_map: Optional[PredMap] = None
        if return_pred_map:
            pred_map = {
                r.get("query", ""): {
                    "l1": r.get("prediction_l1", ""),
                    "l2": r.get("prediction_l2", ""),
                }
                for r in all_results
            }
        return metrics, errors, all_results, pred_map

    def metrics_summary(self, metrics: Dict[str, Any]) -> str:
        return json.dumps(
            {
                "l1_accuracy": metrics.get("l1_accuracy"),
                "joint_accuracy": metrics.get("joint_accuracy"),
                "binary_accuracy": metrics.get("binary_accuracy"),
                "binary_f1": metrics.get("binary_f1"),
                "binary_precision": metrics.get("binary_precision"),
                "binary_recall": metrics.get("binary_recall"),
                "l2_accuracy": metrics.get("l2_accuracy"),
                "l2_total": metrics.get("l2_total"),
                "macro_f1_l1": metrics.get("macro_f1_l1"),
                "per_class_metrics": metrics.get("per_class_metrics"),
                "per_l2_class_metrics": metrics.get("per_l2_class_metrics"),
                "gt_distribution": metrics.get("gt_distribution"),
                "pred_distribution": metrics.get("pred_distribution"),
                "confusion_top": metrics.get("confusion_top"),
                "binary_confusion_top": metrics.get("binary_confusion_top"),
            },
            ensure_ascii=False,
        )

    def build_anchor_set(self, train_set: List[Record]) -> List[Record]:
        rnd = random.Random(self.config.seed)
        buckets: Dict[str, List[Record]] = defaultdict(list)
        for x in train_set:
            gt = normalize_text(x.get("gold_l1"))
            if gt:
                buckets[gt].append(x)
        anchors: List[Record] = []
        for _, arr in buckets.items():
            arr2 = arr[:]
            rnd.shuffle(arr2)
            arr2.sort(key=lambda z: (-len(self.task.label_schema.detect_triggers(z.get("query", ""))), -len(z.get("query", ""))))
            for x in arr2[: self.config.anchor_per_l1_label]:
                anchors.append({
                    "query": x.get("query", ""),
                    "gold_l1": x.get("gold_l1", ""),
                    "gold_l2": x.get("gold_l2", ""),
                    "anchor_tag": ",".join(self.task.label_schema.detect_triggers(x.get("query", ""))),
                })
        rnd.shuffle(anchors)
        return anchors

    @staticmethod
    def count_l1_l2_correct(dataset: List[Record], pred_map: PredMap) -> Dict[str, int]:
        l1 = l2 = joint = l2_total = 0
        for x in dataset:
            q = x.get("query", "")
            gt_l1 = normalize_text(x.get("gold_l1"))
            gt_l2 = normalize_text(x.get("gold_l2"))
            pred = pred_map.get(q, {})
            pred_l1 = normalize_text(pred.get("l1"))
            pred_l2 = normalize_text(pred.get("l2"))
            l1_ok = bool(gt_l1) and pred_l1 == gt_l1
            l2_ok = True
            if gt_l2:
                l2_total += 1
                l2_ok = pred_l2 == gt_l2
                if l2_ok:
                    l2 += 1
            if l1_ok:
                l1 += 1
            if l1_ok and l2_ok:
                joint += 1
        return {"l1": l1, "l2": l2, "joint": joint, "l2_total": l2_total}

    def eval_anchor_set(self, anchor_set: List[Record], rules_text: str) -> Dict[str, Any]:
        metrics, badcases, results, pred_map = self.run_eval_collect_badcases(anchor_set, rules_text, return_pred_map=True)
        counts = self.count_l1_l2_correct(anchor_set, pred_map or {})
        return {"metrics": metrics, "badcases": badcases, "results": results, "pred_map": pred_map or {}, "counts": counts}

    def build_regression_badcases(self, prev_pred_map: PredMap, curr_results: List[Record]) -> Tuple[List[Record], Dict[str, int]]:
        regressions: List[Record] = []
        counts = {"l1": 0, "l2": 0, "joint": 0}
        for r in curr_results:
            q = r.get("query", "")
            gt_l1 = normalize_text(r.get("gold_l1"))
            gt_l2 = normalize_text(r.get("gold_l2"))
            curr_l1 = normalize_text(r.get("prediction_l1"))
            curr_l2 = normalize_text(r.get("prediction_l2"))
            prev = prev_pred_map.get(q, {})
            prev_l1 = normalize_text(prev.get("l1"))
            prev_l2 = normalize_text(prev.get("l2"))
            if not gt_l1:
                continue
            if prev_l1 == gt_l1 and curr_l1 != gt_l1:
                counts["l1"] += 1
                regressions.append({
                    "query": q,
                    "gold": gt_l1,
                    "pred": curr_l1,
                    "gold_l2": gt_l2,
                    "pred_l2": curr_l2,
                    "prev_pred": prev_l1,
                    "type": "L1回归错误",
                    "trigger_tags": self.task.label_schema.detect_triggers(q),
                    "raw_snippet": normalize_text(r.get("raw_output"))[:240],
                })
            if gt_l2 and prev_l2 == gt_l2 and curr_l2 != gt_l2:
                counts["l2"] += 1
                regressions.append({
                    "query": q,
                    "gold": gt_l1,
                    "pred": curr_l1,
                    "gold_l2": gt_l2,
                    "pred_l2": curr_l2,
                    "prev_pred": prev_l1,
                    "type": "L2回归错误",
                    "trigger_tags": self.task.label_schema.detect_triggers(q),
                    "raw_snippet": normalize_text(r.get("raw_output"))[:240],
                })
        counts["joint"] = len(dedup_errors(regressions))
        return regressions, counts

    def weighted_sample_by_buckets(self, items: List[Record], max_n: int, seed: int) -> List[Record]:
        if len(items) <= max_n:
            return dedup_errors(items)
        rnd = random.Random(seed)
        buckets: Dict[Tuple[str, str, str, str], List[Record]] = defaultdict(list)
        for x in items:
            tags = x.get("trigger_tags") or ["其他"]
            tag = tags[0] if isinstance(tags, list) and tags else "其他"
            buckets[(normalize_text(x.get("type")), normalize_text(x.get("gold")), normalize_text(x.get("pred")), tag)].append(x)
        total = len(items)
        picked: List[Record] = []
        for _, arr in sorted(buckets.items(), key=lambda kv: len(kv[1]), reverse=True):
            arr2 = arr[:]
            rnd.shuffle(arr2)
            take = max(1, round(max_n * len(arr2) / total))
            picked.extend(arr2[:take])
        picked = dedup_errors(picked)
        if len(picked) > max_n:
            rnd.shuffle(picked)
            picked = picked[:max_n]
        return picked

    @staticmethod
    def split_binary_errors(items: List[Record]) -> Tuple[List[Record], List[Record]]:
        binary_types = {"漏判(正->负)", "误判(负->正)"}
        return [x for x in items if x.get("type") in binary_types], [x for x in items if x.get("type") not in binary_types]

    def build_mixed_badcases_for_llm(
        self,
        recent_badcases: List[Record],
        persistent_badcases: List[Record],
        regression_badcases: List[Record],
        anchor_badcases: List[Record],
        seed: int,
    ) -> List[Record]:
        rnd = random.Random(seed)
        recent_bin, recent_other = self.split_binary_errors(recent_badcases)
        persist_bin, persist_other = self.split_binary_errors(persistent_badcases)
        regress_bin, regress_other = self.split_binary_errors(regression_badcases)
        max_bad = self.config.max_badcases_for_llm
        binary_quota = max(1, int(max_bad * 0.40))
        other_quota = max_bad - binary_quota
        merged = []
        merged.extend(self.weighted_sample_by_buckets(recent_bin + persist_bin + regress_bin, binary_quota, seed + 10))
        merged.extend(self.weighted_sample_by_buckets(recent_other, max(1, int(other_quota * 0.35)), seed + 1))
        merged.extend(self.weighted_sample_by_buckets(persist_other, max(1, int(other_quota * 0.25)), seed + 2))
        merged.extend(self.weighted_sample_by_buckets(regress_other, max(1, int(other_quota * 0.25)), seed + 3))
        merged.extend(self.weighted_sample_by_buckets(anchor_badcases, max(1, int(other_quota * 0.15)), seed + 4))
        merged = dedup_errors(merged)
        if len(merged) > max_bad:
            rnd.shuffle(merged)
            merged = merged[:max_bad]
        return merged

    def build_prescreen_set(self, pools: Sequence[List[Record]], seed: int) -> List[Record]:
        rnd = random.Random(seed)
        merged: List[Record] = []
        quotas = [50, 40, 40, 40]
        for items, quota in zip(pools, quotas):
            arr = items[:]
            rnd.shuffle(arr)
            merged.extend(arr[:quota])
        norm: List[Record] = []
        seen = set()
        for x in merged:
            q = normalize_text(x.get("query"))
            gt_l1 = normalize_text(x.get("gold_l1", x.get("gold", "")))
            gt_l2 = normalize_text(x.get("gold_l2", ""))
            sig = (q, gt_l1, gt_l2)
            if not q or not gt_l1 or sig in seen:
                continue
            seen.add(sig)
            norm.append({"query": q, "gold_l1": gt_l1, "gold_l2": gt_l2})
        if len(norm) > self.config.max_prescreen_samples:
            rnd.shuffle(norm)
            norm = norm[: self.config.max_prescreen_samples]
        return norm

    def build_error_clusters(
        self,
        recent_badcases: List[Record],
        recent_valid_badcases: List[Record],
        persistent_badcases: List[Record],
        regression_badcases: List[Record],
    ) -> List[Record]:
        source_weight = {"recent_train": 1.0, "recent_valid": 1.6, "persistent": 1.3, "regression": 1.8}
        grouped: Dict[Tuple[str, str, str, str, str], Record] = {}

        def cluster_sig(err: Record) -> Tuple[str, str, str, str, str]:
            tags = err.get("trigger_tags") or ["其他"]
            tag = tags[0] if isinstance(tags, list) and tags else "其他"
            return (
                normalize_text(err.get("type")),
                normalize_text(err.get("gold")),
                normalize_text(err.get("pred")),
                normalize_text(tag),
                normalize_text(err.get("gold_l2")),
            )

        def ingest(items: List[Record], source: str) -> None:
            for x in dedup_errors(items):
                sig = cluster_sig(x)
                err_type, _, pred, _, _ = sig
                priority = 1.0
                if err_type in ("L2错分", "L2回归错误"):
                    priority = 1.3
                elif err_type == "误判(负->正)":
                    priority = 1.75
                elif err_type in ("漏判(正->负)", "L1回归错误"):
                    priority = 1.5
                bucket = grouped.setdefault(sig, {
                    "type": sig[0],
                    "gold": sig[1],
                    "pred": sig[2],
                    "trigger_tag": sig[3],
                    "gold_l2": sig[4],
                    "weighted_score": 0.0,
                    "count": 0,
                    "sources": Counter(),
                    "sample_queries": [],
                })
                bucket["weighted_score"] += source_weight[source] * priority
                bucket["count"] += 1
                bucket["sources"][source] += 1
                q = normalize_text(x.get("query"))
                if q and q not in bucket["sample_queries"] and len(bucket["sample_queries"]) < 4:
                    bucket["sample_queries"].append(q)

        ingest(recent_badcases, "recent_train")
        ingest(recent_valid_badcases, "recent_valid")
        ingest(persistent_badcases, "persistent")
        ingest(regression_badcases, "regression")
        clusters = list(grouped.values())
        clusters.sort(key=lambda z: (-float(z.get("weighted_score", 0.0)), -int(z.get("count", 0)), z.get("type", "")))
        return clusters[: self.config.max_error_clusters]

    def cluster_to_goal(self, cluster: Record) -> str:
        err_type = normalize_text(cluster.get("type"))
        gold = normalize_text(cluster.get("gold"))
        pred = normalize_text(cluster.get("pred"))
        tag = normalize_text(cluster.get("trigger_tag")) or "其他"
        gold_l2 = normalize_text(cluster.get("gold_l2"))
        examples = cluster.get("sample_queries") or []
        ex_text = "；".join([normalize_text(x)[:28] for x in examples[:2]]) if examples else "无"
        prefix = f"【错误簇定向修复】重点修复错误簇：{gold} -> {pred} / {err_type} / 触发标签={tag}。代表 query：{ex_text}。"
        if err_type == "L2错分":
            return prefix + f"目标：修复二级分类错误，正确二级标签应为【{gold_l2}】，澄清二级边界，不要影响一级分类。"
        if err_type == "L2回归错误":
            return prefix + f"目标：恢复之前正确的二级分类【{gold_l2}】，检查最近规则改动导致的 L2 回归。"
        if err_type in ("漏判(正->负)", "L1回归错误"):
            return prefix + "目标：补足明确正类信号的覆盖，但不要放宽无关/普通生活/采购/职业类边界。"
        if err_type == "误判(负->正)":
            return prefix + "目标：收紧正类触发条件，明确无业务信号、普通生活、商业采购、职业学业类应归负类。"
        return prefix + "目标：只围绕该高频边界做局部修补，不要改动无关标签定义。"

    def build_cluster_targeted_goals(self, *pools: List[Record]) -> List[str]:
        clusters = self.build_error_clusters(pools[0], pools[1], pools[2], pools[3])
        return [self.cluster_to_goal(x) for x in clusters]

    def build_history_context(self, limit: int = 5) -> str:
        recent = self.history_log[-limit:]
        slim = []
        for item in recent:
            slim.append({
                "round": item.get("round"),
                "phase": item.get("phase"),
                "goal": normalize_text(item.get("goal"))[:120],
                "accepted": item.get("accepted"),
                "score_before": item.get("score_before"),
                "score_after": item.get("score_after"),
                "l1_delta": item.get("l1_delta"),
                "binary_delta": item.get("binary_delta"),
                "l2_delta": item.get("l2_delta"),
                "reject_reasons": item.get("reject_reasons"),
                "changed_sections": item.get("changed_sections"),
            })
        return json.dumps(slim, ensure_ascii=False)

    def llm_error_analysis(
        self,
        current_rules_text: str,
        current_metrics_summary: str,
        mixed_badcases: List[Record],
        candidate_goal: str,
        history_context: str,
    ) -> Dict[str, Any]:
        badcases_json = json.dumps([
            {
                "query": x.get("query", ""),
                "gold": x.get("gold", x.get("gold_l1", "")),
                "pred": x.get("pred", ""),
                "gold_l2": x.get("gold_l2", ""),
                "pred_l2": x.get("pred_l2", ""),
                "type": x.get("type", ""),
                "trigger_tags": x.get("trigger_tags", []),
            }
            for x in mixed_badcases
        ], ensure_ascii=False)
        faq_context = self.build_faq_context(mixed_badcases)

        prompt = r"""
你是“结构化分类规则诊断工程师”。
任务：阅读 CURRENT_RULES、CURRENT_METRICS、TARGET_GOAL、历史候选轨迹、FAQ_CONTEXT 和 MIXED_BADCASES，做错误归因总结；不允许直接改写规则全文。

硬约束：
1) 你必须输出唯一一个 JSON 对象，JSON 之外不得有任何字符
2) JSON 必须可被 json.loads 解析
3) 字段必须且只能包含：error_buckets、top_conflicts、textual_gradient、must_not_change、priority_summary、risk_summary
4) error_buckets 每个元素包含 name、pattern、fix_hint、priority，priority 只能是 high/medium/low
5) textual_gradient 必须包含 over_general_rules、under_covered_cases、conflict_rules、l2_boundary_errors、edit_direction
6) pattern 用关键词模式、触发表达、边界类型描述，不要写很长
7) fix_hint 只写应该怎么补规则，不要直接给完整新规则
8) top_conflicts 列出最常见类别混淆
9) must_not_change 列出必须保持不变的边界
10) priority_summary 简述本轮最该优先修的 1-2 个问题
11) risk_summary 简述本轮最容易修坏的边界
12) 要吸收 GRADIENT_MEMORY 中反复出现的稳定方向，避开 HISTORY_CONTEXT 中被拒绝的高风险方向
13) textual_gradient.edit_direction 必须具体到 1-2 个规则边界，不要写泛泛的“提升准确率”
14) FAQ_CONTEXT 是业务判定证据，只能用于辅助归因；若与 MIXED_BADCASES 的 gold/pred 冲突，以 gold/pred 为准

[CURRENT_METRICS]
{current_metrics}
[/CURRENT_METRICS]

[TARGET_GOAL]
{candidate_goal}
[/TARGET_GOAL]

[HISTORY_CONTEXT]
{history_context}
[/HISTORY_CONTEXT]

[GRADIENT_MEMORY]
{gradient_memory}
[/GRADIENT_MEMORY]

[FAQ_CONTEXT]
{faq_context}
[/FAQ_CONTEXT]

[CURRENT_RULES]
{current_rules}
[/CURRENT_RULES]

[MIXED_BADCASES]
{badcases}
[/MIXED_BADCASES]

只输出 JSON：""".strip()
        final_prompt = prompt.format(
            current_metrics=current_metrics_summary,
            candidate_goal=candidate_goal,
            history_context=history_context,
            gradient_memory=self.gradient_memory.summary(),
            faq_context=faq_context,
            current_rules=current_rules_text,
            badcases=badcases_json,
        )
        texts = safe_generate_batch(self.llm, [final_prompt], 3200, 0.2, 1.0, max_limit=4096)
        raw = (texts[0] if texts else "").strip()
        parsed = parse_model_json(raw)
        if self.config.debug:
            print("\n[debug] STEP_A_RAW_HEAD:\n", raw[:1200])
            print("[debug] STEP_A_KEYS:", list(parsed.keys()) if isinstance(parsed, dict) else type(parsed))
        required = {"error_buckets", "top_conflicts", "textual_gradient", "must_not_change", "priority_summary", "risk_summary"}
        gradient_required = {"over_general_rules", "under_covered_cases", "conflict_rules", "l2_boundary_errors", "edit_direction"}
        if not isinstance(parsed, dict) or not required.issubset(parsed.keys()):
            return {}
        gradient = parsed.get("textual_gradient")
        if not isinstance(gradient, dict) or not gradient_required.issubset(gradient.keys()):
            return {}
        if not isinstance(parsed.get("error_buckets"), list) or not parsed.get("error_buckets"):
            return {}
        return parsed

    def build_textual_gradient_summary(self, analysis: Dict[str, Any]) -> str:
        gradient = analysis.get("textual_gradient", {}) if isinstance(analysis, dict) else {}
        if not isinstance(gradient, dict):
            return ""
        return json.dumps({
            "edit_direction": gradient.get("edit_direction", ""),
            "over_general_rules": gradient.get("over_general_rules", []),
            "under_covered_cases": gradient.get("under_covered_cases", []),
            "conflict_rules": gradient.get("conflict_rules", []),
            "l2_boundary_errors": gradient.get("l2_boundary_errors", []),
        }, ensure_ascii=False)

    def apply_section_updates_to_rules(self, current_rules_text: str, updated_sections: Dict[str, str]) -> str:
        header, sections, order = split_rules_text_sections(current_rules_text)
        merged = dict(sections)
        for key, value in updated_sections.items():
            k = normalize_text(key)
            v = normalize_text(value)
            if k not in merged or not v:
                continue
            if "\\n" in v:
                v = v.replace("\\n", "\n")
            if not re.match(rf"^\s*{re.escape(k)}\.\s*", v):
                continue
            merged[k] = v
        return merge_rules_text_sections(header, merged, order)

    def llm_rewrite_rules_by_sections(
        self,
        current_rules_text: str,
        current_metrics_summary: str,
        analysis: Dict[str, Any],
        mixed_badcases: List[Record],
        candidate_goal: str,
        history_context: str,
        temperature: float,
    ) -> str:
        _, current_sections, section_order = split_rules_text_sections(current_rules_text)
        if not current_sections or not section_order:
            return ""
        badcases_json = json.dumps([
            {
                "query": x.get("query", ""),
                "gold": x.get("gold", x.get("gold_l1", "")),
                "pred": x.get("pred", ""),
                "gold_l2": x.get("gold_l2", ""),
                "pred_l2": x.get("pred_l2", ""),
                "type": x.get("type", ""),
                "trigger_tags": x.get("trigger_tags", []),
            }
            for x in mixed_badcases
        ], ensure_ascii=False)
        analysis_json = json.dumps(analysis, ensure_ascii=False)
        sections_json = json.dumps(current_sections, ensure_ascii=False)
        faq_context = self.build_faq_context(mixed_badcases)
        section_len_hint = "、".join(f"section {k} 约 {len(v)} 字" for k, v in current_sections.items())
        max_sections = 3

        prompt = r"""
你是“结构化分类规则工程师”。
任务：只对 CURRENT_RULES 中最相关的 1-2 个章节做局部改写，其他章节保持原样。

硬约束：
1) 直接输出一个 JSON 对象，不要输出任何其他文字、说明、代码块标记
2) JSON 格式：{{"updated_sections":{{"章节编号":"章节完整文本"}}}}
3) key 只能是 CURRENT_RULE_SECTIONS 里已有的章节编号，最多更新 {max_sections} 个 section
4) value 必须是该章节完整文本，首行以对应编号开头，如 "2. ..."
5) 换行写成 "\n"
6) 严禁添加子编号、示例查询列表、输出格式说明、分类体系树状图
7) 每个 section 长度必须与原 section 相近（{section_len_hint}），严禁超过原长度的 1.5 倍
8) 只做最小改动：增删改几个关键词/短句即可，保留原句结构
9) 只允许围绕 textual_gradient.edit_direction 指定的边界改写，不要顺手优化无关章节
10) 必须参考 HISTORY_CONTEXT：历史上被拒绝/造成回归的改法不要重复
11) 若 textual_gradient.l2_boundary_errors 非空，优先澄清对应二级标签边界
12) FAQ_CONTEXT 是业务判定证据，只允许辅助做局部边界澄清；不得直接复制 FAQ 示例列表进规则

[CURRENT_METRICS]
{current_metrics}
[/CURRENT_METRICS]

[TARGET_GOAL]
{candidate_goal}
[/TARGET_GOAL]

[HISTORY_CONTEXT]
{history_context}
[/HISTORY_CONTEXT]

[GRADIENT_MEMORY]
{gradient_memory}
[/GRADIENT_MEMORY]

[TEXTUAL_GRADIENT]
{textual_gradient}
[/TEXTUAL_GRADIENT]

[FAQ_CONTEXT]
{faq_context}
[/FAQ_CONTEXT]

[STEP_A_ANALYSIS]
{analysis}
[/STEP_A_ANALYSIS]

[CURRENT_RULE_SECTIONS]
{sections}
[/CURRENT_RULE_SECTIONS]

[REPRESENTATIVE_BADCASES]
{badcases}
[/REPRESENTATIVE_BADCASES]

直接输出 JSON：""".strip()
        final_prompt = prompt.format(
            max_sections=max_sections,
            section_len_hint=section_len_hint,
            current_metrics=current_metrics_summary,
            candidate_goal=candidate_goal,
            history_context=history_context,
            gradient_memory=self.gradient_memory.summary(),
            textual_gradient=self.build_textual_gradient_summary(analysis),
            faq_context=faq_context,
            analysis=analysis_json,
            sections=sections_json,
            badcases=badcases_json,
        )
        texts = safe_generate_batch(self.llm, [final_prompt], 1600, temperature, 1.0, max_limit=2400)
        raw = (texts[0] if texts else "").strip()
        parsed = parse_model_json(raw)
        if self.config.debug:
            print("\n[debug] STEP_B_SECTION_RAW_HEAD:\n", raw[:1200])
        if not isinstance(parsed, dict) or not isinstance(parsed.get("updated_sections"), dict):
            return ""
        updates = parsed.get("updated_sections")
        if not updates or len(updates) > max_sections:
            return ""
        normalized: Dict[str, str] = {}
        for key, value in updates.items():
            k = normalize_text(key)
            v = normalize_text(value)
            if k not in current_sections or not v:
                return ""
            if "\\n" in v:
                v = v.replace("\\n", "\n")
            if not re.match(rf"^\s*{re.escape(k)}\.\s*", v):
                return ""
            orig_len = len(current_sections[k])
            if orig_len > 0 and len(v) > orig_len * 1.5:
                return ""
            normalized[k] = v
        new_rules = self.apply_section_updates_to_rules(current_rules_text, normalized)
        if new_rules.strip() == current_rules_text.strip():
            return ""
        return new_rules

    def llm_rewrite_rules_minimal(
        self,
        current_rules_text: str,
        current_metrics_summary: str,
        analysis: Dict[str, Any],
        mixed_badcases: List[Record],
        candidate_goal: str,
        history_context: str,
        temperature: float,
    ) -> str:
        max_allowed_len = int(len(current_rules_text) * self.config.max_rule_expand_ratio)
        badcases_json = json.dumps([
            {
                "query": x.get("query", ""),
                "gold": x.get("gold", x.get("gold_l1", "")),
                "pred": x.get("pred", ""),
                "gold_l2": x.get("gold_l2", ""),
                "pred_l2": x.get("pred_l2", ""),
                "type": x.get("type", ""),
                "trigger_tags": x.get("trigger_tags", []),
            }
            for x in mixed_badcases
        ], ensure_ascii=False)
        faq_context = self.build_faq_context(mixed_badcases)
        prompt = r"""
你是“结构化分类规则工程师”。基于 STEP_A_ANALYSIS 对 CURRENT_RULES 做最小改动。

硬约束：
1) 直接输出 JSON 对象，前后不要有任何文字或代码块标记
2) JSON 只有一个字段 new_rules_text，值是完整规则文本
3) 换行写成 "\n"
4) 只能在 CURRENT_RULES 基础上增删改几个短句/关键词，严禁重写整个规则
5) 新规则总长度不超过 {max_allowed_len} 字符（当前约 {current_rules_len} 字符）
6) 必须优先依据 TEXTUAL_GRADIENT.edit_direction 修改；不要平均改写所有规则
7) 必须参考 HISTORY_CONTEXT，避免重复历史拒绝方向
8) FAQ_CONTEXT 是业务判定证据，只允许辅助做局部边界澄清；不得直接复制 FAQ 示例列表进规则

[CURRENT_METRICS]
{current_metrics}
[/CURRENT_METRICS]

[TARGET_GOAL]
{candidate_goal}
[/TARGET_GOAL]

[HISTORY_CONTEXT]
{history_context}
[/HISTORY_CONTEXT]

[GRADIENT_MEMORY]
{gradient_memory}
[/GRADIENT_MEMORY]

[TEXTUAL_GRADIENT]
{textual_gradient}
[/TEXTUAL_GRADIENT]

[FAQ_CONTEXT]
{faq_context}
[/FAQ_CONTEXT]

[STEP_A_ANALYSIS]
{analysis}
[/STEP_A_ANALYSIS]

[CURRENT_RULES]
{current_rules}
[/CURRENT_RULES]

[REPRESENTATIVE_BADCASES]
{badcases}
[/REPRESENTATIVE_BADCASES]

直接输出 JSON：""".strip()
        final_prompt = prompt.format(
            max_allowed_len=max_allowed_len,
            current_rules_len=len(current_rules_text),
            current_metrics=current_metrics_summary,
            candidate_goal=candidate_goal,
            history_context=history_context,
            gradient_memory=self.gradient_memory.summary(),
            textual_gradient=self.build_textual_gradient_summary(analysis),
            faq_context=faq_context,
            analysis=json.dumps(analysis, ensure_ascii=False),
            current_rules=current_rules_text,
            badcases=badcases_json,
        )
        texts = safe_generate_batch(self.llm, [final_prompt], 1800, temperature, 1.0, max_limit=2600)
        raw = (texts[0] if texts else "").strip()
        parsed = parse_model_json(raw)
        value = ""
        if isinstance(parsed, dict):
            value = normalize_text(parsed.get("new_rules_text"))
        if not value:
            value = extract_json_string_field(raw, "new_rules_text")
        if "\\n" in value:
            value = value.replace("\\n", "\n")
        value = value.strip()
        if not value or len(value) < 80 or len(value) > max_allowed_len or value == current_rules_text.strip():
            return ""
        return value

    def llm_regression_refine(
        self,
        base_rules_text: str,
        candidate_rules_text: str,
        regression_badcases: List[Record],
        accept_info: Dict[str, Any],
        candidate_goal: str,
        changed_sections: List[str],
        attempt_idx: int,
    ) -> str:
        _, candidate_sections, section_order = split_rules_text_sections(candidate_rules_text)
        if not candidate_sections or not section_order:
            return ""
        target_sections = [x for x in changed_sections if x in candidate_sections]
        if not target_sections:
            target_sections = section_order[:2]
        target_sections = target_sections[:3]
        section_payload = {k: candidate_sections[k] for k in target_sections}
        regressions_json = json.dumps([
            {
                "query": x.get("query", ""),
                "gold": x.get("gold", x.get("gold_l1", "")),
                "pred": x.get("pred", ""),
                "gold_l2": x.get("gold_l2", ""),
                "pred_l2": x.get("pred_l2", ""),
                "type": x.get("type", ""),
                "trigger_tags": x.get("trigger_tags", []),
            }
            for x in regression_badcases[:24]
        ], ensure_ascii=False)
        prompt = r"""
你是“分类规则回归修复工程师”。
任务：CANDIDATE_RULES 在验证集上有收益，但造成 regression badcases。请只对候选规则中最相关的章节做最小收窄，保留收益方向，减少回归。

硬约束：
1) 直接输出 JSON 对象，前后不要有任何文字、说明或代码块标记
2) JSON 格式必须是：{{"updated_sections":{{"章节编号":"章节完整文本"}}}}
3) key 只能来自 CANDIDATE_RULE_SECTIONS，最多更新 2 个章节
4) value 必须是该章节完整文本，首行必须以对应编号开头，如 "2. ..."
5) 换行写成 "\n"
6) 只能收窄候选规则：增加排除条件、边界限制、反例约束；不要扩大正类覆盖
7) 必须针对 REGRESSION_BADCASES 中的误伤模式修补，尤其是 L1回归错误、L2回归错误
8) 不要重写整套规则，不要添加示例列表，不要改输出格式
9) 每个章节长度不得超过原章节 1.35 倍

[TARGET_GOAL]
{candidate_goal}
[/TARGET_GOAL]

[ACCEPT_INFO]
{accept_info}
[/ACCEPT_INFO]

[REGRESSION_BADCASES]
{regressions}
[/REGRESSION_BADCASES]

[CANDIDATE_RULE_SECTIONS]
{sections}
[/CANDIDATE_RULE_SECTIONS]

直接输出 JSON：""".strip()
        final_prompt = prompt.format(
            candidate_goal=candidate_goal,
            accept_info=json.dumps(accept_info, ensure_ascii=False),
            regressions=regressions_json,
            sections=json.dumps(section_payload, ensure_ascii=False),
        )
        texts = safe_generate_batch(self.llm, [final_prompt], 1200, self.config.refine_temperature, 1.0, max_limit=1800)
        raw = (texts[0] if texts else "").strip()
        parsed = parse_model_json(raw)
        if self.config.debug:
            print(f"\n[debug] REGRESSION_REFINE_{attempt_idx}_RAW_HEAD:\n", raw[:1200])
        if not isinstance(parsed, dict) or not isinstance(parsed.get("updated_sections"), dict):
            return ""
        updates = parsed.get("updated_sections")
        if not updates or len(updates) > 2:
            return ""
        normalized: Dict[str, str] = {}
        for key, value in updates.items():
            k = normalize_text(key)
            v = normalize_text(value)
            if k not in section_payload or not v:
                return ""
            if "\\n" in v:
                v = v.replace("\\n", "\n")
            if not re.match(rf"^\s*{re.escape(k)}\.\s*", v):
                return ""
            orig_len = len(candidate_sections[k])
            if orig_len > 0 and len(v) > orig_len * 1.35:
                return ""
            normalized[k] = v
        refined = self.apply_section_updates_to_rules(candidate_rules_text, normalized)
        if refined.strip() in (candidate_rules_text.strip(), base_rules_text.strip()):
            return ""
        return refined

    def propose_rules_2step(
        self,
        current_rules_text: str,
        metrics_summary: str,
        mixed_badcases: List[Record],
        candidate_goal: str,
        history_context: str,
        temperature_b: float,
    ) -> Tuple[str, Dict[str, Any]]:
        analysis = self.llm_error_analysis(
            current_rules_text=current_rules_text,
            current_metrics_summary=metrics_summary,
            mixed_badcases=mixed_badcases,
            candidate_goal=candidate_goal,
            history_context=history_context,
        )
        if not analysis:
            return "", {}
        section_rules = self.llm_rewrite_rules_by_sections(
            current_rules_text=current_rules_text,
            current_metrics_summary=metrics_summary,
            analysis=analysis,
            mixed_badcases=mixed_badcases,
            candidate_goal=candidate_goal,
            history_context=history_context,
            temperature=temperature_b,
        )
        if section_rules:
            return section_rules, analysis
        return self.llm_rewrite_rules_minimal(
            current_rules_text=current_rules_text,
            current_metrics_summary=metrics_summary,
            analysis=analysis,
            mixed_badcases=mixed_badcases,
            candidate_goal=candidate_goal,
            history_context=history_context,
            temperature=temperature_b,
        ), analysis

    def validate_rules_text_candidate(self, new_rules: str, current_rules: str, candidate_goal: str = "") -> Tuple[bool, str]:
        text = normalize_text(new_rules)
        if not text:
            return False, "empty"
        if len(text) > len(current_rules) * self.config.max_rule_expand_ratio:
            return False, "too_long"
        for marker in self.task.required_rule_markers:
            if marker not in text:
                return False, f"missing_marker:{marker}"
        _, sections, _ = split_rules_text_sections(text)
        if sections and len(sections) < 2:
            return False, "too_few_sections"
        lines = [x for x in text.splitlines() if x.strip()]
        if len(lines) < 5:
            return False, "too_few_lines"
        if text[-1] in "，、：:（(【[":
            return False, f"bad_tail:{text[-1]}"
        stats = line_diff_stats(current_rules, text)
        if stats["changed_lines"] > max(28, int(len(current_rules.splitlines()) * 0.45)):
            return False, "diff_too_large"
        risky_words = ["一律", "全部", "任何", "所有"]
        if any(w in text and w not in current_rules for w in risky_words):
            return False, "new_absolute_word"
        return True, "ok"

    def analyze_rules_complexity(self, rules_text: str) -> Dict[str, Any]:
        text = normalize_text(rules_text)
        lines = [x.strip() for x in text.splitlines() if x.strip()]
        repeated = 0
        terms = ["优先", "默认", "只有", "不确定", "通常", "必须", "归"]
        keyword_counts = {t: text.count(t) for t in terms}
        for t in terms:
            c = text.count(t)
            if c > 3:
                repeated += c - 3
        score = len(text) / 1000.0 + len(lines) / 40.0 + repeated / 20.0 + sum(keyword_counts.values()) / 80.0
        return {"n_chars": len(text), "n_lines": len(lines), "repeated_terms_overuse": repeated, "keyword_counts": keyword_counts, "complexity_score": round(score, 4)}

    def complexity_penalty(self, rules_text: str, base_rules_text: str) -> float:
        cand = self.analyze_rules_complexity(rules_text)
        base = self.analyze_rules_complexity(base_rules_text)
        delta = max(0.0, cand["complexity_score"] - base["complexity_score"])
        return round(delta * self.config.complexity_penalty_alpha, 6)

    def accept_candidate(
        self,
        curr_metrics: Dict[str, Any],
        cand_metrics: Dict[str, Any],
        curr_anchor_counts: Dict[str, int],
        cand_anchor_counts: Dict[str, int],
        regression_counts: Dict[str, int],
        valid_size: int,
        cand_rules: str,
        current_rules: str,
    ) -> Tuple[bool, Dict[str, Any]]:
        curr_l1 = float(curr_metrics.get("l1_accuracy", 0.0))
        cand_l1 = float(cand_metrics.get("l1_accuracy", 0.0))
        curr_binary = float(curr_metrics.get("binary_accuracy", 0.0))
        cand_binary = float(cand_metrics.get("binary_accuracy", 0.0))
        curr_l2 = float(curr_metrics.get("l2_accuracy", 0.0))
        cand_l2 = float(cand_metrics.get("l2_accuracy", 0.0))
        curr_fp = int(curr_metrics.get("fp", 0))
        cand_fp = int(cand_metrics.get("fp", 0))

        l1_gain = cand_l1 - curr_l1
        binary_gain = cand_binary - curr_binary
        l2_gain = cand_l2 - curr_l2
        l1_slack_samples = max(0, round((curr_l1 - cand_l1) * max(valid_size, 1)))
        base_score = self.score_metrics(curr_metrics)
        cand_score = self.score_metrics(cand_metrics)
        penalty = self.complexity_penalty(cand_rules, current_rules)
        fp_penalty = max(0, cand_fp - curr_fp) * self.config.false_positive_penalty_alpha / max(valid_size, 1)
        margin = cand_score - base_score - penalty - fp_penalty

        anchor_l1_drop = curr_anchor_counts.get("l1", 0) - cand_anchor_counts.get("l1", 0)
        anchor_l2_drop = curr_anchor_counts.get("l2", 0) - cand_anchor_counts.get("l2", 0)
        regression_l1 = int(regression_counts.get("l1", 0))
        regression_l2 = int(regression_counts.get("l2", 0))
        regression_l2_excess = max(0, regression_l2 - self.config.max_regression_l2_abs)
        regression_l2_penalty = regression_l2_excess * self.config.regression_l2_soft_penalty
        margin -= regression_l2_penalty

        custom_objective = normalize_text(getattr(self.config, "objective_mode", "auto")).lower() not in {"", "auto", "default", "legacy"}
        reasons = {
            "l1_improved": l1_gain > 0,
            "l1_tie_binary_improved": abs(l1_gain) <= (1.5 / max(valid_size, 1)) and binary_gain > 1e-4,
            "binary_led_accept": binary_gain >= self.config.binary_gain_for_l1_slack and l1_slack_samples <= self.config.l1_slack_samples,
            "l2_led_accept": l2_gain >= self.config.l2_gain_for_l1_slack and l1_slack_samples <= self.config.l1_slack_samples,
            "objective_led_accept": custom_objective and margin > 0,
            "regression_l1_ok": regression_l1 <= self.config.max_regression_l1_abs,
            "regression_l2_ok": regression_l2 <= self.config.max_regression_l2_abs,
            "anchor_l1_ok": anchor_l1_drop <= self.config.max_anchor_l1_drop,
            "anchor_l2_ok": anchor_l2_drop <= self.config.max_anchor_l2_drop,
            "l1_hard_reject": l1_slack_samples > self.config.l1_hard_reject_samples,
            "margin_positive": margin > 0,
        }
        common_ok = (
            reasons["regression_l1_ok"]
            and reasons["anchor_l1_ok"]
            and reasons["anchor_l2_ok"]
            and reasons["margin_positive"]
            and (custom_objective or not reasons["l1_hard_reject"])
        )
        base_ok = (reasons["l1_improved"] or reasons["l1_tie_binary_improved"]) and cand_binary >= curr_binary - 1e-6
        ok = common_ok and (base_ok or reasons["binary_led_accept"] or reasons["l2_led_accept"] or reasons["objective_led_accept"])

        if reasons["l1_hard_reject"] and not custom_objective:
            ok = False

        if self.config.debug:
            print("[debug] accept_candidate", json.dumps({"reasons": reasons, "margin": margin}, ensure_ascii=False))

        info = {
            "curr_score": round(base_score, 6),
            "cand_score": round(cand_score, 6),
            "effective_margin": round(margin, 6),
            "curr_l1_acc": round(curr_l1, 6),
            "cand_l1_acc": round(cand_l1, 6),
            "curr_binary_acc": round(curr_binary, 6),
            "cand_binary_acc": round(cand_binary, 6),
            "curr_l2_acc": round(curr_l2, 6),
            "cand_l2_acc": round(cand_l2, 6),
            "l1_gain": round(l1_gain, 6),
            "binary_gain": round(binary_gain, 6),
            "l2_gain": round(l2_gain, 6),
            "l1_slack_samples": l1_slack_samples,
            "anchor_l1_drop": anchor_l1_drop,
            "anchor_l2_drop": anchor_l2_drop,
            "regression_l1": regression_l1,
            "regression_l2": regression_l2,
            "regression_l2_excess": regression_l2_excess,
            "regression_l2_penalty": round(regression_l2_penalty, 6),
            "complexity_penalty": penalty,
            "false_positive_penalty": round(fp_penalty, 6),
            "accept_path": "l2_led" if reasons["l2_led_accept"] and not base_ok else ("binary_led" if reasons["binary_led_accept"] and not base_ok else "base"),
            "reasons": reasons,
        }
        return ok, info

    def choose_candidate_goal(self, idx: int, cluster_goals: List[str]) -> str:
        if idx < len(cluster_goals):
            return cluster_goals[idx]
        return self.task.default_candidate_goal(idx - len(cluster_goals))

    def improve_one_round(
        self,
        train_set: List[Record],
        valid_set: List[Record],
        anchor_set: List[Record],
        current_rules: str,
        recent_badcases: List[Record],
        recent_valid_badcases: List[Record],
        persistent_badcases: List[Record],
        regression_badcases: List[Record],
        current_valid_pred_map: PredMap,
        round_idx: int,
        seed: int,
    ) -> Tuple[str, Dict[str, Any], Dict[str, Any], PredMap, Dict[str, Any]]:
        eval_set = valid_set if valid_set else train_set
        base_train_metrics, _, _, _ = self.run_eval_collect_badcases(train_set, current_rules, return_pred_map=False)
        base_valid_metrics, _, _, base_valid_pred_map = self.run_eval_collect_badcases(eval_set, current_rules, return_pred_map=True)
        base_anchor_eval = self.eval_anchor_set(anchor_set, current_rules)
        best_rules = current_rules
        best_train_metrics = base_train_metrics
        best_valid_metrics = base_valid_metrics
        best_valid_pred_map = base_valid_pred_map or {}
        best_anchor_counts = base_anchor_eval["counts"]
        best_accept_info: Dict[str, Any] = {}

        recent_focus = dedup_errors(recent_badcases + recent_valid_badcases)
        anchor_badcases = base_anchor_eval["badcases"]
        metrics_summary = self.metrics_summary(base_valid_metrics)
        cluster_goals = self.build_cluster_targeted_goals(recent_badcases, recent_valid_badcases, persistent_badcases, regression_badcases)
        prescreen_set = self.build_prescreen_set([recent_focus, persistent_badcases, regression_badcases, anchor_set], seed=seed)
        base_pre_metrics, _, _, _ = self.run_eval_collect_badcases(prescreen_set, current_rules, return_pred_map=False)
        base_pre_score = self.score_metrics(base_pre_metrics)

        n_explore = self.config.n_candidates
        n_refine = max(2, self.config.n_candidates // 3)
        best_explore_rules = current_rules
        best_explore_score = self.score_metrics(base_valid_metrics)
        pareto_candidates: List[Dict[str, Any]] = []

        def update_pareto_candidate(summary: Dict[str, Any]) -> None:
            pareto_candidates.append(summary)
            def key_fn(x: Dict[str, Any]) -> Tuple[float, float, float, float]:
                return (
                    float(x.get("score_after", 0.0)),
                    float(x.get("l2_delta", 0.0)),
                    -float(x.get("regression_total", 0.0)),
                    float(x.get("l1_delta", 0.0)),
                )
            pareto_candidates.sort(key=key_fn, reverse=True)
            del pareto_candidates[self.config.pareto_frontier_size:]

        def eval_and_accept(cand_rules: str, phase: str, k: int, total: int, goal: str, analysis: Dict[str, Any], parent_rules: Optional[str] = None) -> Dict[str, Any]:
            nonlocal best_rules, best_train_metrics, best_valid_metrics, best_valid_pred_map, best_anchor_counts, best_accept_info
            reference_rules = parent_rules or current_rules
            result: Dict[str, Any] = {
                "ok": False,
                "reward": -1.0,
                "candidate_rules": cand_rules,
                "train_metrics": {},
                "valid_metrics": {},
                "valid_pred_map": {},
                "accept_info": {},
                "reject_reason": "",
            }
            valid_rules, invalid_reason = self.validate_rules_text_candidate(cand_rules, reference_rules, goal)
            if not valid_rules:
                print(f"    [{phase} {k+1}/{total}] invalid_rules {invalid_reason} | skip")
                self.gradient_memory.update_from_analysis(analysis, rejected=True)
                result["reject_reason"] = f"invalid_rules:{invalid_reason}"
                return result
            pre_metrics, _, _, _ = self.run_eval_collect_badcases(prescreen_set, cand_rules, return_pred_map=False)
            pre_score = self.score_metrics(pre_metrics)
            if pre_score + 1e-9 < base_pre_score - 0.01:
                print(f"    [{phase} {k+1}/{total}] prescreen worse {base_pre_score:.4f} -> {pre_score:.4f} | skip")
                self.gradient_memory.update_from_analysis(analysis, rejected=True)
                result["reward"] = pre_score - base_pre_score
                result["reject_reason"] = "prescreen_worse"
                return result
            cand_train_metrics, _, _, _ = self.run_eval_collect_badcases(train_set, cand_rules, return_pred_map=False)
            cand_valid_metrics, _, cand_valid_results, cand_valid_pred_map = self.run_eval_collect_badcases(eval_set, cand_rules, return_pred_map=True)
            cand_anchor_eval = self.eval_anchor_set(anchor_set, cand_rules)
            regressions, regression_counts = self.build_regression_badcases(current_valid_pred_map, cand_valid_results)
            ok, accept_info = self.accept_candidate(
                curr_metrics=base_valid_metrics,
                cand_metrics=cand_valid_metrics,
                curr_anchor_counts=base_anchor_eval["counts"],
                cand_anchor_counts=cand_anchor_eval["counts"],
                regression_counts=regression_counts,
                valid_size=len(eval_set),
                cand_rules=cand_rules,
                current_rules=reference_rules,
            )
            changed_sections = changed_section_keys(reference_rules, cand_rules)
            refine_attempts: List[Dict[str, Any]] = []
            if (
                self.config.enable_regression_refine
                and not ok
                and float(accept_info.get("l2_gain", 0.0)) > 0
                and (int(accept_info.get("regression_l1", 0)) > 0 or int(accept_info.get("regression_l2", 0)) > 0)
                and regressions
            ):
                for refine_idx in range(self.config.max_refine_attempts):
                    refined_rules = self.llm_regression_refine(
                        base_rules_text=reference_rules,
                        candidate_rules_text=cand_rules,
                        regression_badcases=regressions,
                        accept_info=accept_info,
                        candidate_goal=goal,
                        changed_sections=changed_sections,
                        attempt_idx=refine_idx + 1,
                    )
                    if not refined_rules:
                        refine_attempts.append({"attempt": refine_idx + 1, "status": "empty"})
                        continue
                    refined_valid, refined_invalid_reason = self.validate_rules_text_candidate(refined_rules, reference_rules, goal)
                    if not refined_valid:
                        refine_attempts.append({"attempt": refine_idx + 1, "status": "invalid", "reason": refined_invalid_reason})
                        continue
                    refined_train_metrics, _, _, _ = self.run_eval_collect_badcases(train_set, refined_rules, return_pred_map=False)
                    refined_valid_metrics, _, refined_valid_results, refined_valid_pred_map = self.run_eval_collect_badcases(eval_set, refined_rules, return_pred_map=True)
                    refined_anchor_eval = self.eval_anchor_set(anchor_set, refined_rules)
                    refined_regressions, refined_regression_counts = self.build_regression_badcases(current_valid_pred_map, refined_valid_results)
                    refined_ok, refined_accept_info = self.accept_candidate(
                        curr_metrics=base_valid_metrics,
                        cand_metrics=refined_valid_metrics,
                        curr_anchor_counts=base_anchor_eval["counts"],
                        cand_anchor_counts=refined_anchor_eval["counts"],
                        regression_counts=refined_regression_counts,
                        valid_size=len(eval_set),
                        cand_rules=refined_rules,
                        current_rules=reference_rules,
                    )
                    refine_attempts.append({
                        "attempt": refine_idx + 1,
                        "status": "evaluated",
                        "accepted": refined_ok,
                        "score_after": round(self.score_metrics(refined_valid_metrics), 6),
                        "l1_delta": round(refined_valid_metrics["l1_accuracy"] - base_valid_metrics["l1_accuracy"], 6),
                        "binary_delta": round(refined_valid_metrics["binary_accuracy"] - base_valid_metrics["binary_accuracy"], 6),
                        "l2_delta": round(refined_valid_metrics.get("l2_accuracy", 0.0) - base_valid_metrics.get("l2_accuracy", 0.0), 6),
                        "regression_l1": refined_regression_counts.get("l1", 0),
                        "regression_l2": refined_regression_counts.get("l2", 0),
                        "accept_info": refined_accept_info,
                    })
                    if self.score_metrics(refined_valid_metrics) >= self.score_metrics(cand_valid_metrics) or refined_ok:
                        cand_rules = refined_rules
                        cand_train_metrics = refined_train_metrics
                        cand_valid_metrics = refined_valid_metrics
                        cand_valid_results = refined_valid_results
                        cand_valid_pred_map = refined_valid_pred_map
                        cand_anchor_eval = refined_anchor_eval
                        regressions = refined_regressions
                        regression_counts = refined_regression_counts
                        ok = refined_ok
                        accept_info = refined_accept_info
                        changed_sections = changed_section_keys(reference_rules, cand_rules)
                    if refined_ok:
                        break

            reward = accept_info.get("effective_margin", self.score_metrics(cand_valid_metrics) - self.score_metrics(base_valid_metrics))
            if not ok:
                reward -= 0.05
            print(
                f"    [{phase} {k+1}/{total}] goal={goal[:22]}... | "
                f"train_l1={cand_train_metrics['l1_accuracy']:.4f} "
                f"valid_l1={cand_valid_metrics['l1_accuracy']:.4f} "
                f"valid_2cls={cand_valid_metrics['binary_accuracy']:.4f} "
                f"valid_l2={cand_valid_metrics.get('l2_accuracy', 0.0):.4f} "
                f"anchor_l1={cand_anchor_eval['counts']['l1']}/{len(anchor_set)} "
                f"anchor_l2={cand_anchor_eval['counts']['l2']}/{cand_anchor_eval['counts'].get('l2_total', 0)} "
                f"reg_l1={regression_counts['l1']} reg_l2={regression_counts['l2']} "
                f"reward={reward:.4f} accept={ok}"
            )
            update_pareto_candidate({
                "round": round_idx,
                "phase": phase,
                "goal": goal,
                "accepted": ok,
                "score_after": round(self.score_metrics(cand_valid_metrics), 6),
                "l1_delta": round(cand_valid_metrics["l1_accuracy"] - base_valid_metrics["l1_accuracy"], 6),
                "binary_delta": round(cand_valid_metrics["binary_accuracy"] - base_valid_metrics["binary_accuracy"], 6),
                "l2_delta": round(cand_valid_metrics.get("l2_accuracy", 0.0) - base_valid_metrics.get("l2_accuracy", 0.0), 6),
                "regression_total": int(regression_counts.get("l1", 0)) + int(regression_counts.get("l2", 0)),
                "regression_l1": int(regression_counts.get("l1", 0)),
                "regression_l2": int(regression_counts.get("l2", 0)),
                "changed_sections": changed_sections,
            })
            self.history_log.append({
                "round": round_idx,
                "phase": phase,
                "goal": goal,
                "accepted": ok,
                "reward": round(float(reward), 6),
                "score_before": round(self.score_metrics(base_valid_metrics), 6),
                "score_after": round(self.score_metrics(cand_valid_metrics), 6),
                "l1_delta": round(cand_valid_metrics["l1_accuracy"] - base_valid_metrics["l1_accuracy"], 6),
                "binary_delta": round(cand_valid_metrics["binary_accuracy"] - base_valid_metrics["binary_accuracy"], 6),
                "l2_delta": round(cand_valid_metrics.get("l2_accuracy", 0.0) - base_valid_metrics.get("l2_accuracy", 0.0), 6),
                "reject_reasons": {k2: v for k2, v in accept_info.get("reasons", {}).items() if not v},
                "accept_info": accept_info,
                "changed_sections": changed_sections,
                "regression_badcases": regressions[:10],
                "regression_refine_attempts": refine_attempts,
            })
            self.gradient_memory.update_from_analysis(analysis, accepted=ok, rejected=not ok)
            if ok:
                cand_effective = self.score_metrics(cand_valid_metrics) - self.complexity_penalty(cand_rules, reference_rules)
                best_effective = self.score_metrics(best_valid_metrics) - self.complexity_penalty(best_rules, current_rules)
                if cand_effective > best_effective or (abs(cand_effective - best_effective) < 1e-9 and cand_anchor_eval["counts"]["joint"] > best_anchor_counts.get("joint", 0)):
                    best_rules = cand_rules
                    best_train_metrics = cand_train_metrics
                    best_valid_metrics = cand_valid_metrics
                    best_valid_pred_map = cand_valid_pred_map or {}
                    best_anchor_counts = cand_anchor_eval["counts"]
                    best_accept_info = accept_info
            result.update({
                "ok": ok,
                "reward": float(reward),
                "train_metrics": cand_train_metrics,
                "valid_metrics": cand_valid_metrics,
                "valid_pred_map": cand_valid_pred_map or {},
                "accept_info": accept_info,
                "reject_reason": "" if ok else "acceptance_reject",
            })
            return result

        if self.config.search_mode == "mcts":
            budget = self.config.mcts_iterations or (n_explore + n_refine)
            root_score = self.score_metrics(base_valid_metrics)
            nodes: List[Dict[str, Any]] = [{
                "id": 0,
                "parent": None,
                "rules": current_rules,
                "goal": "root",
                "depth": 0,
                "visits": 0,
                "value": 0.0,
                "reward": 0.0,
                "score": root_score,
                "accepted": True,
                "children": [],
            }]

            def node_ucb(node: Dict[str, Any], parent_visits: int) -> float:
                visits = max(1, int(node.get("visits", 0)))
                exploit = float(node.get("value", 0.0)) / visits
                explore = self.config.mcts_ucb_c * math.sqrt(math.log(max(parent_visits, 2)) / visits)
                depth_penalty = 0.03 * int(node.get("depth", 0))
                return exploit + explore - depth_penalty

            def select_parent() -> Dict[str, Any]:
                expandable = [x for x in nodes if int(x.get("depth", 0)) < self.config.mcts_max_depth]
                if not expandable:
                    return nodes[0]
                unvisited = [x for x in expandable if int(x.get("visits", 0)) == 0]
                if unvisited:
                    return unvisited[0]
                total_visits = sum(max(1, int(x.get("visits", 0))) for x in expandable)
                return max(expandable, key=lambda x: node_ucb(x, total_visits))

            def backpropagate(node_id: int, reward: float) -> None:
                cur_id: Optional[int] = node_id
                while cur_id is not None:
                    node = nodes[cur_id]
                    node["visits"] = int(node.get("visits", 0)) + 1
                    node["value"] = float(node.get("value", 0.0)) + reward
                    cur_id = node.get("parent")

            print(
                f"  [promptagent-mcts] iterations={budget}, ucb_c={self.config.mcts_ucb_c}, "
                f"max_depth={self.config.mcts_max_depth}"
            )
            for k in range(budget):
                parent = select_parent()
                goal = self.choose_candidate_goal(k, cluster_goals)
                mixed = self.build_mixed_badcases_for_llm(
                    recent_focus,
                    persistent_badcases,
                    regression_badcases,
                    anchor_badcases,
                    seed + k * 31 + int(parent["id"]) * 17,
                )
                temperature = self.config.explore_temperature if int(parent.get("depth", 0)) == 0 else self.config.refine_temperature
                phase = f"mcts:d{parent['depth']}"
                cand_rules, analysis = self.propose_rules_2step(
                    parent["rules"],
                    metrics_summary,
                    mixed,
                    goal,
                    self.build_history_context(),
                    temperature,
                )
                if not cand_rules:
                    print(f"    [mcts {k+1}/{budget}] parent={parent['id']} empty/parse_failed/no_diff -> skip")
                    backpropagate(int(parent["id"]), -0.05)
                    continue
                eval_result = eval_and_accept(cand_rules, phase, k, budget, goal, analysis, parent_rules=parent["rules"])
                reward = float(eval_result.get("reward", -1.0))
                node_id = len(nodes)
                child = {
                    "id": node_id,
                    "parent": parent["id"],
                    "rules": cand_rules,
                    "goal": goal,
                    "depth": int(parent.get("depth", 0)) + 1,
                    "visits": 0,
                    "value": 0.0,
                    "reward": reward,
                    "score": self.score_metrics(eval_result.get("valid_metrics", {})) if eval_result.get("valid_metrics") else root_score + reward,
                    "accepted": bool(eval_result.get("ok")),
                    "children": [],
                    "changed_sections": changed_section_keys(parent["rules"], cand_rules),
                    "reject_reason": eval_result.get("reject_reason", ""),
                }
                nodes.append(child)
                parent.setdefault("children", []).append(node_id)
                backpropagate(node_id, reward)
                print(
                    f"    [mcts {k+1}/{budget}] parent={parent['id']} -> node={node_id} "
                    f"depth={child['depth']} reward={reward:.4f} accepted={child['accepted']}"
                )

            self.history_log.append({
                "round": round_idx,
                "phase": "promptagent_mcts_summary",
                "search_mode": "mcts",
                "pareto_frontier": pareto_candidates,
                "mcts_nodes": [
                    {
                        "id": x["id"],
                        "parent": x["parent"],
                        "goal": x["goal"],
                        "depth": x["depth"],
                        "visits": x["visits"],
                        "avg_value": round(float(x.get("value", 0.0)) / max(1, int(x.get("visits", 0))), 6),
                        "reward": round(float(x.get("reward", 0.0)), 6),
                        "score": round(float(x.get("score", 0.0)), 6),
                        "accepted": x.get("accepted"),
                        "changed_sections": x.get("changed_sections", []),
                        "reject_reason": x.get("reject_reason", ""),
                    }
                    for x in nodes
                ],
            })
            if cluster_goals:
                best_accept_info["cluster_goals"] = cluster_goals[: min(len(cluster_goals), budget)]
            return best_rules, best_train_metrics, best_valid_metrics, best_valid_pred_map, best_accept_info

        print(f"  [beam phase-1 explore] n={n_explore}, temp={self.config.explore_temperature}")
        for k in range(n_explore):
            goal = self.choose_candidate_goal(k, cluster_goals)
            mixed = self.build_mixed_badcases_for_llm(recent_focus, persistent_badcases, regression_badcases, anchor_badcases, seed + k * 17)
            cand_rules, analysis = self.propose_rules_2step(
                current_rules,
                metrics_summary,
                mixed,
                goal,
                self.build_history_context(),
                self.config.explore_temperature,
            )
            if not cand_rules:
                print(f"    [explore {k+1}/{n_explore}] empty/parse_failed/no_diff -> skip")
                continue
            eval_result = eval_and_accept(cand_rules, "explore", k, n_explore, goal, analysis)
            accepted = bool(eval_result.get("ok"))
            if accepted and self.score_metrics(best_valid_metrics) > best_explore_score:
                best_explore_rules = best_rules
                best_explore_score = self.score_metrics(best_valid_metrics)

        refine_base = best_explore_rules
        refine_label = "refine(from explore)" if refine_base != current_rules else "refine(from base)"
        print(f"  [beam phase-2 refine] n={n_refine}, temp={self.config.refine_temperature}, base={refine_label}")
        mixed_refine = self.build_mixed_badcases_for_llm(recent_focus, persistent_badcases, regression_badcases, anchor_badcases, seed + 999)
        for k in range(n_refine):
            goal = self.choose_candidate_goal(n_explore + k, cluster_goals)
            cand_rules, analysis = self.propose_rules_2step(
                refine_base,
                metrics_summary,
                mixed_refine,
                goal,
                self.build_history_context(),
                self.config.refine_temperature,
            )
            if not cand_rules:
                print(f"    [refine {k+1}/{n_refine}] empty/parse_failed/no_diff -> skip")
                continue
            eval_and_accept(cand_rules, "refine", k, n_refine, goal, analysis)

        if cluster_goals:
            best_accept_info["cluster_goals"] = cluster_goals[: min(len(cluster_goals), n_explore + n_refine)]
        return best_rules, best_train_metrics, best_valid_metrics, best_valid_pred_map, best_accept_info

    def optimize(
        self,
        train_set: List[Record],
        valid_set: List[Record],
        init_rules: str,
        prior_errors: Optional[List[Record]] = None,
    ) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
        os.makedirs(self.config.out_dir, exist_ok=True)
        best_rules = init_rules
        eval_set = valid_set if valid_set else train_set
        anchor_set = self.build_anchor_set(train_set)
        memory_bank = MemoryBank(max_size=self.config.max_memory_bank_size)
        if prior_errors:
            memory_bank.update(prior_errors, round_idx=-1)
            print(f"[memory_bank] 已用 {len(prior_errors)} 条历史错误预热")

        base_train_metrics, base_train_bad, _, _ = self.run_eval_collect_badcases(train_set, best_rules, return_pred_map=False)
        base_valid_metrics, base_valid_bad, _, base_valid_pred_map = self.run_eval_collect_badcases(eval_set, best_rules, return_pred_map=True)
        base_anchor_eval = self.eval_anchor_set(anchor_set, best_rules)
        memory_bank.update(base_train_bad, round_idx=0)

        print(
            f"[baseline] train_l1={base_train_metrics['l1_accuracy']:.4f}, "
            f"train_2cls={base_train_metrics['binary_accuracy']:.4f}, "
            f"train_l2={base_train_metrics.get('l2_accuracy', 0.0):.4f}, "
            f"train_bad={len(base_train_bad)} | "
            f"valid_l1={base_valid_metrics['l1_accuracy']:.4f}, "
            f"valid_2cls={base_valid_metrics['binary_accuracy']:.4f}, "
            f"valid_l2={base_valid_metrics.get('l2_accuracy', 0.0):.4f}, "
            f"valid_bad={len(base_valid_bad)} | "
            f"anchor_l1={base_anchor_eval['counts']['l1']}/{len(anchor_set)} "
            f"anchor_l2={base_anchor_eval['counts']['l2']}/{base_anchor_eval['counts'].get('l2_total', 0)}"
        )

        self.write_text("rules_round_0.txt", best_rules)
        self.write_text("best_rules.txt", best_rules)
        best_train_metrics = base_train_metrics
        best_valid_metrics = base_valid_metrics
        prev_valid_pred_map = base_valid_pred_map or {}
        self.history_log.append({
            "round": 0,
            "train_metrics": base_train_metrics,
            "valid_metrics": base_valid_metrics,
            "anchor_metrics": base_anchor_eval["metrics"],
            "anchor_counts": base_anchor_eval["counts"],
            "train_bad_count": len(base_train_bad),
            "valid_bad_count": len(base_valid_bad),
        })

        for r in range(1, self.config.rounds + 1):
            curr_train_metrics, curr_train_bad, _, _ = self.run_eval_collect_badcases(train_set, best_rules, return_pred_map=False)
            curr_valid_metrics, curr_valid_bad, curr_valid_results, curr_valid_pred_map = self.run_eval_collect_badcases(eval_set, best_rules, return_pred_map=True)
            curr_anchor_eval = self.eval_anchor_set(anchor_set, best_rules)
            memory_bank.update(curr_train_bad, round_idx=r)
            persistent_badcases = memory_bank.get_persistent(min_seen=2)
            regression_badcases, regression_counts = self.build_regression_badcases(prev_valid_pred_map, curr_valid_results)

            print(
                f"[round {r}] current train_l1={curr_train_metrics['l1_accuracy']:.4f} "
                f"train_2cls={curr_train_metrics['binary_accuracy']:.4f} "
                f"train_l2={curr_train_metrics.get('l2_accuracy', 0.0):.4f} "
                f"bad={len(curr_train_bad)} | "
                f"valid_l1={curr_valid_metrics['l1_accuracy']:.4f} "
                f"valid_2cls={curr_valid_metrics['binary_accuracy']:.4f} "
                f"valid_l2={curr_valid_metrics.get('l2_accuracy', 0.0):.4f} "
                f"bad={len(curr_valid_bad)} | "
                f"anchor_l1={curr_anchor_eval['counts']['l1']}/{len(anchor_set)} "
                f"anchor_l2={curr_anchor_eval['counts']['l2']}/{curr_anchor_eval['counts'].get('l2_total', 0)} | "
                f"persistent={len(persistent_badcases)} | regression_l1={regression_counts['l1']} regression_l2={regression_counts['l2']}"
            )
            if not curr_train_bad:
                print("[stop] train 上没有 badcase，提前停止。")
                break

            cand_rules, cand_train_metrics, cand_valid_metrics, cand_valid_pred_map, accept_info = self.improve_one_round(
                train_set=train_set,
                valid_set=valid_set,
                anchor_set=anchor_set,
                current_rules=best_rules,
                recent_badcases=curr_train_bad,
                recent_valid_badcases=curr_valid_bad,
                persistent_badcases=persistent_badcases,
                regression_badcases=regression_badcases,
                current_valid_pred_map=curr_valid_pred_map or {},
                round_idx=r,
                seed=self.config.seed + r * 1000,
            )
            self.write_text(f"rules_round_{r}.txt", cand_rules if cand_rules else best_rules)
            accept_final = bool(cand_rules and cand_rules.strip() != best_rules.strip() and accept_info)
            if accept_final:
                print(
                    f"[round {r}] accepted: "
                    f"valid_l1 {curr_valid_metrics['l1_accuracy']:.4f} -> {cand_valid_metrics['l1_accuracy']:.4f} | "
                    f"valid_2cls {curr_valid_metrics['binary_accuracy']:.4f} -> {cand_valid_metrics['binary_accuracy']:.4f} | "
                    f"valid_l2 {curr_valid_metrics.get('l2_accuracy', 0.0):.4f} -> {cand_valid_metrics.get('l2_accuracy', 0.0):.4f} | "
                    f"accept_info={json.dumps(accept_info, ensure_ascii=False)}"
                )
                best_rules = cand_rules
                best_train_metrics = cand_train_metrics
                best_valid_metrics = cand_valid_metrics
                prev_valid_pred_map = cand_valid_pred_map or prev_valid_pred_map
                self.write_text("best_rules.txt", best_rules)
            else:
                print(f"[round {r}] 候选未通过 acceptance，保持当前规则。")
                prev_valid_pred_map = curr_valid_pred_map or prev_valid_pred_map

            self.history_log.append({
                "round": r,
                "train_metrics": curr_train_metrics,
                "valid_metrics": curr_valid_metrics,
                "anchor_metrics": curr_anchor_eval["metrics"],
                "anchor_counts": curr_anchor_eval["counts"],
                "train_bad_count": len(curr_train_bad),
                "valid_bad_count": len(curr_valid_bad),
                "persistent_bad_count": len(persistent_badcases),
                "regression_counts": regression_counts,
                "accepted": accept_final,
                "candidate_valid_metrics": cand_valid_metrics,
                "candidate_train_metrics": cand_train_metrics,
                "accept_info": accept_info,
                "gradient_memory": json.loads(self.gradient_memory.summary()),
            })
            self.write_json("history_log.json", self.history_log)

        self.write_text("best_rules.txt", best_rules)
        self.write_json("anchor_set.json", anchor_set)
        return best_rules, best_train_metrics, best_valid_metrics

    def write_text(self, name: str, content: str) -> None:
        path = os.path.join(self.config.out_dir, name)
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)

    def write_json(self, name: str, content: Any) -> None:
        path = os.path.join(self.config.out_dir, name)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(content, f, ensure_ascii=False, indent=2)
