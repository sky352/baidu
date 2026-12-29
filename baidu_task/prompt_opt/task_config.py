#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Task configuration loader for generic prompt optimization."""

import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple

from prompt_optimizer import LabelSchema, PromptOptimizationTask


Record = Dict[str, Any]


def _read_text(path: str, base_dir: str) -> str:
    real_path = path if os.path.isabs(path) else os.path.join(base_dir, path)
    with open(real_path, "r", encoding="utf-8") as f:
        return f.read().strip()


def _as_list(value: Any, name: str) -> List[str]:
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(x, str) for x in value):
        raise ValueError(f"{name} must be a list of strings")
    return value


def _as_tuple(value: Any, name: str, default: Tuple[str, ...], allow_empty: bool = False) -> Tuple[str, ...]:
    items = _as_list(value, name) if value is not None else list(default)
    if not items and not allow_empty:
        raise ValueError(f"{name} must not be empty")
    return tuple(items)


def _load_task_config(path: str) -> Tuple[Record, str]:
    base_dir = os.path.dirname(os.path.abspath(path))
    with open(path, "r", encoding="utf-8") as f:
        if not path.endswith(".json"):
            raise ValueError("Only JSON task config is supported currently")
        config = json.load(f)
    if not isinstance(config, dict):
        raise ValueError("task config must be a JSON object")
    return config, base_dir


def _resolve_text(config: Record, base_dir: str, key: str, path_key: str) -> str:
    value = config.get(key)
    path = config.get(path_key)
    if value and path:
        raise ValueError(f"Only one of {key} and {path_key} can be set")
    if path:
        return _read_text(str(path), base_dir)
    if isinstance(value, str) and value.strip():
        return value.strip()
    raise ValueError(f"Missing required text: {key} or {path_key}")


def load_prompt_task(config_path: str) -> PromptOptimizationTask:
    """Build a PromptOptimizationTask from a JSON config file."""
    config, base_dir = _load_task_config(config_path)

    name = str(config.get("name") or "prompt_opt_task")
    labels = config.get("labels")
    if not isinstance(labels, dict):
        raise ValueError("labels must be an object")

    l1_labels = _as_list(labels.get("l1"), "labels.l1")
    if not l1_labels:
        raise ValueError("labels.l1 must not be empty")
    positive_l1_labels = _as_list(labels.get("positive_l1"), "labels.positive_l1")
    l2_labels_by_l1 = labels.get("l2_by_l1") or {}
    if not isinstance(l2_labels_by_l1, dict):
        raise ValueError("labels.l2_by_l1 must be an object")
    normalized_l2 = {str(k): _as_list(v, f"labels.l2_by_l1.{k}") for k, v in l2_labels_by_l1.items()}

    aliases = config.get("aliases") or {}
    if not isinstance(aliases, dict):
        raise ValueError("aliases must be an object")
    l1_aliases = aliases.get("l1") or {}
    l2_aliases = aliases.get("l2") or {}
    if not isinstance(l1_aliases, dict) or not isinstance(l2_aliases, dict):
        raise ValueError("aliases.l1 and aliases.l2 must be objects")

    trigger_patterns = []
    for item in config.get("query_trigger_patterns") or []:
        if not isinstance(item, dict) or not item.get("name") or not item.get("pattern"):
            raise ValueError("query_trigger_patterns items must contain name and pattern")
        trigger_patterns.append((str(item["name"]), str(item["pattern"])))

    schema = LabelSchema(
        l1_labels=l1_labels,
        positive_l1_labels=positive_l1_labels,
        l2_labels_by_l1=normalized_l2,
        l1_aliases={str(k): str(v) for k, v in l1_aliases.items()},
        l2_aliases={str(k): str(v) for k, v in l2_aliases.items()},
        query_trigger_patterns=trigger_patterns,
    )

    input_cfg = config.get("input") or {}
    output_cfg = config.get("output") or {}
    if not isinstance(input_cfg, dict) or not isinstance(output_cfg, dict):
        raise ValueError("input and output must be objects")

    query_field = str(input_cfg.get("query_field", "query"))
    gold_l1_field = str(input_cfg.get("gold_l1_field", "gold"))
    gold_l2_field = str(input_cfg.get("gold_l2_field", "gold_l2"))
    query_path = str(input_cfg.get("query_path", ""))
    gold_l1_path = str(input_cfg.get("gold_l1_path", ""))
    gold_l2_path = str(input_cfg.get("gold_l2_path", ""))
    input_format = str(input_cfg.get("format", "json")).strip().lower() or "json"

    return PromptOptimizationTask(
        name=name,
        prompt_template=_resolve_text(config, base_dir, "prompt_template", "prompt_template_path"),
        default_rules_text=_resolve_text(config, base_dir, "default_rules_text", "default_rules_text_path"),
        label_schema=schema,
        query_field=query_field,
        gold_l1_field=gold_l1_field,
        gold_l2_field=gold_l2_field,
        output_l1_fields=_as_tuple(output_cfg.get("l1_fields"), "output.l1_fields", ("label",), allow_empty=False),
        output_l2_fields=_as_tuple(output_cfg.get("l2_fields"), "output.l2_fields", (), allow_empty=True),
        required_rule_markers=_as_list(config.get("required_rule_markers"), "required_rule_markers"),
        candidate_goals=_as_list(config.get("candidate_goals"), "candidate_goals"),
        input_format=input_format,
        query_path=query_path,
        gold_l1_path=gold_l1_path,
        gold_l2_path=gold_l2_path,
        query_transforms=input_cfg.get("query_transforms") or [],
        gold_l1_transforms=input_cfg.get("gold_l1_transforms") or [],
        gold_l2_transforms=input_cfg.get("gold_l2_transforms") or [],
    )


def load_runtime_defaults(config_path: str) -> Record:
    """Return optional runtime defaults that are not part of PromptOptimizationTask."""
    config, base_dir = _load_task_config(config_path)
    defaults = config.get("runtime_defaults") or {}
    if not isinstance(defaults, dict):
        raise ValueError("runtime_defaults must be an object")

    out: Record = dict(defaults)
    for key in ("input", "prior_errors", "out_dir"):
        if out.get(key) and isinstance(out[key], str) and not os.path.isabs(out[key]):
            out[key] = os.path.abspath(os.path.join(base_dir, out[key]))
    init_rule_paths = out.get("init_rule_paths") or []
    if init_rule_paths:
        out["init_rule_paths"] = [
            path if os.path.isabs(str(path)) else os.path.abspath(os.path.join(base_dir, str(path)))
            for path in init_rule_paths
        ]
    return out


def load_optimization_defaults(config_path: str) -> Record:
    """Return optional optimization objective defaults."""
    config, _ = _load_task_config(config_path)
    opt = config.get("optimization") or {}
    if not isinstance(opt, dict):
        raise ValueError("optimization must be an object")
    return dict(opt)


def load_faq_config(config_path: str) -> Record:
    """Return optional FAQ retrieval config with paths resolved relative to the task config."""
    config, base_dir = _load_task_config(config_path)
    faq = config.get("faq") or {}
    if not isinstance(faq, dict):
        raise ValueError("faq must be an object")
    out: Record = dict(faq)
    paths = out.get("paths") or []
    if paths:
        if not isinstance(paths, list):
            raise ValueError("faq.paths must be a list")
        out["paths"] = [
            path if os.path.isabs(str(path)) else os.path.abspath(os.path.join(base_dir, str(path)))
            for path in paths
        ]
    return out
