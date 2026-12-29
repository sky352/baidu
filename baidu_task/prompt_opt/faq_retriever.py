#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Lightweight FAQ retriever for prompt optimization."""

import json
import os
import re
from collections import Counter
from typing import Any, Dict, Iterable, List, Sequence, Set


Record = Dict[str, Any]


_TOKEN_RE = re.compile(r"[A-Za-z0-9_\u4e00-\u9fff]+")


def normalize_text(value: Any) -> str:
    return str(value or "").strip()


def tokenize(text: str) -> Set[str]:
    raw = normalize_text(text).lower()
    tokens = set(_TOKEN_RE.findall(raw))
    for size in (2, 3, 4):
        if len(raw) >= size:
            tokens.update(raw[i:i + size] for i in range(0, len(raw) - size + 1))
    return {x for x in tokens if x.strip()}


class FAQRetriever:
    def retrieve(self, badcases: Sequence[Record], top_k: int = 6) -> List[Record]:
        return []

    def format_context(self, badcases: Sequence[Record], top_k: int = 6) -> str:
        rows = self.retrieve(badcases, top_k=top_k)
        if not rows:
            return "无"
        payload = []
        for item in rows:
            payload.append({
                "id": item.get("id", ""),
                "question": item.get("question", ""),
                "answer": item.get("answer", ""),
                "related_labels": item.get("related_labels", []),
                "tags": item.get("tags", []),
                "score": round(float(item.get("_score", 0.0)), 4),
            })
        return json.dumps(payload, ensure_ascii=False, indent=2)


class JsonlFAQRetriever(FAQRetriever):
    def __init__(self, paths: Sequence[str], active_only: bool = False):
        self.items: List[Record] = []
        for path in paths:
            self.items.extend(self._load_path(path))
        self.items = [x for x in self.items if self._is_usable(x, active_only=active_only)]
        for item in self.items:
            item["_tokens"] = tokenize(self._item_text(item))

    @staticmethod
    def _load_path(path: str) -> List[Record]:
        if not path or not os.path.exists(path):
            return []
        rows: List[Record] = []
        with open(path, "r", encoding="utf-8") as f:
            if path.endswith(".jsonl"):
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        value = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(value, dict):
                        rows.append(value)
            else:
                try:
                    value = json.load(f)
                except json.JSONDecodeError:
                    return []
                if isinstance(value, list):
                    rows.extend(x for x in value if isinstance(x, dict))
                elif isinstance(value, dict):
                    items = value.get("items") or value.get("faqs") or value.get("data")
                    if isinstance(items, list):
                        rows.extend(x for x in items if isinstance(x, dict))
        return rows

    @staticmethod
    def _is_usable(item: Record, active_only: bool) -> bool:
        status = normalize_text(item.get("status"))
        if active_only and status != "active":
            return False
        if status in {"deprecated", "disabled", "rejected"}:
            return False
        return bool(item.get("question") or item.get("answer"))

    @staticmethod
    def _flatten_examples(value: Any) -> str:
        if not isinstance(value, list):
            return ""
        chunks: List[str] = []
        for item in value[:10]:
            if isinstance(item, dict):
                chunks.append(normalize_text(item.get("query")))
                chunks.append(normalize_text(item.get("should_label")))
                chunks.append(normalize_text(item.get("wrong_label_to_avoid")))
            else:
                chunks.append(normalize_text(item))
        return " ".join(x for x in chunks if x)

    def _item_text(self, item: Record) -> str:
        parts = [
            normalize_text(item.get("question")),
            normalize_text(item.get("answer")),
            " ".join(normalize_text(x) for x in item.get("tags", []) if x),
            " ".join(normalize_text(x) for x in item.get("related_labels", []) if x),
            self._flatten_examples(item.get("positive_examples")),
            self._flatten_examples(item.get("negative_examples")),
        ]
        return " ".join(x for x in parts if x)

    @staticmethod
    def _badcase_text(badcases: Sequence[Record]) -> str:
        chunks: List[str] = []
        for x in badcases:
            chunks.extend([
                normalize_text(x.get("query")),
                normalize_text(x.get("gold", x.get("gold_l1", ""))),
                normalize_text(x.get("pred", x.get("prediction_l1", ""))),
                normalize_text(x.get("gold_l2")),
                normalize_text(x.get("pred_l2", x.get("prediction_l2", ""))),
                normalize_text(x.get("type")),
                " ".join(normalize_text(t) for t in x.get("trigger_tags", []) if t),
            ])
        return " ".join(x for x in chunks if x)

    @staticmethod
    def _label_bonus(item: Record, badcases: Sequence[Record]) -> float:
        labels = {normalize_text(x) for x in item.get("related_labels", []) if normalize_text(x)}
        tags = {normalize_text(x) for x in item.get("tags", []) if normalize_text(x)}
        bonus = 0.0
        for case in badcases:
            case_labels = {
                normalize_text(case.get("gold", case.get("gold_l1", ""))),
                normalize_text(case.get("pred", case.get("prediction_l1", ""))),
            }
            case_tags = {normalize_text(x) for x in case.get("trigger_tags", []) if normalize_text(x)}
            bonus += 0.8 * len(labels & case_labels)
            bonus += 0.5 * len(tags & case_tags)
        return bonus

    def retrieve(self, badcases: Sequence[Record], top_k: int = 6) -> List[Record]:
        if not self.items or not badcases or top_k <= 0:
            return []
        query_tokens = tokenize(self._badcase_text(badcases))
        if not query_tokens:
            return []
        scored: List[Record] = []
        for item in self.items:
            item_tokens = item.get("_tokens") or set()
            overlap = len(query_tokens & item_tokens)
            if overlap <= 0:
                continue
            score = overlap / max(len(query_tokens), 1) + self._label_bonus(item, badcases)
            row = {k: v for k, v in item.items() if not k.startswith("_")}
            row["_score"] = score
            scored.append(row)
        scored.sort(key=lambda x: float(x.get("_score", 0.0)), reverse=True)
        return scored[:top_k]


def build_faq_retriever(config: Record) -> FAQRetriever:
    paths = config.get("paths") or []
    if not isinstance(paths, list):
        paths = []
    active_only = bool(config.get("active_only", False))
    return JsonlFAQRetriever([str(x) for x in paths], active_only=active_only)
