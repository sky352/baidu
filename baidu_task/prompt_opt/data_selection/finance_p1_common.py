#!/usr/bin/env python3
"""Shared helpers for constructing and selecting finance P1 samples."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence


Record = Dict[str, Any]
SECURITY_LEVEL2 = {"证券业", "证劵业"}
PROMPT_PREFIX = (
    "根据同一用户最近7天的证券搜索轨迹，判断其是否具有较高的股票投顾或投教业务转化可能，只输出0或1。"
    "这不是单条query的关键词分类：需要联合分析内容意图、搜索间隔、行为密度、跨时段持续性、"
    "主题连贯性、决策依赖、痛点紧迫性以及从自主研究向外部建议或系统学习的演进。"
    "普通行情浏览、个股研究或一次性买卖问题不自动等于目标客户。"
    "下面的搜索事件按时间从早到晚排列，每条包含距观察时点、与上一条事件间隔和近7天同词频次。\n"
    "搜索行为：\n"
)


def normalize_query(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value or "")).lower().strip()
    text = re.sub(r"\s+", "", text)
    return text


def stable_hash(value: str, seed: int = 42) -> str:
    return hashlib.sha256(f"{seed}\t{value}".encode("utf-8")).hexdigest()


def extract_top_items(search: Any, top_days: int = 7, top_n: int = 15) -> List[Record]:
    if not isinstance(search, list) or not search:
        return []
    newest_ts = None
    security_items: List[Record] = []
    for item in search:
        if not isinstance(item, dict):
            continue
        ts = item.get("ts")
        if ts is not None:
            newest_ts = ts if newest_ts is None else max(newest_ts, ts)
        query = str(item.get("query") or "").strip()
        if query and item.get("query_level_2") in SECURITY_LEVEL2:
            security_items.append({"query": query, "ts": ts})
    if newest_ts is None:
        return []

    recent: List[Record] = []
    for item in security_items:
        ts = item.get("ts")
        if ts is None:
            continue
        days_ago = max(0.0, (newest_ts - ts) / 86400.0)
        if days_ago < top_days:
            recent.append({"query": item["query"], "ts": int(ts), "days_ago": days_ago})
    if not recent:
        return []

    counts = Counter(item["query"] for item in recent)
    # Preserve the actual latest events. Frequency-first distinct-query selection destroys
    # the temporal trajectory and makes short bursts indistinguishable from sparse browsing.
    selected = sorted(recent, key=lambda item: (item["ts"], item["query"]), reverse=True)[:top_n]
    items = sorted(selected, key=lambda item: (item["ts"], item["query"]))
    for index, item in enumerate(items):
        previous_ts = items[index - 1]["ts"] if index else None
        item["count_7d"] = counts[item["query"]]
        item["age_seconds"] = max(0, int(newest_ts) - int(item["ts"]))
        item["gap_seconds"] = (
            max(0, int(item["ts"]) - int(previous_ts)) if previous_ts is not None else None
        )
    return items


def format_duration(seconds: float) -> str:
    total_minutes = max(0, int(round(float(seconds) / 60.0)))
    if total_minutes < 60:
        return f"{total_minutes}分钟"
    hours, minutes = divmod(total_minutes, 60)
    if hours < 24:
        return f"{hours}小时{minutes}分钟" if minutes else f"{hours}小时"
    days, remaining_hours = divmod(hours, 24)
    return f"{days}天{remaining_hours}小时" if remaining_hours else f"{days}天"


def query_text(items: Sequence[Record]) -> str:
    lines = []
    for index, item in enumerate(items):
        gap = "序列起点" if index == 0 else format_duration(float(item.get("gap_seconds", 0)))
        lines.append(
            "距观察时点%s｜与上一条间隔%s｜近7天同词%d次：%s"
            % (
                format_duration(float(item.get("age_seconds", 0))),
                gap,
                int(item.get("count_7d", 1)),
                item["query"],
            )
        )
    return "\n".join(lines)


def sequence_signature(items: Sequence[Record]) -> str:
    normalized = [
        "%d:%d:%s"
        % (
            int(round(float(item.get("age_seconds", 0)) / 60.0)),
            int(round(float(item.get("gap_seconds") or 0) / 60.0)),
            normalize_query(item.get("query")),
        )
        for item in items
    ]
    return hashlib.sha256("\n".join(normalized).encode("utf-8")).hexdigest()


def make_sample(
    mobile_md5: str,
    label: int,
    items: Sequence[Record],
    meta: Record | None = None,
) -> Record:
    sample_meta: Record = {
        "mobile_md5": mobile_md5,
        "query_count": len(items),
        "data_source": "test_data_label_map_v1_full_security_pool",
        "sequence_hash": sequence_signature(items),
        "temporal_schema": "event_sequence_v2_minutes_oldest_to_newest",
    }
    if meta:
        sample_meta.update(meta)
    return {
        "messages": [
            {"role": "user", "content": PROMPT_PREFIX + query_text(items)},
            {"role": "assistant", "content": str(int(label))},
        ],
        "meta": sample_meta,
    }


def sample_query(record: Record) -> str:
    messages = record.get("messages") or []
    if not messages:
        return ""
    content = str(messages[0].get("content") or "")
    marker = "搜索行为："
    return content.split(marker, 1)[1].strip() if marker in content else content.strip()


def sample_label(record: Record) -> int:
    messages = record.get("messages") or []
    if len(messages) < 2:
        raise ValueError("sample has no assistant label")
    return int(str(messages[1].get("content") or "").strip())


def read_jsonl(path: Path) -> List[Record]:
    rows: List[Record] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_no} is not a JSON object")
            rows.append(value)
    return rows


def write_jsonl(path: Path, rows: Iterable[Record]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count
