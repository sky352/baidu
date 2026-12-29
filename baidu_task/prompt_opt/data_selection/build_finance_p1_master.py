#!/usr/bin/env python3
"""Build the complete label-map-v1 securities candidate pool from raw Parquet."""

from __future__ import annotations

import argparse
import json
import re
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, Iterable, List

import pyarrow.parquet as pq
import pyarrow as pa
import pyarrow.compute as pc

try:
    from .finance_p1_common import extract_top_items, make_sample, normalize_query
except ImportError:
    from finance_p1_common import extract_top_items, make_sample, normalize_query


Record = Dict[str, Any]
KEYWORDS = {
    "advisor_service": ["投顾", "荐股", "股票老师", "老师推荐", "诊股", "带单", "荐股群", "投资顾问", "股票咨询"],
    "education_service": ["投教", "课程", "培训", "训练营", "直播课", "学习群", "系统学习", "炒股入门", "选股方法"],
    "decision": ["能买吗", "能不能买", "可以买", "买入", "卖出", "持有", "还能涨", "会涨", "会跌", "目标价", "被套", "解套", "止损", "止盈", "值得买", "后市", "资金流向", "加仓", "减仓", "建仓", "调仓"],
    "pain_urgency": ["亏损", "亏了", "被套", "解套", "回本", "怎么办", "急跌", "爆仓", "割肉", "补仓"],
    "stock_company": ["股票", "股吧", "个股", "a股", "港股", "美股", "股价", "股份", "证券", "财报", "公告", "业绩", "分红", "市值"],
    "market_index": ["上证", "深证", "创业板", "指数", "大盘", "股市", "行情", "走势", "板块"],
    "fund_etf": ["基金", "etf", "净值"],
    "metal": ["黄金", "白银", "金价", "银价", "贵金属", "伦敦金", "铂金"],
    "trading_rules": ["开户", "手续费", "交易时间", "申购", "中签", "打新", "交易规则", "开盘", "收盘", "换手率", "量比", "k线", "rsi"],
}
CODE_PATTERN = re.compile(r"(?<!\d)\d{6}(?!\d)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", default="/ssd3/qianxiyu/tmp_bos_download/test_data/raw_data")
    parser.add_argument("--label-map", default="/ssd3/qianxiyu/tmp_bos_download/test_data/label_map_v1.json")
    parser.add_argument(
        "--output",
        default="/ssd3/qianxiyu/task/prompt_opt/data_selection_out/finance_p1_v2_temporal_bge/p1_master.jsonl",
    )
    parser.add_argument("--stats-output", default="")
    parser.add_argument("--top-days", type=int, default=7)
    parser.add_argument("--top-n", type=int, default=15)
    parser.add_argument("--batch-rows", type=int, default=8192)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--data-source", default="test_data_label_map_v1_full_security_pool")
    return parser.parse_args()


def parquet_files(raw_dir: Path) -> Iterable[Path]:
    def sort_key(path: Path) -> int:
        match = re.search(r"chunk(\d+)-", path.name)
        return int(match.group(1)) if match else 10**12

    yield from sorted(raw_dir.glob("*.parquet"), key=sort_key)


def behavior_metadata(items: List[Record]) -> Record:
    queries = [normalize_query(item.get("query")) for item in items]
    text = " ".join(queries)
    hits = {name: any(term in text for term in terms) for name, terms in KEYWORDS.items()}
    hits["stock_code"] = bool(CODE_PATTERN.search(text))

    if hits["advisor_service"]:
        behavior_class = "advisor_service"
    elif hits["education_service"]:
        behavior_class = "education_service"
    elif hits["pain_urgency"]:
        behavior_class = "pain_urgency"
    elif hits["decision"]:
        behavior_class = "stock_decision"
    elif hits["fund_etf"]:
        behavior_class = "fund_etf"
    elif hits["metal"]:
        behavior_class = "metal"
    elif hits["trading_rules"]:
        behavior_class = "trading_rules"
    elif hits["stock_company"] or hits["stock_code"]:
        behavior_class = "stock_company_info"
    elif hits["market_index"]:
        behavior_class = "market_index"
    else:
        behavior_class = "other_security"

    timestamps = sorted(int(item["ts"]) for item in items)
    gaps = [right - left for left, right in zip(timestamps, timestamps[1:])]
    session_count = 1 + sum(gap > 30 * 60 for gap in gaps)
    max_events_30m = 0
    left = 0
    for right, timestamp in enumerate(timestamps):
        while timestamp - timestamps[left] > 30 * 60:
            left += 1
        max_events_30m = max(max_events_30m, right - left + 1)
    distinct_queries = len(set(queries))
    repeat_ratio = 1.0 - distinct_queries / max(len(items), 1)
    active_days = len({int(float(item.get("days_ago", 0.0))) for item in items})
    span_hours = (timestamps[-1] - timestamps[0]) / 3600.0 if len(timestamps) > 1 else 0.0
    return {
        "behavior_class": behavior_class,
        "behavior_signals": hits,
        "repeat_ratio": round(repeat_ratio, 6),
        "observation_span_hours": round(span_hours, 3),
        "active_days": active_days,
        "session_count_30m": session_count,
        "max_events_in_30m": max_events_30m,
        "dense_burst": max_events_30m >= 3,
        "cross_day_persistence": active_days >= 3,
        "day0_query_ratio": round(
            sum(float(item.get("days_ago", 0.0)) < 1.0 for item in items) / max(len(items), 1),
            6,
        ),
    }


def process_parquet_file(
    path_text: str,
    part_path_text: str,
    labels: Dict[str, int],
    top_days: int,
    top_n: int,
    batch_rows: int,
    data_source: str,
) -> Dict[str, Any]:
    path = Path(path_text)
    part_path = Path(part_path_text)
    stats: Counter[str] = Counter()
    seen_mobiles = set()
    label_value_set = None
    parquet = pq.ParquetFile(path)
    with part_path.open("w", encoding="utf-8") as writer:
        for batch in parquet.iter_batches(
            batch_size=batch_rows,
            columns=["mobile_md5", "search"],
        ):
            stats["raw_rows"] += batch.num_rows
            if label_value_set is None:
                label_value_set = pa.array(list(labels), type=batch.column(0).type)
            matched_batch = batch.filter(pc.is_in(batch.column(0), value_set=label_value_set))
            mobiles = matched_batch.column(0).to_pylist()
            searches = matched_batch.column(1).to_pylist()
            for mobile, search in zip(mobiles, searches):
                mobile_key = str(mobile or "")
                stats["label_matched"] += 1
                if mobile_key in seen_mobiles:
                    stats["duplicate_mobile_rows"] += 1
                    continue
                seen_mobiles.add(mobile_key)
                label = labels[mobile_key]
                stats[f"label_{label}_matched"] += 1
                items = extract_top_items(search, top_days=top_days, top_n=top_n)
                if not items:
                    stats[f"label_{label}_empty_after_security_filter"] += 1
                    continue
                meta = behavior_metadata(items)
                meta.update(
                    {
                        "source_file": path.name,
                        "top_days": top_days,
                        "top_n": top_n,
                        "data_source": data_source,
                    }
                )
                sample = make_sample(mobile_key, label, items, meta)
                writer.write(json.dumps(sample, ensure_ascii=False) + "\n")
    return {"path": path_text, "part_path": part_path_text, "stats": dict(stats)}


def main() -> int:
    args = parse_args()
    raw_dir = Path(args.raw_dir)
    output = Path(args.output)
    stats_output = Path(args.stats_output) if args.stats_output else output.with_name("p1_master_stats.json")
    with Path(args.label_map).open("r", encoding="utf-8") as handle:
        raw_labels = json.load(handle)
    labels = {str(key): int(value) for key, value in raw_labels.items()}

    output.parent.mkdir(parents=True, exist_ok=True)
    stats: Counter[str] = Counter()
    category_counts: Counter[str] = Counter()
    seen_mobiles = set()
    files = list(parquet_files(raw_dir))
    workers = max(1, min(int(args.workers), len(files)))
    with tempfile.TemporaryDirectory(prefix="finance_master_parts_", dir=output.parent) as temp_dir:
        jobs = [
            (
                str(path),
                str(Path(temp_dir) / f"part_{index:03d}.jsonl"),
                labels,
                args.top_days,
                args.top_n,
                args.batch_rows,
                args.data_source,
            )
            for index, path in enumerate(files)
        ]
        if workers == 1:
            results = [process_parquet_file(*job) for job in jobs]
        else:
            with ProcessPoolExecutor(max_workers=workers) as executor:
                futures = [executor.submit(process_parquet_file, *job) for job in jobs]
                results = [future.result() for future in futures]

        with output.open("w", encoding="utf-8") as writer:
            for result in results:
                stats.update(result["stats"])
                with Path(result["part_path"]).open("r", encoding="utf-8") as reader:
                    for line in reader:
                        sample = json.loads(line)
                        meta = sample.get("meta") or {}
                        mobile_key = str(meta.get("mobile_md5", ""))
                        if mobile_key in seen_mobiles:
                            stats["duplicate_mobile_rows"] += 1
                            continue
                        seen_mobiles.add(mobile_key)
                        label = int(sample["messages"][1]["content"])
                        writer.write(line)
                        stats["eligible_total"] += 1
                        stats[f"eligible_label_{label}"] += 1
                        category_counts[f"label_{label}:{meta.get('behavior_class', 'unknown')}"] += 1
                print(
                    f"[master] {Path(result['path']).name}: eligible={stats['eligible_total']} "
                    f"pos={stats['eligible_label_1']} neg={stats['eligible_label_0']}",
                    flush=True,
                )

    report = {
        "output": str(output),
        "raw_dir": str(raw_dir),
        "label_map": str(args.label_map),
        "files": [str(path) for path in files],
        "top_days": args.top_days,
        "top_n": args.top_n,
        "workers": workers,
        "stats": dict(stats),
        "category_counts": dict(sorted(category_counts.items())),
    }
    with stats_output.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
