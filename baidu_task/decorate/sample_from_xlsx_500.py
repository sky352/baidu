#!/usr/bin/env python
# -*- coding: utf-8 -*-
import argparse
import json
import os
from typing import Any, Dict, List

from openpyxl import load_workbook


def pick_col(headers: List[str], candidates: List[str], default_idx: int = 0) -> int:
    normalized = [(h or "").strip().lower() for h in headers]
    for candidate in candidates:
        candidate = candidate.lower()
        for idx, header in enumerate(normalized):
            if header == candidate or candidate in header:
                return idx
    return default_idx


def load_queries_from_xlsx_dir(input_dir: str, limit: int) -> List[Dict[str, Any]]:
    records = []
    files = sorted(
        os.path.join(input_dir, name)
        for name in os.listdir(input_dir)
        if name.lower().endswith(".xlsx")
    )
    for path in files:
        if len(records) >= limit:
            break
        workbook = load_workbook(path, read_only=True, data_only=True)
        worksheet = workbook.active
        rows = worksheet.iter_rows(values_only=True)
        try:
            first_row = next(rows)
        except StopIteration:
            workbook.close()
            continue

        headers = [str(x).strip() if x is not None else "" for x in first_row]
        query_idx = pick_col(headers, ["query", "word", "keyword", "关键词", "热词", "搜索词", "query词"], 0)
        day_idx = pick_col(headers, ["day", "日期", "时间"], -1)
        pv_idx = pick_col(headers, ["pv", "搜索量", "展现", "流量"], -1)
        l2_idx = pick_col(headers, ["l2", "二级", "分类"], -1)
        file_day = os.path.splitext(os.path.basename(path))[0]
        try:
            file_day = int(file_day)
        except Exception:
            pass

        for row in rows:
            if len(records) >= limit:
                break
            if not row or query_idx >= len(row):
                continue
            query = row[query_idx]
            query = str(query).strip() if query is not None else ""
            if not query:
                continue
            day = row[day_idx] if day_idx >= 0 and day_idx < len(row) and row[day_idx] else file_day
            record = {
                "brand": "抽样",
                "day": day,
                "query": query,
                "mobile_md5": str(len(records)),
                "mobile": "",
            }
            if l2_idx >= 0 and l2_idx < len(row) and row[l2_idx] is not None:
                record["l2"] = str(row[l2_idx]).strip()
            if pv_idx >= 0 and pv_idx < len(row) and row[pv_idx] is not None:
                record["pv"] = row[pv_idx]
            records.append(record)
        workbook.close()
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--limit", type=int, default=500)
    args = parser.parse_args()

    records = load_queries_from_xlsx_dir(args.input_dir, args.limit)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump({"抽样": records}, f, ensure_ascii=False, indent=2)
    print(f"write {len(records)} records to {args.output}")


if __name__ == "__main__":
    main()
