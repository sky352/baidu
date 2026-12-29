#!/usr/bin/env python
# -*- coding: utf-8 -*-
import os
import json
import csv
import argparse


def load_items(path):
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    if isinstance(obj, list):
        return obj
    for k in ["data", "items", "results", "rows", "records"]:
        if isinstance(obj, dict) and k in obj and isinstance(obj[k], list):
            return obj[k]
    raise ValueError("unknown json format")


def norm_query(q):
    return " ".join(q.strip().split()) if q else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cls_path", required=True)
    ap.add_argument("--llm_path", required=True)
    ap.add_argument("--out_csv", required=True)
    args = ap.parse_args()

    cls_items = load_items(args.cls_path)
    llm_items = load_items(args.llm_path)

    # 用 query 对齐
    cls_idx = {
        norm_query(it.get("query", "")): it
        for it in cls_items
        if it.get("query")
    }
    llm_idx = {
        norm_query(it.get("query", "")): it
        for it in llm_items
        if it.get("query")
    }

    keys = sorted(set(cls_idx.keys()) & set(llm_idx.keys()))

    disagree = []

    for q in keys:
        c = cls_idx[q]
        l = llm_idx[q]

        cls_pred = c.get("prediction", {}).get("是否有意图")
        llm_pred = l.get("prediction", {}).get("是否有意图")

        if cls_pred is None or llm_pred is None:
            continue

        if cls_pred != llm_pred:
            disagree.append({
                "query": q,
                "cls_是否有意图": cls_pred,
                "llm_是否有意图": llm_pred,
            })

    with open(args.out_csv, "w", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["query", "cls_是否有意图", "llm_是否有意图"]
        )
        writer.writeheader()
        for r in disagree:
            writer.writerow(r)

    print(f"[DONE] total_compared={len(keys)}, disagree={len(disagree)}")
    print(f"[OUT ] {args.out_csv}")


if __name__ == "__main__":
    main()
