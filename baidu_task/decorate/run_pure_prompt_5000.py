#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
纯 prompt 版：跑 5000 样本，关闭 fallback_decoration_result，
直接看模型输出 JSON 是否有格式问题、空值、非法 stage。
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import docorate_classify as dc

# 覆盖 normalize：纯解析，不做规则兜底
DECORATION_STAGE_LABELS = dc.DECORATION_STAGE_LABELS
STAGE_ALIASES = dc.STAGE_ALIASES


def normalize_pure(parsed: dict, query: str = "") -> dict:
    if not isinstance(parsed, dict):
        return {"装修阶段": "", "判断理由": ""}
    stage = (
        parsed.get("category")
        or parsed.get("装修阶段")
        or parsed.get("分类结果")
        or parsed.get("阶段")
        or ""
    )
    reason = parsed.get("reason") or parsed.get("判断理由") or parsed.get("理由") or ""
    stage = STAGE_ALIASES.get(stage, stage)
    if stage not in DECORATION_STAGE_LABELS:
        stage = ""  # 不再 fallback
    return {"装修阶段": stage, "判断理由": reason}


# monkey-patch
dc.normalize_decoration_result = normalize_pure


def main():
    in_path = "/ssd3/qianxiyu/task/decorate/sample_hotword_5000_check.json"
    out_path = "/ssd3/qianxiyu/task/decorate/output_sample_hotword_5000_pure_prompt.json"
    model_path = "/ssd3/qianxiyu/Qwen3-30B-A3B-Instruct-2507"

    with open(in_path, "r", encoding="utf-8") as f:
        data_obj = json.load(f)

    records = []
    for brand, items in data_obj.items():
        for it in items:
            q = (it.get("query") or "").strip()
            day = it.get("day")
            if not q or not day:
                continue
            records.append({
                "brand": str(brand),
                "day": day,
                "query": q,
                "mobile_md5": it.get("mobile_md5", ""),
                "mobile": it.get("mobile", ""),
            })
    print(f"records: {len(records)}")

    t0 = time.time()
    results = dc.run_inference(
        records=records,
        model_path=model_path,
        batch_size=512,
        max_tokens=128,
        temperature=0.0,
        top_p=1.0,
        tensor_parallel_size=2,
    )
    t1 = time.time()
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"写入：{out_path} | {len(results)} 条 | 总耗时 {t1 - t0:.2f}s")

    # 统计
    total = len(results)
    empty_stage = sum(1 for r in results if not r["装修阶段"])
    empty_reason = sum(1 for r in results if not r["判断理由"])
    raw_non_json_prefix = 0
    parse_fail = 0
    for r in results:
        raw = (r.get("raw_output") or "").lstrip()
        if raw and not raw.startswith("{") and not raw.startswith("```"):
            raw_non_json_prefix += 1
        if not r["装修阶段"]:
            parse_fail += 1

    print("\n========== 纯 prompt 输出格式检查 ==========")
    print(f"总数             : {total}")
    print(f"装修阶段 空/非法 : {empty_stage}")
    print(f"判断理由 空      : {empty_reason}")
    print(f"raw 非 JSON 前缀 : {raw_non_json_prefix}")
    print(f"解析失败         : {parse_fail}")

    # 标签分布
    from collections import Counter
    cnt = Counter(r["装修阶段"] for r in results)
    print("\n装修阶段分布：")
    for k, v in cnt.most_common():
        print(f"  {k or '<空>':12s}  {v}")


if __name__ == "__main__":
    main()
