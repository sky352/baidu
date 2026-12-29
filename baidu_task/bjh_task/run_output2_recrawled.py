#!/usr/bin/env python
# -*- coding: utf-8 -*-

import json
import os
import sys
import importlib.util
from pathlib import Path


CLASSIFIER_PATH = "/home/qianxiyu/task/bjh_task/bjh_stock_author_classifier.py"
INPUT_DIR = "/home/qianxiyu/task/bjh_task/output 2"
OUTPUT_PATH = "/ssd3/qianxiyu/task/bjh_task/bjh_stock_author_result_output2_prompt_v2_recrawled.json"
POSITIVE_OUTPUT_PATH = "/ssd3/qianxiyu/task/bjh_task/bjh_stock_author_result_output2_prompt_v2_recrawled_positive.json"


def load_classifier():
    spec = importlib.util.spec_from_file_location("bjh_stock_author_classifier", CLASSIFIER_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def main():
    mod = load_classifier()

    print("[driver] load authors", flush=True)
    authors = mod.load_authors_from_dir(INPUT_DIR)

    print("[driver] recrawl titles", flush=True)
    mod.batch_recrawl_titles(authors, max_workers=20)

    print("[driver] classify authors", flush=True)
    results = mod.classify_authors_offline(
        authors=authors,
        model_path=mod.MODEL_PATH,
        tp_size=2,
        batch_size=32,
        gpu_memory_utilization=0.72,
        max_model_len=mod.MAX_MODEL_LEN,
    )

    print(f"[driver] classify done: {len(results)}", flush=True)

    output_path = Path(OUTPUT_PATH)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    positive_results = [x for x in results if x.get("stock_related") == 1]
    positive_output_path = Path(POSITIVE_OUTPUT_PATH)
    positive_output_path.parent.mkdir(parents=True, exist_ok=True)
    with positive_output_path.open("w", encoding="utf-8") as f:
        json.dump(positive_results, f, ensure_ascii=False, indent=2)

    parse_fail = sum(1 for x in results if x.get("reason") == "解析失败默认否")
    print(
        json.dumps(
            {
                "total": len(results),
                "positive": len(positive_results),
                "negative": len(results) - len(positive_results),
                "parse_fail": parse_fail,
                "output": OUTPUT_PATH,
                "positive_output": POSITIVE_OUTPUT_PATH,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )

    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
