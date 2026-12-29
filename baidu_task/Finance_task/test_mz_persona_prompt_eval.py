#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""直接把 test_mz 最终画像分析文件作为 prompt，重跑用户级 LLM 分类。"""

import argparse
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Sequence

import stock_recommend_eval as sre


TARGET_LABEL_KEY = sre.TARGET_LABEL_KEY
TARGET_REASON_KEY = sre.TARGET_REASON_KEY
FINAL_PROMPT_ANALYSIS_PATH = "/ssd3/qianxiyu/task/Finance_task/candidate_cluster_eval_20260609/stock_size100_55/final_prompt_analysis_combined.md"


@lru_cache(maxsize=4)
def load_analysis_prompt() -> str:
    return Path(FINAL_PROMPT_ANALYSIS_PATH).read_text(encoding="utf-8").strip()


def build_test_mz_prompt(queries: Sequence[Dict[str, Any]], prompt_mode: str = "test_mz_persona") -> str:
    query_block = sre.build_query_block(list(reversed(list(queries))))
    prompt_template = load_analysis_prompt()
    return prompt_template.format(
        query_block=query_block,
        target_label_key=TARGET_LABEL_KEY,
        target_reason_key=TARGET_REASON_KEY,
    )


def build_test_mz_chat_prompt(tokenizer: Any, queries: Sequence[Dict[str, Any]], prompt_mode: str = "test_mz_persona") -> str:
    messages = [
        {
            "role": "system",
            "content": "你是 test_mz 股票正向人群分类器。必须综合多条记录和时间顺序判断。禁止输出思考过程、解释、列表、代码块或额外文字，只输出一个单行 JSON 对象。",
        },
        {"role": "user", "content": build_test_mz_prompt(queries, prompt_mode=prompt_mode)},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model-path", default="/ssd3/qianxiyu/Qwen3-30B-A3B-Instruct-2507")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--tp-size", type=int, default=2)
    parser.add_argument("--top-n", type=int, default=20)
    parser.add_argument("--top-days", type=int, default=7)
    parser.add_argument("--max-model-len", type=int, default=16384)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    users = sre.load_data(args.input)
    print(f"读取 {len(users)} 个用户")
    pos = sum(1 for u in users if int(u.get("label", 0)) == 1)
    print(f"正样本: {pos}, 负样本: {len(users) - pos}")
    print(f"画像 prompt 文件: {FINAL_PROMPT_ANALYSIS_PATH}")

    sre.build_prompt = build_test_mz_prompt
    sre.build_chat_prompt = build_test_mz_chat_prompt
    results = sre.run_inference(
        users=users,
        model_path=args.model_path,
        batch_size=args.batch_size,
        tensor_parallel_size=args.tp_size,
        top_n=args.top_n,
        top_days=args.top_days,
        max_model_len=args.max_model_len,
        prompt_mode="test_mz_persona",
        gpu_memory_utilization=args.gpu_memory_utilization,
    )
    sre.evaluate(results, args.output)


if __name__ == "__main__":
    main()
