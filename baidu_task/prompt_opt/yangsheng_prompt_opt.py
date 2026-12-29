#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""中医养生意图 prompt 自迭代优化入口（兼容旧命令）。

用法示例：
CUDA_VISIBLE_DEVICES=2,3 python3 /ssd3/qianxiyu/task/prompt_opt/yangsheng_prompt_opt.py \
  --input /ssd3/qianxiyu/task/yangsheng_task/中医养生_多标签_intention_dataset.json \
  --prior-errors /ssd3/qianxiyu/task/yangsheng_task/output_mtk_yangsheng_intention_dataset.json \
  --model-path /ssd3/qianxiyu/Qwen3-30B-A3B-Instruct-2507 \
  --rounds 5 \
  --batch-size 128 \
  --tp-size 2 \
  --out-dir /ssd3/qianxiyu/task/prompt_opt/yangsheng_prompt_opt_out \
  --valid-ratio 0.3 \
  --n-candidates 6 \
  --debug

新任务请直接使用 run_prompt_opt.py + configs/*.json。
"""

import os
import sys

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_TASK_CONFIG = os.path.join(CURRENT_DIR, "configs", "yangsheng_intent.json")


def main() -> None:
    if "--task-config" not in sys.argv:
        sys.argv[1:1] = ["--task-config", DEFAULT_TASK_CONFIG]

    if CURRENT_DIR not in sys.path:
        sys.path.insert(0, CURRENT_DIR)
    from run_prompt_opt import main as run_main

    run_main()


if __name__ == "__main__":
    main()
