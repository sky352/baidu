#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Generic prompt self-optimization entrypoint.

Example:
CUDA_VISIBLE_DEVICES=2,3 python3 /ssd3/qianxiyu/task/prompt_opt/run_prompt_opt.py \
  --task-config /ssd3/qianxiyu/task/prompt_opt/configs/yangsheng_intent.json \
  --model-path /ssd3/qianxiyu/Qwen3-30B-A3B-Instruct-2507 \
  --rounds 5 \
  --batch-size 128 \
  --tp-size 2
"""

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from faq_retriever import build_faq_retriever
from prompt_optimizer import OptimizationConfig, PromptOptimizationTask, PromptOptimizer
from task_config import load_faq_config, load_optimization_defaults, load_prompt_task, load_runtime_defaults


Record = Dict[str, Any]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="通用 prompt/rules_text 自迭代优化入口")
    parser.add_argument("--task-config", required=True, help="任务 JSON 配置路径")
    parser.add_argument("--input", default="", help="输入 JSON 文件路径；不传则使用配置 runtime_defaults.input")
    parser.add_argument("--model-path", required=True, help="vLLM 模型路径")
    parser.add_argument("--rounds", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--tp-size", type=int, default=1)
    parser.add_argument("--gpu-mem", type=float, default=0.85)
    parser.add_argument("--enforce-eager", action="store_true", help="禁用 vLLM 编译/cudagraph，避免本机 Triton/gcc 编译失败")
    parser.add_argument("--valid-ratio", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--n-candidates", type=int, default=None)
    parser.add_argument("--search-mode", choices=["mcts", "beam"], default=None, help="候选搜索策略")
    parser.add_argument("--mcts-iterations", type=int, default=None)
    parser.add_argument("--mcts-ucb-c", type=float, default=None)
    parser.add_argument("--mcts-max-depth", type=int, default=None)
    parser.add_argument("--enable-regression-refine", action="store_true", default=None, help="开启候选回归二次收窄修复")
    parser.add_argument("--disable-regression-refine", action="store_false", dest="enable_regression_refine", help="关闭候选回归二次收窄修复")
    parser.add_argument("--max-refine-attempts", type=int, default=None)
    parser.add_argument("--pareto-frontier-size", type=int, default=None)
    parser.add_argument("--regression-l2-soft-penalty", type=float, default=None)
    parser.add_argument("--out-dir", type=str, default="")
    parser.add_argument("--max-model-len", type=int, default=32768)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--prior-errors", type=str, default="", help="已有模型输出文件路径（含 errors 字段），用于预热 memory bank")
    parser.add_argument("--init-rules", type=str, default="", help="可选：指定初始 rules_text 文件")
    parser.add_argument("--enable-faq", action="store_true", default=None, help="开启 FAQ 上下文检索增强")
    parser.add_argument("--disable-faq", action="store_false", dest="enable_faq", help="关闭 FAQ 上下文检索增强")
    parser.add_argument("--objective-mode", default=None, choices=["auto", "metric", "weighted", "fbeta"], help="候选规则选择目标：默认沿用原 accuracy 加权")
    parser.add_argument("--objective-metric", default=None, help="objective-mode=metric 时使用的指标名，如 binary_f1")
    parser.add_argument("--objective-beta", type=float, default=None, help="objective-mode=fbeta 时的 beta，<1 偏 precision，>1 偏 recall")
    parser.add_argument("--objective-weights", default="", help="objective-mode=weighted 时的 JSON 权重，如 '{\"binary_precision\":0.6,\"binary_recall\":0.4}'")
    parser.add_argument("--min-binary-precision", type=float, default=None, help="二分类 precision 低于该值时给候选目标扣分")
    parser.add_argument("--min-binary-recall", type=float, default=None, help="二分类 recall 低于该值时给候选目标扣分")
    return parser.parse_args()


def _pick(args: argparse.Namespace, defaults: Record, arg_name: str, default_value: Any) -> Any:
    value = getattr(args, arg_name)
    if value is not None and value != "":
        return value
    return defaults.get(arg_name.replace("_", "-"), defaults.get(arg_name, default_value))


def _parse_objective_weights(args: argparse.Namespace, defaults: Record) -> Dict[str, float]:
    raw: Any = args.objective_weights or defaults.get("objective_weights", {})
    if isinstance(raw, str):
        raw = raw.strip()
        if not raw:
            return {}
        raw = json.loads(raw)
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError("objective_weights must be a JSON object")
    return {str(k): float(v) for k, v in raw.items()}


def choose_init_rules(args: argparse.Namespace, task: PromptOptimizationTask, defaults: Record, out_dir: str) -> str:
    candidates: List[str] = []
    if args.init_rules:
        candidates.append(args.init_rules)
    candidates.append(os.path.join(out_dir, "best_rules.txt"))
    candidates.extend(str(x) for x in defaults.get("init_rule_paths", []) if x)

    seen = set()
    for path in candidates:
        if not path or path in seen:
            continue
        seen.add(path)
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                rules = f.read().strip()
            if rules:
                print(f"使用已有规则作为起点: {path} ({len(rules)} chars)")
                return rules
    print(f"使用 default_rules_text 作为起点 ({len(task.default_rules_text)} chars)")
    return task.default_rules_text


def build_config(args: argparse.Namespace, defaults: Record, out_dir: str) -> OptimizationConfig:
    return OptimizationConfig(
        rounds=int(_pick(args, defaults, "rounds", 5)),
        batch_size=int(_pick(args, defaults, "batch_size", 128)),
        valid_ratio=float(_pick(args, defaults, "valid_ratio", 0.3)),
        seed=int(_pick(args, defaults, "seed", 42)),
        n_candidates=int(_pick(args, defaults, "n_candidates", 6)),
        out_dir=out_dir,
        search_mode=str(_pick(args, defaults, "search_mode", "mcts")),
        mcts_iterations=int(_pick(args, defaults, "mcts_iterations", 0)),
        mcts_ucb_c=float(_pick(args, defaults, "mcts_ucb_c", 1.4)),
        mcts_max_depth=int(_pick(args, defaults, "mcts_max_depth", 2)),
        enable_regression_refine=bool(_pick(args, defaults, "enable_regression_refine", True)),
        max_refine_attempts=int(_pick(args, defaults, "max_refine_attempts", 2)),
        pareto_frontier_size=int(_pick(args, defaults, "pareto_frontier_size", 5)),
        regression_l2_soft_penalty=float(_pick(args, defaults, "regression_l2_soft_penalty", 0.002)),
        objective_mode=str(_pick(args, defaults, "objective_mode", "auto")),
        objective_metric=str(_pick(args, defaults, "objective_metric", "")),
        objective_beta=float(_pick(args, defaults, "objective_beta", 1.0)),
        objective_weights=_parse_objective_weights(args, defaults),
        min_binary_precision=float(_pick(args, defaults, "min_binary_precision", 0.0)),
        min_binary_recall=float(_pick(args, defaults, "min_binary_recall", 0.0)),
        debug=bool(args.debug or defaults.get("debug", False)),
    )


def main() -> None:
    from vllm import LLM

    args = parse_args()
    task = load_prompt_task(args.task_config)
    defaults = load_runtime_defaults(args.task_config)
    optimization_defaults = load_optimization_defaults(args.task_config)
    faq_config = load_faq_config(args.task_config)
    merged_defaults: Record = dict(defaults)
    merged_defaults.update(optimization_defaults)

    input_path = args.input or str(defaults.get("input", ""))
    if not input_path:
        raise ValueError("缺少输入数据路径：请传 --input 或在 runtime_defaults.input 中配置")
    out_dir = args.out_dir or str(defaults.get("out_dir", os.path.join(CURRENT_DIR, f"{task.name}_prompt_opt_out")))
    prior_errors_path = args.prior_errors or str(defaults.get("prior_errors", ""))

    config = build_config(args, merged_defaults, out_dir)
    faq_enabled = bool(faq_config.get("enabled", False)) if args.enable_faq is None else bool(args.enable_faq)
    faq_retriever = build_faq_retriever(faq_config) if faq_enabled else None
    if faq_retriever:
        print(f"[faq] enabled paths={faq_config.get('paths', [])}")

    llm = LLM(
        model=args.model_path,
        trust_remote_code=True,
        dtype="bfloat16",
        gpu_memory_utilization=args.gpu_mem,
        tensor_parallel_size=args.tp_size,
        enable_prefix_caching=True,
        max_model_len=args.max_model_len,
        enforce_eager=args.enforce_eager,
    )

    optimizer = PromptOptimizer(llm=llm, task=task, config=config, faq_retriever=faq_retriever)
    data = optimizer.load_data(input_path)
    labeled_count = sum(1 for x in data if x.get("gold_l1"))
    print(f"加载任务: {task.name}")
    print(f"加载数据: {len(data)} 条，其中有标注 {labeled_count} 条")
    train_set, valid_set = optimizer.split_train_valid(data)
    print(f"切分完成: train={len(train_set)} valid={len(valid_set)}")
    if not train_set:
        raise ValueError("训练集为空，请检查数据或 valid_ratio。")
    if not valid_set:
        print("[警告] valid 为空，将退化为只在 train 上挑规则，容易过拟合。")

    init_rules = choose_init_rules(args, task, merged_defaults, out_dir)
    prior_errors = optimizer.load_prior_errors(prior_errors_path) if prior_errors_path else []
    t0 = time.time()
    best_rules, best_train_metrics, best_valid_metrics = optimizer.optimize(
        train_set=train_set,
        valid_set=valid_set,
        init_rules=init_rules,
        prior_errors=prior_errors,
    )
    t1 = time.time()

    final_summary: Record = {
        "task": task.name,
        "input_path": input_path,
        "task_config": os.path.abspath(args.task_config),
        "best_train_metrics": best_train_metrics,
        "best_valid_metrics": best_valid_metrics,
        "best_rules_path": os.path.join(out_dir, "best_rules.txt"),
        "history_log_path": os.path.join(out_dir, "history_log.json"),
        "elapsed_sec": round(t1 - t0, 2),
    }
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "final_summary.json"), "w", encoding="utf-8") as f:
        json.dump(final_summary, f, ensure_ascii=False, indent=2)
    print("\n[final]")
    print(json.dumps(final_summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
