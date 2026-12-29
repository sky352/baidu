#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
推荐运行方式
CUDA_VISIBLE_DEVICES=4,7 python loop_orchestrator.py \
  --unlabeled-csv /home/qianxiyu/prompt_coldstart/data/codecourse_auto.xlsx \
  --human-labeled-csv /home/qianxiyu/prompt_coldstart/data/code_course.xlsx \
  --model-path /home/qianxiyu/Qwen3-30B-A3B-Instruct-2507 \
  --tp-size 2 \
  --rounds 3 \
  --pred-out  /home/qianxiyu/prompt_coldstart/data/code_course_pred.xlsx\
  --n-samples 5 \
  --temperature 0.2 \
  --accept-thr 0.8 \
  --opt-rounds 3 \
  --batch-size 128 \
  --valid-ratio 0.5 \
  --n-candidates 8 \
  --work-dir ./loop_work \
  --rules-dir /home/qianxiyu/prompt_coldstart/src_prompt_pipeline/prompt_opt_out/best_rules \
  --debug
"""
import os
import csv
import time
import shutil
import argparse
from typing import List, Dict, Any

from vllm import LLM
# 模块A
import auto_label

# 模块B（你把上面那份代码保存成 optimizer_module_b.py）
import optimizer_module_b as modB


def load_csv_rows(path: str) -> List[Dict[str, Any]]:
    if path.lower().endswith((".xlsx", ".xls")):
        try:
            import pandas as pd  # type: ignore
        except Exception as exc:
            raise RuntimeError("读取 xlsx 需要 pandas/openpyxl") from exc
        df = pd.read_excel(path, engine="openpyxl")
        return df.to_dict(orient="records")

    with open(path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"CSV 缺少表头: {path}")
        return [r for r in reader if (r.get("query") or "").strip()]


def write_csv(path: str, rows: List[Dict[str, Any]], fieldnames: List[str]):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})


def merge_train_pool(human_csv: str, auto_accept_csv: str, out_path: str):
    human = load_csv_rows(human_csv) if human_csv else []
    auto_ = load_csv_rows(auto_accept_csv) if auto_accept_csv else []

    # 统一字段：query, query_type, label
    merged: List[Dict[str, Any]] = []
    seen = set()

    def add(rows: List[Dict[str, Any]], src: str):
        nonlocal merged, seen
        for r in rows:
            q = (r.get("query") or "").strip()
            qt = (r.get("query_type") or "UNKNOWN").strip() or "UNKNOWN"
            lb = (r.get("label") or r.get("gold") or "").strip()
            if not q or lb == "":
                continue
            key = (q, qt)
            if key in seen:
                continue
            seen.add(key)
            merged.append({"query": q, "query_type": qt, "label": lb, "source": src})

    add(human, "human")
    add(auto_, "auto")

    write_csv(out_path, merged, ["query", "query_type", "label", "source"])
    print(f"[merge] train_pool saved: {out_path} (n={len(merged)}, human={len(human)}, auto={len(auto_)})")


def bump_rule_version(rules_dir: str, round_id: int, new_best_rules_path: str) -> str:
    os.makedirs(rules_dir, exist_ok=True)
    versioned = os.path.join(rules_dir, f"best_rules_v{round_id:03d}.txt")
    shutil.copyfile(new_best_rules_path, versioned)
    print(f"[rules] versioned: {versioned}")
    return versioned


def parse_args():
    p = argparse.ArgumentParser()

    # 数据
    p.add_argument("--unlabeled-csv", default="", help="未标注数据（query, query_type），可选")
    p.add_argument("--human-labeled-csv", default="", help="人工标注数据（query, query_type, label）可选")

    # 模型
    p.add_argument("--model-path", required=True, help="vLLM 模型路径")
    p.add_argument("--tp-size", type=int, default=1)
    p.add_argument("--gpu-mem", type=float, default=0.85)
    p.add_argument("--max-model-len", type=int, default=81920)

    # 目录
    p.add_argument("--work-dir", default="./loop_work", help="闭环工作目录")
    p.add_argument("--rules-dir", default="./rules", help="规则版本目录（包含 best_rules.txt）")
    p.add_argument("--rounds", type=int, default=3, help="闭环跑多少轮")

    # 模块A参数（self-consistency）
    p.add_argument("--n-samples", type=int, default=5)
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument("--accept-thr", type=float, default=0.8)
    p.add_argument("--label-limit", type=int, default=0, help="每轮最多标注多少条（0=全部）")
    p.add_argument("--pred-out", default="", help="将模型输出 pred 写回到新文件（csv/xlsx）")

    # 模块B参数（规则优化）
    p.add_argument("--opt-rounds", type=int, default=3, help="模块B内部优化轮数（你原脚本的 rounds）")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--valid-ratio", type=float, default=0.5)
    p.add_argument("--n-candidates", type=int, default=8)
    p.add_argument("--max-tokens-a", type=int, default=3000, help="StepA max_tokens")
    p.add_argument("--debug", action="store_true")

    return p.parse_args()


def ensure_best_rules(rules_dir: str, init_rules_text: str):
    os.makedirs(rules_dir, exist_ok=True)
    best_path = os.path.join(rules_dir, "best_rules.txt")
    if not os.path.exists(best_path):
        with open(best_path, "w", encoding="utf-8") as f:
            f.write(init_rules_text)
        print(f"[init] created: {best_path}")
    return best_path


def main():
    args = parse_args()

    os.makedirs(args.work_dir, exist_ok=True)
    data_pool_dir = os.path.join(args.work_dir, "data_pool")
    opt_out_dir = os.path.join(args.work_dir, "opt_out")
    os.makedirs(data_pool_dir, exist_ok=True)
    os.makedirs(opt_out_dir, exist_ok=True)

    # 初始化 best_rules.txt（如果没有）
    best_rules_path = ensure_best_rules(args.rules_dir, modB.DEFAULT_RULES_TEXT)

    # 初始化 LLM（A、B 共用同一个 LLM 实例）
    llm = LLM(
        model=args.model_path,
        trust_remote_code=True,
        dtype="bfloat16",
        gpu_memory_utilization=args.gpu_mem,
        tensor_parallel_size=args.tp_size,
        enable_prefix_caching=True,
        max_model_len=args.max_model_len,
    )

    t0 = time.time()

    for r in range(1, args.rounds + 1):
        print("\n" + "=" * 80)
        print(f"[LOOP ROUND {r}] using rules: {best_rules_path}")
        print("=" * 80)

        # ---------- 模块A：自动标注 ----------
        rules_text = auto_label.read_rules(best_rules_path)
        if args.unlabeled_csv:
            unlabeled = auto_label.load_unlabeled_csv(args.unlabeled_csv)

            accept_csv, ambig_csv = auto_label.run_auto_label(
                llm=llm,
                unlabeled=unlabeled,
                rules_text=rules_text,
                out_dir=data_pool_dir,
                round_id=r,
                n_samples=args.n_samples,
                temperature=args.temperature,
                accept_thr=args.accept_thr,
                max_tokens=128,
                limit=args.label_limit,
            )
        else:
            accept_csv, ambig_csv = "", ""
            print("[auto_label] skip (no unlabeled data)")

        # ---------- 合并训练池 ----------
        train_pool_csv = os.path.join(args.work_dir, f"train_pool_round_{r:03d}.csv")
        merge_train_pool(args.human_labeled_csv, accept_csv, train_pool_csv)

        # ---------- 模块B：规则优化 ----------
        # 注意：模块B要求 dev.csv 表头 query,label 或 query,query_type,label
        # 我们 train_pool_csv 是 query,query_type,label,source -> OK（label列存在）
        modB_args_out = os.path.join(opt_out_dir, f"round_{r:03d}")
        os.makedirs(modB_args_out, exist_ok=True)

        dev = modB.load_dev_from_csv(train_pool_csv)
        train_set, valid_set = modB.split_train_valid(dev, valid_ratio=args.valid_ratio, seed=42 + r)

        current_rules = auto_label.read_rules(best_rules_path)

        best_rules, best_train_acc, best_valid_acc = modB.optimize_rules(
            llm=llm,
            train_set=train_set,
            valid_set=valid_set,
            init_rules=current_rules,          # 关键：基于当前 best_rules 继续优化
            rounds=args.opt_rounds,
            batch_size=args.batch_size,
            out_dir=modB_args_out,
            n_candidates=args.n_candidates,
            max_tokens_a=args.max_tokens_a,
            debug=args.debug,
            seed=42 + r * 1000,
        )

        # 将模块B产出的 best_rules 写回 rules/best_rules.txt（作为下一轮的起点）
        new_best_path = os.path.join(args.rules_dir, "best_rules.txt")
        with open(new_best_path, "w", encoding="utf-8") as f:
            f.write(best_rules)

        # 版本化保存
        bump_rule_version(args.rules_dir, r, new_best_path)

        best_rules_path = new_best_path
        print(f"[LOOP ROUND {r}] done. best_train_acc={best_train_acc:.4f} best_valid_acc={best_valid_acc:.4f}")
        print(f"[LOOP ROUND {r}] ambiguous saved: {ambig_csv}")

        if args.pred_out and (args.unlabeled_csv or args.human_labeled_csv):
            rules_text = auto_label.read_rules(best_rules_path)
            src_paths = []
            if args.unlabeled_csv:
                src_paths.append(("unlabeled", args.unlabeled_csv))
            if args.human_labeled_csv:
                src_paths.append(("human", args.human_labeled_csv))

            out_rows = []
            seen = set()
            for src_tag, src_path in src_paths:
                rows = auto_label.load_rows_any(src_path)
                for i, row in enumerate(rows, 1):
                    q = str(row.get("query", "")).strip()
                    if not q:
                        continue
                    qt = str(row.get("query_type", "UNKNOWN")).strip() or "UNKNOWN"
                    key = (q, qt)
                    if key in seen:
                        continue
                    seen.add(key)
                    rec = auto_label.vote_label_for_one(
                        llm=llm,
                        q=q,
                        qt=qt,
                        rules_text=rules_text,
                        n_samples=args.n_samples,
                        temperature=args.temperature,
                        max_tokens=128,
                    )
                    row = dict(row)
                    row["pred"] = rec["pred"]
                    row["pred_conf"] = rec["conf"]
                    row["pred_reason"] = rec["reason"]
                    row["pred_source"] = src_tag
                    out_rows.append(row)
                    if i % 50 == 0:
                        print(f"[pred_out] processed {i}/{len(rows)} ({src_tag})")
            auto_label.write_rows_any(args.pred_out, out_rows)
            print(f"[pred_out] saved: {args.pred_out} (n={len(out_rows)}) from {', '.join(p for _, p in src_paths)}")

    print("\n" + "=" * 80)
    print(f"[DONE] total elapsed: {time.time()-t0:.2f}s")
    print(f"[DONE] final rules: {os.path.join(args.rules_dir, 'best_rules.txt')}")
    print("=" * 80)


if __name__ == "__main__":
    main()
