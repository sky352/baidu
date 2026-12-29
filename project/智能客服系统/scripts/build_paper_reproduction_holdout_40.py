#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Build an independent 40-item holdout template for paper reproduction guidance.

This dataset is intended for later human review and finalization.
It contains candidate_* expectations but blank gold_* labels.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import PAPER_CONFIG
from models.paper_db import PaperDB
from utils.implementation_index import load_implementation_index

OUTPUT_TEMPLATE = PROJECT_ROOT / "data" / "eval" / "paper_reproduction_eval_dataset.holdout_40_template.jsonl"


IMPLEMENTED_PAPERS = {
    "PAPER-0001": "Attention Is All You Need",
    "PAPER-0003": "LoRA: Low-Rank Adaptation of Large Language Models",
    "PAPER-0006": "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding",
    "PAPER-0007": "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale",
    "PAPER-0008": "Denoising Diffusion Probabilistic Models",
    "PAPER-0009": "Proximal Policy Optimization Algorithms",
    "PAPER-0010": "Graph Attention Networks",
}


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def normalize_hint_list(values: Any) -> List[str]:
    if not isinstance(values, list):
        return []
    output: List[str] = []
    for item in values:
        text = str(item or "").strip()
        if text and text not in output:
            output.append(text)
    return output


def build_hint_map() -> Dict[str, Dict[str, Any]]:
    db = PaperDB(PAPER_CONFIG["paper_db_path"])
    index = load_implementation_index(True, "/home/qianxiyu/annotated_deep_learning_paper_implementations")
    if not index:
        raise RuntimeError("implementation index is unavailable")

    output: Dict[str, Dict[str, Any]] = {}
    for paper_id, title in IMPLEMENTED_PAPERS.items():
        paper = db.get_paper(paper_id) or db.get_by_exact_title(title)
        if not paper:
            raise RuntimeError(f"paper not found in db: {paper_id} {title}")
        arxiv_id = index.resolve_arxiv_id(paper)
        hints = index.get_reproduction_hints(arxiv_id)
        output[paper_id] = {
            "paper_title": title,
            "status": "success",
            "run_commands": normalize_hint_list(hints.get("run_commands", [])),
            "entry_modules": normalize_hint_list(hints.get("entry_modules", [])),
            "config_classes": normalize_hint_list(hints.get("config_classes", [])),
            "datasets": normalize_hint_list(hints.get("dataset_hints", [])),
            "dependencies": normalize_hint_list(hints.get("external_dependencies", [])),
            "require_notebook": bool(hints.get("notebooks")),
        }
    db.close()
    return output


def to_template(row: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "id": row["id"],
        "split": row["split"],
        "scenario_group": row["scenario_group"],
        "difficulty": row["difficulty"],
        "paper_id": row["paper_id"],
        "paper_title": row["paper_title"],
        "query": row["query"],
        "history": row.get("history", []),
        "gold_expected_status": "",
        "gold_expected_run_commands": [],
        "gold_expected_entry_modules": [],
        "gold_expected_config_classes": [],
        "gold_expected_datasets": [],
        "gold_expected_dependencies": [],
        "gold_require_notebook": None,
        "candidate_expected_status": row["candidate_expected_status"],
        "candidate_expected_run_commands": row["candidate_expected_run_commands"],
        "candidate_expected_entry_modules": row["candidate_expected_entry_modules"],
        "candidate_expected_config_classes": row["candidate_expected_config_classes"],
        "candidate_expected_datasets": row["candidate_expected_datasets"],
        "candidate_expected_dependencies": row["candidate_expected_dependencies"],
        "candidate_require_notebook": row["candidate_require_notebook"],
        "annotation_status": "pending",
        "annotator": "",
        "reviewer": "",
        "review_comment": "",
        "notes": row["notes"],
        "dataset_role": "holdout_test",
        "usage_note": "Do not use this dataset for capability tuning; keep it as independent evaluation.",
    }


def build_rows() -> List[Dict[str, Any]]:
    hint_map = build_hint_map()
    rows: List[Dict[str, Any]] = []
    scenario_counter: Counter[str] = Counter()

    def add(
        *,
        paper_id: str,
        query: str,
        scenario_group: str,
        difficulty: str,
        notes: str,
        history: Optional[List[Dict[str, str]]] = None,
        candidate_status: Optional[str] = None,
        candidate_run_commands: Optional[List[str]] = None,
        candidate_entry_modules: Optional[List[str]] = None,
        candidate_config_classes: Optional[List[str]] = None,
        candidate_datasets: Optional[List[str]] = None,
        candidate_dependencies: Optional[List[str]] = None,
        candidate_require_notebook: Optional[bool] = None,
    ) -> None:
        idx = len(rows) + 1
        hint = hint_map.get(paper_id, {})
        rows.append(
            {
                "id": f"paper_repro_holdout_{idx:03d}",
                "split": "dev" if idx % 2 == 1 else "test",
                "scenario_group": scenario_group,
                "difficulty": difficulty,
                "paper_id": paper_id,
                "paper_title": hint.get("paper_title", ""),
                "query": query,
                "history": history or [],
                "candidate_expected_status": candidate_status if candidate_status is not None else hint.get("status", "success"),
                "candidate_expected_run_commands": candidate_run_commands if candidate_run_commands is not None else hint.get("run_commands", []),
                "candidate_expected_entry_modules": candidate_entry_modules if candidate_entry_modules is not None else hint.get("entry_modules", []),
                "candidate_expected_config_classes": candidate_config_classes if candidate_config_classes is not None else hint.get("config_classes", []),
                "candidate_expected_datasets": candidate_datasets if candidate_datasets is not None else hint.get("datasets", []),
                "candidate_expected_dependencies": candidate_dependencies if candidate_dependencies is not None else hint.get("dependencies", []),
                "candidate_require_notebook": candidate_require_notebook if candidate_require_notebook is not None else hint.get("require_notebook", False),
                "notes": notes,
            }
        )
        scenario_counter[scenario_group] += 1

    def add_missing_target(
        query: str,
        scenario_group: str,
        difficulty: str,
        notes: str,
    ) -> None:
        idx = len(rows) + 1
        rows.append(
            {
                "id": f"paper_repro_holdout_{idx:03d}",
                "split": "dev" if idx % 2 == 1 else "test",
                "scenario_group": scenario_group,
                "difficulty": difficulty,
                "paper_id": "",
                "paper_title": "",
                "query": query,
                "history": [],
                "candidate_expected_status": "no_paper",
                "candidate_expected_run_commands": [],
                "candidate_expected_entry_modules": [],
                "candidate_expected_config_classes": [],
                "candidate_expected_datasets": [],
                "candidate_expected_dependencies": [],
                "candidate_require_notebook": False,
                "notes": notes,
            }
        )
        scenario_counter[scenario_group] += 1

    # explicit_single = 12
    for paper_id, query, notes in [
        ("PAPER-0003", "《LoRA: Low-Rank Adaptation of Large Language Models》怎么复现？给我运行命令。", "LoRA 运行命令"),
        ("PAPER-0003", "《LoRA: Low-Rank Adaptation of Large Language Models》有 notebook 和配置类吗？", "LoRA notebook/config"),
        ("PAPER-0007", "《An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale》怎么跑起来？", "ViT 复现"),
        ("PAPER-0008", "《Denoising Diffusion Probabilistic Models》如何复现？给我实验入口。", "DDPM 复现"),
        ("PAPER-0010", "《Graph Attention Networks》怎么复现？有训练脚本吗？", "GAT 复现"),
        ("PAPER-0009", "《Proximal Policy Optimization Algorithms》怎么复现？", "PPO 复现"),
        ("PAPER-0001", "《Attention Is All You Need》这篇论文怎么复现？", "Transformer 复现"),
        ("PAPER-0006", "《BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding》的复现入口是什么？", "BERT 复现"),
        ("PAPER-0007", "给我《An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale》的运行命令、配置类和数据集线索。", "ViT 详细复现"),
        ("PAPER-0008", "《Denoising Diffusion Probabilistic Models》需要什么依赖和数据集？", "DDPM 依赖"),
        ("PAPER-0010", "《Graph Attention Networks》的 notebook 和入口模块在哪？", "GAT notebook/入口"),
        ("PAPER-0001", "《Attention Is All You Need》的训练入口和配置类给我一下。", "Transformer 入口"),
    ]:
        add(paper_id=paper_id, query=query, scenario_group="explicit_single", difficulty="easy", notes=notes)

    # contextual_followup = 8
    for paper_id, query, history, notes in [
        ("PAPER-0003", "这篇论文怎么复现？", [{"role": "assistant", "content": "刚才我们讨论的是《LoRA: Low-Rank Adaptation of Large Language Models》这篇论文。"}], "LoRA 上下文复现"),
        ("PAPER-0008", "它的运行命令是什么？", [{"role": "assistant", "content": "刚才我们讨论的是《Denoising Diffusion Probabilistic Models》这篇论文。"}], "DDPM 上下文命令"),
        ("PAPER-0010", "给我上一条那篇的训练入口。", [{"role": "assistant", "content": "刚才我们讨论的是《Graph Attention Networks》这篇论文。"}], "GAT 上下文入口"),
        ("PAPER-0009", "这篇有 notebook 吗？", [{"role": "assistant", "content": "刚才我们讨论的是《Proximal Policy Optimization Algorithms》这篇论文。"}], "PPO 上下文 notebook"),
        ("PAPER-0007", "刚才那篇需要什么数据集？", [{"role": "assistant", "content": "刚才我们讨论的是《An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale》这篇论文。"}], "ViT 上下文数据集"),
        ("PAPER-0001", "它的配置类是什么？", [{"role": "assistant", "content": "刚才我们讨论的是《Attention Is All You Need》这篇论文。"}], "Transformer 上下文配置类"),
        ("PAPER-0006", "这篇怎么跑起来？", [{"role": "assistant", "content": "刚才我们讨论的是《BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding》这篇论文。"}], "BERT 上下文复现"),
        ("PAPER-0003", "给我第一篇的 notebook 和命令。", [{"role": "assistant", "content": "我给你找到了 3 篇 LoRA 相关论文，第一篇是 LoRA: Low-Rank Adaptation of Large Language Models。"}], "排序引用复现"),
    ]:
        add(paper_id=paper_id, query=query, history=history, scenario_group="contextual_followup", difficulty="medium", notes=notes)

    # noisy_robustness = 8
    for paper_id, query, notes in [
        ("PAPER-0003", "lora 那篇咋复现，给我 run cmd", "LoRA 噪声复现"),
        ("PAPER-0007", "vit 那篇咋跑，需要啥dataset", "ViT 噪声数据集"),
        ("PAPER-0008", "ddpm 那篇 experiment 在哪", "DDPM 英文入口"),
        ("PAPER-0010", "gat 那篇有木有 notebook", "GAT 噪声 notebook"),
        ("PAPER-0009", "ppo 那篇 run command 给我", "PPO 噪声命令"),
        ("PAPER-0001", "transformer 那篇 config class 是啥", "Transformer 配置类"),
        ("PAPER-0006", "bert 那篇 train script 在哪", "BERT 训练脚本"),
        ("PAPER-0003", "LoRA 的 exp.py / notebook / deps 给我", "LoRA 英文缩写"),
    ]:
        add(paper_id=paper_id, query=query, scenario_group="noisy_robustness", difficulty="hard", notes=notes)

    # missing_target = 6
    for query, notes in [
        ("这篇论文怎么复现？", "缺失目标论文"),
        ("给我运行命令和 notebook", "缺失目标论文"),
        ("这个工作的配置类和数据集是什么", "缺失目标论文"),
        ("帮我看看怎么跑起来", "缺失目标论文"),
        ("训练入口给我", "缺失目标论文"),
        ("这篇的复现指南发我", "缺失目标论文"),
    ]:
        add_missing_target(query, "ambiguous_target", "hard", notes)

    # adversarial_overlap = 6
    overlap_cases = [
        ("PAPER-0003", "不是要看源码，我只想知道 LoRA 这篇怎么跑起来", "实现词干扰复现"),
        ("PAPER-0008", "别总结这篇，直接给我实验入口和运行命令", "摘要词干扰复现"),
        ("PAPER-0010", "不是让我下载，我是想拿到这篇的训练脚本", "下载词干扰复现"),
        ("PAPER-0007", "我不是要实现细节，我是想复现整个训练流程", "实现细节 vs 复现流程"),
        ("PAPER-0001", "别给我引用格式，给我这篇的 notebook 和 config", "引用词干扰复现"),
        ("PAPER-0006", "不用讲它做什么，告诉我怎么把它跑起来", "摘要干扰复现"),
    ]
    for paper_id, query, notes in overlap_cases:
        add(paper_id=paper_id, query=query, scenario_group="adversarial_overlap", difficulty="hard", notes=notes)

    expected_counts = {
        "explicit_single": 12,
        "contextual_followup": 8,
        "noisy_robustness": 8,
        "ambiguous_target": 6,
        "adversarial_overlap": 6,
    }
    if len(rows) != 40:
        raise ValueError(f"Expected 40 rows, got {len(rows)}")
    for scenario_group, expected in expected_counts.items():
        actual = scenario_counter.get(scenario_group, 0)
        if actual != expected:
            raise ValueError(f"Scenario count mismatch for {scenario_group}: expected {expected}, got {actual}")
    return rows


def main() -> int:
    rows = build_rows()
    templates = [to_template(row) for row in rows]
    write_jsonl(OUTPUT_TEMPLATE, templates)
    print(f"Wrote reproduction holdout template : {OUTPUT_TEMPLATE}")
    print(f"Total rows                         : {len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
