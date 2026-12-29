#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Build an independent 40-item holdout template for paper implementation navigation.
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

OUTPUT_TEMPLATE = PROJECT_ROOT / "data" / "eval" / "paper_implementation_eval_dataset.holdout_40_template.jsonl"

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


def suffix_keyword(value: str, marker: str) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    idx = text.find(marker)
    if idx >= 0:
        return text[idx:]
    return text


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
        patch = index.get_metadata_patch(arxiv_id)
        entries = patch.get("implementation_index", {}).get("entries", [])
        first = entries[0] if entries else {}
        output[paper_id] = {
            "paper_title": title,
            "status": "success" if entries else "no_implementation",
            "doc_keywords": [suffix_keyword(first.get("doc_local_path", ""), "docs/")] if first.get("doc_local_path") else [],
            "code_keywords": [suffix_keyword(first.get("code_local_path", ""), "labml_nn/")] if first.get("code_local_path") else [],
            "zh_doc_keywords": [suffix_keyword(first.get("zh_doc_local_path", ""), "docs/zh/")] if first.get("zh_doc_local_path") else [],
            "pdf_keywords": [Path(patch.get("implementation_index", {}).get("paper_pdf_path", "")).name] if patch.get("implementation_index", {}).get("paper_pdf_path", "") else [],
            "require_snippets": True,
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
        "gold_expected_doc_path_keywords": [],
        "gold_expected_code_path_keywords": [],
        "gold_expected_zh_doc_path_keywords": [],
        "gold_expected_pdf_path_keywords": [],
        "gold_require_snippets": None,
        "candidate_expected_status": row["candidate_expected_status"],
        "candidate_expected_doc_path_keywords": row["candidate_expected_doc_path_keywords"],
        "candidate_expected_code_path_keywords": row["candidate_expected_code_path_keywords"],
        "candidate_expected_zh_doc_path_keywords": row["candidate_expected_zh_doc_path_keywords"],
        "candidate_expected_pdf_path_keywords": row["candidate_expected_pdf_path_keywords"],
        "candidate_require_snippets": row["candidate_require_snippets"],
        "annotation_status": "pending",
        "annotator": "",
        "reviewer": "",
        "review_comment": "",
        "notes": row["notes"],
        "dataset_role": "holdout_test",
        "usage_note": "Do not use this dataset for implementation capability tuning; keep it as independent evaluation.",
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
    ) -> None:
        idx = len(rows) + 1
        hint = hint_map.get(paper_id, {})
        rows.append(
            {
                "id": f"paper_impl_holdout_{idx:03d}",
                "split": "dev" if idx % 2 == 1 else "test",
                "scenario_group": scenario_group,
                "difficulty": difficulty,
                "paper_id": paper_id,
                "paper_title": hint.get("paper_title", ""),
                "query": query,
                "history": history or [],
                "candidate_expected_status": candidate_status if candidate_status is not None else hint.get("status", "success"),
                "candidate_expected_doc_path_keywords": hint.get("doc_keywords", []),
                "candidate_expected_code_path_keywords": hint.get("code_keywords", []),
                "candidate_expected_zh_doc_path_keywords": hint.get("zh_doc_keywords", []),
                "candidate_expected_pdf_path_keywords": hint.get("pdf_keywords", []),
                "candidate_require_snippets": hint.get("require_snippets", False),
                "notes": notes,
            }
        )
        scenario_counter[scenario_group] += 1

    def add_missing_target(query: str, notes: str) -> None:
        idx = len(rows) + 1
        rows.append(
            {
                "id": f"paper_impl_holdout_{idx:03d}",
                "split": "dev" if idx % 2 == 1 else "test",
                "scenario_group": "ambiguous_target",
                "difficulty": "hard",
                "paper_id": "",
                "paper_title": "",
                "query": query,
                "history": [],
                "candidate_expected_status": "no_paper",
                "candidate_expected_doc_path_keywords": [],
                "candidate_expected_code_path_keywords": [],
                "candidate_expected_zh_doc_path_keywords": [],
                "candidate_expected_pdf_path_keywords": [],
                "candidate_require_snippets": False,
                "notes": notes,
            }
        )
        scenario_counter["ambiguous_target"] += 1

    # explicit_single = 12
    explicit_rows = [
        ("PAPER-0003", "《LoRA: Low-Rank Adaptation of Large Language Models》有本地实现吗？", "LoRA 显式实现查询"),
        ("PAPER-0003", "《LoRA: Low-Rank Adaptation of Large Language Models》的中文讲解和代码入口给我一下。", "LoRA 中文讲解"),
        ("PAPER-0001", "《Attention Is All You Need》的 annotated implementation 在哪？", "Transformer 实现导航"),
        ("PAPER-0006", "《BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding》有实现说明吗？", "BERT 实现导航"),
        ("PAPER-0007", "《An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale》的源码和文档在哪？", "ViT 实现导航"),
        ("PAPER-0008", "《Denoising Diffusion Probabilistic Models》有 annotated implementation 吗？", "DDPM 实现导航"),
        ("PAPER-0009", "《Proximal Policy Optimization Algorithms》对应的实现在哪？", "PPO 实现导航"),
        ("PAPER-0010", "《Graph Attention Networks》的代码入口在哪？", "GAT 实现导航"),
        ("PAPER-0001", "《Attention Is All You Need》的本地 PDF 和实现文档都给我。", "Transformer PDF+文档"),
        ("PAPER-0008", "《Denoising Diffusion Probabilistic Models》的中文讲解有吗？", "DDPM 中文讲解"),
        ("PAPER-0007", "《An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale》的实现说明给我。", "ViT 说明"),
        ("PAPER-0010", "《Graph Attention Networks》的 annotated doc 在哪？", "GAT 文档"),
    ]
    for paper_id, query, notes in explicit_rows:
        add(paper_id=paper_id, query=query, scenario_group="explicit_single", difficulty="easy", notes=notes)

    # contextual_followup = 8
    contextual_rows = [
        ("PAPER-0003", "这篇有没有中文讲解？", [{"role": "assistant", "content": "刚才我们讨论的是《LoRA: Low-Rank Adaptation of Large Language Models》这篇论文。"}], "LoRA 上下文实现查询"),
        ("PAPER-0008", "刚才那篇源码在哪", [{"role": "assistant", "content": "刚才我们讨论的是《Denoising Diffusion Probabilistic Models》这篇论文。"}], "DDPM 上下文源码"),
        ("PAPER-0010", "它有没有现成实现说明", [{"role": "assistant", "content": "刚才我们讨论的是《Graph Attention Networks》这篇论文。"}], "GAT 上下文实现"),
        ("PAPER-0007", "这篇的中文讲解和代码入口都给我", [{"role": "assistant", "content": "刚才我们讨论的是《An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale》这篇论文。"}], "ViT 上下文实现"),
        ("PAPER-0001", "那篇 Transformer 论文的实现文档在哪", [{"role": "assistant", "content": "刚才我们讨论的是《Attention Is All You Need》这篇论文。"}], "Transformer 上下文实现"),
        ("PAPER-0009", "PPO 那篇的本地实现给我", [{"role": "assistant", "content": "刚才我们讨论的是《Proximal Policy Optimization Algorithms》这篇论文。"}], "PPO 上下文实现"),
        ("PAPER-0006", "BERT 那篇的源码和讲解都看一下", [{"role": "assistant", "content": "刚才我们讨论的是《BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding》这篇论文。"}], "BERT 上下文实现"),
        ("PAPER-0003", "第一篇那个 LoRA 的实现在哪？", [{"role": "assistant", "content": "我给你找到了 3 篇 LoRA 相关论文，第一篇是 LoRA: Low-Rank Adaptation of Large Language Models。"}], "LoRA 排序引用实现"),
    ]
    for paper_id, query, history, notes in contextual_rows:
        add(paper_id=paper_id, query=query, history=history, scenario_group="contextual_followup", difficulty="medium", notes=notes)

    # noisy_robustness = 8
    noisy_rows = [
        ("PAPER-0003", "lora 那篇 code 在哪", "LoRA 噪声代码"),
        ("PAPER-0008", "ddpm 那篇有木有中文讲解", "DDPM 噪声中文讲解"),
        ("PAPER-0010", "gat 那篇 annotated doc 在哪", "GAT 英文文档"),
        ("PAPER-0007", "vit 那篇源码路径发我", "ViT 缩写源码"),
        ("PAPER-0001", "transformer 那篇 implementation 给我", "Transformer 英文实现"),
        ("PAPER-0006", "bert 那篇现成实现说明在哪", "BERT 缩写实现"),
        ("PAPER-0009", "ppo 那篇 code + doc 给我", "PPO 混合请求"),
        ("PAPER-0003", "LoRA 的 zh 讲解和入口代码", "LoRA 英文缩写中文讲解"),
    ]
    for paper_id, query, notes in noisy_rows:
        add(paper_id=paper_id, query=query, scenario_group="noisy_robustness", difficulty="hard", notes=notes)

    # ambiguous_target = 6
    for query, notes in [
        ("这篇论文有没有实现？", "缺失目标实现查询"),
        ("源码在哪？", "缺失目标源码查询"),
        ("中文讲解给我一下", "缺失目标中文讲解"),
        ("给我本地实现说明", "缺失目标实现说明"),
        ("实现入口发我", "缺失目标实现入口"),
        ("有没有 annotated doc", "缺失目标 annotated doc"),
    ]:
        add_missing_target(query, notes)

    # adversarial_overlap = 6
    overlap_rows = [
        ("PAPER-0003", "不用讲怎么复现，我只想知道它的源码在哪", "复现词干扰实现"),
        ("PAPER-0008", "不是要下载，我只是想看 DDPM 这篇的代码入口", "下载词干扰实现"),
        ("PAPER-0010", "别给我摘要，直接说 GAT 的实现文档在哪", "摘要词干扰实现"),
        ("PAPER-0007", "不是问它做什么，我就想看 ViT 有没有中文讲解", "摘要词干扰中文讲解"),
        ("PAPER-0001", "不用给我运行命令，我只看实现说明和源码", "复现词干扰源码"),
        ("PAPER-0006", "别导出引用，给我 BERT 的 annotated implementation", "引用词干扰实现"),
    ]
    for paper_id, query, notes in overlap_rows:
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
    print(f"Wrote implementation holdout template : {OUTPUT_TEMPLATE}")
    print(f"Total rows                            : {len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
