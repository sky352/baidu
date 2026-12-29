#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Build a 120-item paper intent formal template dataset.

This uses the existing gold-labeled dev60 dataset as the first 60 examples,
and appends 60 extra candidate-only examples for annotation.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_DATASET = PROJECT_ROOT / "data" / "eval" / "paper_intent_eval_dataset.dev60.jsonl"
OUTPUT_DATASET = PROJECT_ROOT / "data" / "eval" / "paper_intent_eval_dataset.formal_120_template.jsonl"


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def infer_scenario_group(row: Dict[str, Any]) -> str:
    if row.get("gold_should_clarify"):
        return "ambiguous_or_clarification"
    if row.get("history"):
        return "contextual_followup"
    if len(row.get("gold_intents", [])) > 1:
        return "multi_intent"
    return "single_intent"


def infer_difficulty(row: Dict[str, Any]) -> str:
    if row.get("gold_should_clarify"):
        return "easy"
    if row.get("history") or len(row.get("gold_intents", [])) > 1:
        return "medium"
    return "easy"


def to_formal_template(row: Dict[str, Any], idx: int, *, explicit_id: Optional[str] = None) -> Dict[str, Any]:
    split = "dev" if idx % 2 == 1 else "test"
    return {
        "id": explicit_id or f"paper_formal_{idx:03d}",
        "split": split,
        "scenario_group": infer_scenario_group(row),
        "difficulty": infer_difficulty(row),
        "query": row["query"],
        "history": row.get("history", []),
        "system_memory": row.get("system_memory", ""),
        "gold_primary_intent": "",
        "gold_intents": [],
        "gold_agent_schedule": [],
        "gold_should_clarify": None,
        "candidate_primary_intent": row["gold_primary_intent"],
        "candidate_intents": row["gold_intents"],
        "candidate_agent_schedule": row["gold_agent_schedule"],
        "candidate_should_clarify": bool(row.get("gold_should_clarify", False)),
        "annotation_status": "pending",
        "annotator": "",
        "reviewer": "",
        "review_comment": "",
        "notes": row.get("notes", ""),
    }


def single(agent_name: str) -> List[Dict[str, Any]]:
    return [{"agent_name": agent_name, "priority": 1, "depends_on": []}]


def search_then(agent_name: str) -> List[Dict[str, Any]]:
    return [
        {"agent_name": "paper_search", "priority": 1, "depends_on": []},
        {"agent_name": agent_name, "priority": 2, "depends_on": ["paper_search"]},
    ]


def build_extra_rows() -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []

    def add(
        query: str,
        primary: str,
        intents: List[str],
        schedule: List[Dict[str, Any]],
        *,
        clarify: bool = False,
        notes: str = "",
        history: Optional[List[Dict[str, str]]] = None,
        system_memory: str = "",
    ) -> None:
        rows.append(
            {
                "query": query,
                "gold_primary_intent": primary,
                "gold_intents": intents,
                "gold_agent_schedule": schedule,
                "gold_should_clarify": clarify,
                "notes": notes,
                "history": history or [],
                "system_memory": system_memory,
            }
        )

    # search
    for query, notes in [
        ("帮我找 few-shot learning 论文", "英文主题检索"),
        ("检索稀疏注意力相关论文", "主题检索"),
        ("给我推荐几篇 RETRO 论文", "主题检索"),
        ("搜索 RLHF 相关论文", "主题检索"),
        ("找几篇 prompt tuning 论文", "主题检索"),
        ("帮我查一下 diffusion transformer 论文", "主题检索"),
        ("想看 graph transformer 方向的论文", "主题检索"),
        ("推荐一些 language model scaling 论文", "主题检索"),
        ("帮我搜几篇 retrieval-augmented generation 论文", "英文检索"),
        ("我想看一看 multi-agent LLM 的论文", "主题检索"),
    ]:
        add(query, "paper_search", ["paper_search"], single("paper_search"), notes=notes)

    # summary
    for query, notes in [
        ("总结《Language Models are Few-Shot Learners》", "显式标题摘要"),
        ("概述《Graph Attention Networks》", "显式标题摘要"),
        ("简述《Proximal Policy Optimization Algorithms》", "显式标题摘要"),
        ("帮我概括《Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks》", "显式标题摘要"),
        ("给我做个摘要", "模糊摘要应追问"),
        ("概述一下论文", "模糊摘要应追问"),
        ("帮我讲一下那篇文章", "模糊摘要应追问"),
    ]:
        if notes == "显式标题摘要":
            add(query, "paper_summary", ["paper_summary"], search_then("paper_summary"), notes=notes)
        else:
            add(query, "paper_summary", ["paper_summary"], search_then("paper_summary"), clarify=True, notes=notes)

    # contextual summary with explicit history
    add(
        "这一篇论文主要讲什么？",
        "paper_summary",
        ["paper_summary"],
        search_then("paper_summary"),
        history=[{"role": "assistant", "content": "我们刚才讨论的是《Language Models are Few-Shot Learners》这篇论文。"}],
        notes="上下文摘要",
    )
    add(
        "帮我总结刚才那篇论文",
        "paper_summary",
        ["paper_summary"],
        search_then("paper_summary"),
        history=[{"role": "assistant", "content": "刚才我给你介绍的是《Graph Attention Networks》这篇论文。"}],
        notes="上下文摘要",
    )
    add(
        "帮我讲讲这篇论文的大意",
        "paper_summary",
        ["paper_summary"],
        search_then("paper_summary"),
        history=[{"role": "assistant", "content": "上一轮我们讨论的是《Proximal Policy Optimization Algorithms》这篇论文。"}],
        notes="上下文摘要",
    )

    # qa
    for query, notes in [
        ("《Language Models are Few-Shot Learners》证明了什么？", "显式标题问答"),
        ("《Denoising Diffusion Probabilistic Models》为什么有效？", "显式标题问答"),
        ("《An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale》的方法优势是什么？", "显式标题问答"),
        ("《Graph Attention Networks》的核心机制是什么？", "显式标题问答"),
        ("《Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks》为什么要结合检索？", "显式标题问答"),
        ("《BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding》为什么采用双向表示？", "显式标题问答"),
        ("《LoRA: Low-Rank Adaptation of Large Language Models》为什么参数更省？", "显式标题问答"),
        ("《Attention Is All You Need》的注意力机制解决了什么问题？", "显式标题问答"),
        ("这篇论文为什么更稳定？", "上下文问答"),
        ("它主要用了什么方法？", "上下文问答"),
    ]:
        if notes == "显式标题问答":
            add(query, "paper_qa", ["paper_qa"], single("paper_qa"), notes=notes)

    add(
        "这篇论文为什么更稳定？",
        "paper_qa",
        ["paper_qa"],
        single("paper_qa"),
        history=[{"role": "assistant", "content": "刚才我们讨论的是《Proximal Policy Optimization Algorithms》这篇论文。"}],
        notes="上下文问答",
    )
    add(
        "它主要用了什么方法？",
        "paper_qa",
        ["paper_qa"],
        single("paper_qa"),
        history=[{"role": "assistant", "content": "刚才我们讨论的是《Graph Attention Networks》这篇论文。"}],
        notes="上下文问答",
    )

    # implementation
    for query in [
        "《Language Models are Few-Shot Learners》有本地实现吗？",
        "《BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding》的实现代码在哪？",
        "《An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale》有没有中文讲解？",
        "《Denoising Diffusion Probabilistic Models》的 annotated implementation 在哪？",
        "《Graph Attention Networks》源码在哪？",
        "《Proximal Policy Optimization Algorithms》有本地实现吗？",
        "LoRA implementation 在哪里？",
        "这篇论文有实现代码吗？",
    ]:
        if "这篇论文" in query:
            add(
                query,
                "paper_implementation",
                ["paper_implementation"],
                single("paper_implementation"),
                history=[{"role": "assistant", "content": "刚才我们讨论的是《LoRA: Low-Rank Adaptation of Large Language Models》这篇论文。"}],
                notes="上下文实现查询",
            )
        else:
            add(query, "paper_implementation", ["paper_implementation"], single("paper_implementation"), notes="实现查询")

    # download
    for query, notes in [
        ("下载《Language Models are Few-Shot Learners》", "显式标题下载"),
        ("帮我拉取《Denoising Diffusion Probabilistic Models》的 PDF", "显式标题下载"),
        ("下载《Graph Attention Networks》这篇论文", "显式标题下载"),
        ("帮我获取《Proximal Policy Optimization Algorithms》的论文", "显式标题下载"),
        ("把这篇论文下载下来", "上下文下载"),
        ("下载上一条那篇论文", "上下文下载"),
        ("帮我下载论文", "模糊下载应追问"),
        ("帮我下载 PDF", "模糊下载应追问"),
    ]:
        if notes == "显式标题下载":
            add(query, "paper_download", ["paper_download"], search_then("paper_download"), notes=notes)
        elif notes == "上下文下载":
            add(
                query,
                "paper_download",
                ["paper_download"],
                search_then("paper_download"),
                history=[{"role": "assistant", "content": "刚才我们讨论的是《Denoising Diffusion Probabilistic Models》这篇论文。"}],
                notes=notes,
            )
        else:
            add(query, "paper_download", ["paper_download"], search_then("paper_download"), clarify=True, notes=notes)

    # citation
    for query, notes in [
        ("给我《Language Models are Few-Shot Learners》的 BibTeX", "显式标题引用"),
        ("导出《Graph Attention Networks》的 APA 引用", "显式标题引用"),
        ("《Denoising Diffusion Probabilistic Models》的 GB/T 7714 引用给我一下", "显式标题引用"),
        ("这篇论文的 BibTeX 发我", "上下文引用"),
        ("帮我生成引用", "模糊引用应追问"),
        ("导出参考文献格式", "模糊引用应追问"),
    ]:
        if notes == "显式标题引用":
            add(query, "citation_export", ["citation_export"], search_then("citation_export"), notes=notes)
        elif notes == "上下文引用":
            add(
                query,
                "citation_export",
                ["citation_export"],
                search_then("citation_export"),
                history=[{"role": "assistant", "content": "刚才我们讨论的是《Language Models are Few-Shot Learners》这篇论文。"}],
                notes=notes,
            )
        else:
            add(query, "citation_export", ["citation_export"], search_then("citation_export"), clarify=True, notes=notes)

    # library
    for query, notes in [
        ("查看我的收藏论文", "查看文库"),
        ("把《Language Models are Few-Shot Learners》加入文库", "加入文库"),
        ("保存《Graph Attention Networks》到文库", "加入文库"),
        ("给《Denoising Diffusion Probabilistic Models》记个笔记", "记笔记"),
    ]:
        if notes == "查看文库":
            add(query, "library_manager", ["library_manager"], single("library_manager"), notes=notes)
        else:
            add(query, "library_manager", ["library_manager"], search_then("library_manager"), notes=notes)

    # multi-intent
    add("帮我找 LoRA 论文，再总结第一篇", "paper_search", ["paper_search", "paper_summary"], single("paper_search"), notes="复合请求，建议先检索")
    add("先帮我找 RAG 论文，再把第一篇下载下来", "paper_search", ["paper_search", "paper_download"], single("paper_search"), notes="复合请求，建议先检索")
    add("帮我找 ViT 论文，再导出第一篇的 BibTeX", "paper_search", ["paper_search", "citation_export"], single("paper_search"), notes="复合请求，建议先检索")
    add("找几篇 BERT 论文，顺便看看第一篇有没有本地实现", "paper_search", ["paper_search", "paper_implementation"], single("paper_search"), notes="复合请求，建议先检索")

    assert len(rows) == 60, f"expected 60 extra rows, got {len(rows)}"
    return rows


def main() -> int:
    base_rows = load_jsonl(INPUT_DATASET)
    if len(base_rows) != 60:
        raise ValueError(f"expected 60 base rows from {INPUT_DATASET}, got {len(base_rows)}")

    extra_rows = build_extra_rows()
    formal_rows: List[Dict[str, Any]] = []

    for idx, row in enumerate(base_rows, 1):
        formal_rows.append(to_formal_template(row, idx))

    for offset, row in enumerate(extra_rows, 61):
        formal_rows.append(to_formal_template(row, offset))

    write_jsonl(OUTPUT_DATASET, formal_rows)
    print(f"Wrote {len(formal_rows)} rows to {OUTPUT_DATASET}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
