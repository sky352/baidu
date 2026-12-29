#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Build an independent 100-item holdout paper intent template dataset.

This file is intended for later human review and finalization.
It only contains candidate_* labels and should NOT be used for rule tuning.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_TEMPLATE = PROJECT_ROOT / "data" / "eval" / "paper_intent_eval_dataset.holdout_100_template.jsonl"


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def single(agent_name: str) -> List[Dict[str, Any]]:
    return [{"agent_name": agent_name, "priority": 1, "depends_on": []}]


def search_then(agent_name: str) -> List[Dict[str, Any]]:
    return [
        {"agent_name": "paper_search", "priority": 1, "depends_on": []},
        {"agent_name": agent_name, "priority": 2, "depends_on": ["paper_search"]},
    ]


def search_then_parallel(*agent_names: str) -> List[Dict[str, Any]]:
    schedule = [{"agent_name": "paper_search", "priority": 1, "depends_on": []}]
    for agent_name in agent_names:
        schedule.append(
            {
                "agent_name": agent_name,
                "priority": 2,
                "depends_on": ["paper_search"],
            }
        )
    return schedule


def ctx_discuss(title: str) -> List[Dict[str, str]]:
    return [{"role": "assistant", "content": f"刚才我们讨论的是《{title}》这篇论文。"}]


def ctx_search(topic: str, first_title: str, count: int = 3) -> List[Dict[str, str]]:
    return [{"role": "assistant", "content": f"我给你找到了 {count} 篇 {topic} 相关论文，第一篇是 {first_title}。"}]


def to_template(row: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "id": row["id"],
        "split": row["split"],
        "scenario_group": row["scenario_group"],
        "difficulty": row["difficulty"],
        "query": row["query"],
        "history": row.get("history", []),
        "system_memory": row.get("system_memory", ""),
        "gold_primary_intent": "",
        "gold_intents": [],
        "gold_agent_schedule": [],
        "gold_should_clarify": None,
        "candidate_primary_intent": row["candidate_primary_intent"],
        "candidate_intents": row["candidate_intents"],
        "candidate_agent_schedule": row["candidate_agent_schedule"],
        "candidate_should_clarify": row["candidate_should_clarify"],
        "annotation_status": "pending",
        "annotator": "",
        "reviewer": "",
        "review_comment": "",
        "notes": row["notes"],
        "dataset_role": "holdout_test",
        "usage_note": "Do not use this dataset for router tuning; keep it as independent evaluation.",
    }


def build_rows() -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    scenario_counter: Counter[str] = Counter()

    def add(
        query: str,
        primary: str,
        intents: List[str],
        schedule: List[Dict[str, Any]],
        *,
        scenario_group: str,
        difficulty: str,
        clarify: bool = False,
        notes: str = "",
        history: Optional[List[Dict[str, str]]] = None,
        system_memory: str = "",
    ) -> None:
        idx = len(rows) + 1
        rows.append(
            {
                "id": f"paper_holdout_{idx:03d}",
                "split": "dev" if idx % 2 == 1 else "test",
                "scenario_group": scenario_group,
                "difficulty": difficulty,
                "query": query,
                "history": history or [],
                "system_memory": system_memory,
                "candidate_primary_intent": primary,
                "candidate_intents": intents,
                "candidate_agent_schedule": schedule,
                "candidate_should_clarify": clarify,
                "notes": notes,
            }
        )
        scenario_counter[scenario_group] += 1

    # explicit_single = 18
    for query in [
        "帮我搜几篇 FlashAttention 相关论文",
        "查一下 InstructGPT 方向的论文",
        "推荐一些 Segment Anything 相关论文",
        "找几篇 Scaling Laws for Neural Language Models 相关工作",
        "看看 CLIP 这条线有哪些经典论文",
    ]:
        add(query, "paper_search", ["paper_search"], single("paper_search"),
            scenario_group="explicit_single", difficulty="easy", notes="显式单意图检索")

    for query in [
        "总结《Chain-of-Thought Prompting Elicits Reasoning in Large Language Models》",
        "概述《Swin Transformer: Hierarchical Vision Transformer using Shifted Windows》",
        "简述《Learning Transferable Visual Models From Natural Language Supervision》",
    ]:
        add(query, "paper_summary", ["paper_summary"], search_then("paper_summary"),
            scenario_group="explicit_single", difficulty="easy", notes="显式标题摘要")

    for query in [
        "《Self-Consistency Improves Chain of Thought Reasoning in Language Models》解决了什么问题？",
        "《Masked Autoencoders Are Scalable Vision Learners》的核心方法是什么？",
        "《PaLM: Scaling Language Modeling with Pathways》为什么有效？",
    ]:
        add(query, "paper_qa", ["paper_qa"], single("paper_qa"),
            scenario_group="explicit_single", difficulty="easy", notes="显式标题问答")

    for query in [
        "《FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness》有实现代码吗？",
        "《Swin Transformer: Hierarchical Vision Transformer using Shifted Windows》有没有中文讲解？",
    ]:
        add(query, "paper_implementation", ["paper_implementation"], single("paper_implementation"),
            scenario_group="explicit_single", difficulty="easy", notes="显式标题实现查询")

    for query in [
        "下载《Segment Anything》",
        "帮我拉取《PaLM: Scaling Language Modeling with Pathways》的 PDF",
    ]:
        add(query, "paper_download", ["paper_download"], search_then("paper_download"),
            scenario_group="explicit_single", difficulty="easy", notes="显式标题下载")

    for query in [
        "给我《Chain-of-Thought Prompting Elicits Reasoning in Large Language Models》的 BibTeX",
        "导出《Masked Autoencoders Are Scalable Vision Learners》的 APA 引用",
    ]:
        add(query, "citation_export", ["citation_export"], search_then("citation_export"),
            scenario_group="explicit_single", difficulty="easy", notes="显式标题引用导出")

    add("把《Segment Anything》加入文库", "library_manager", ["library_manager"], search_then("library_manager"),
        scenario_group="explicit_single", difficulty="easy", notes="显式标题加入文库")

    # weak_trigger_single = 16
    for query in [
        "最近想补一下视觉大模型那边的经典工作",
        "我想看看 reasoning prompting 这块最有代表性的论文",
        "想读点高效注意力机制相关的文章",
    ]:
        add(query, "paper_search", ["paper_search"], single("paper_search"),
            scenario_group="weak_trigger_single", difficulty="medium", notes="弱触发检索")

    for query in [
        "帮我快速过一下《Segment Anything》到底在做什么",
        "《PaLM: Scaling Language Modeling with Pathways》主要讲了啥",
        "我想先了解《Learning Transferable Visual Models From Natural Language Supervision》的大意",
    ]:
        add(query, "paper_summary", ["paper_summary"], search_then("paper_summary"),
            scenario_group="weak_trigger_single", difficulty="medium", notes="弱触发摘要")

    for query in [
        "《Chain-of-Thought Prompting Elicits Reasoning in Large Language Models》为什么能提升推理表现",
        "《Masked Autoencoders Are Scalable Vision Learners》相比传统方法强在哪",
        "《FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness》主要解决了什么瓶颈",
    ]:
        add(query, "paper_qa", ["paper_qa"], single("paper_qa"),
            scenario_group="weak_trigger_single", difficulty="medium", notes="弱触发问答")

    for query in [
        "《Swin Transformer: Hierarchical Vision Transformer using Shifted Windows》能找到现成实现吗",
        "《Learning Transferable Visual Models From Natural Language Supervision》有没有直接可看的复现说明",
    ]:
        add(query, "paper_implementation", ["paper_implementation"], single("paper_implementation"),
            scenario_group="weak_trigger_single", difficulty="medium", notes="弱触发实现")

    for query in [
        "《Segment Anything》这篇帮我留到本地",
        "《FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness》收一下 PDF",
    ]:
        add(query, "paper_download", ["paper_download"], search_then("paper_download"),
            scenario_group="weak_trigger_single", difficulty="medium", notes="弱触发下载")

    for query in [
        "《PaLM: Scaling Language Modeling with Pathways》引用怎么写",
        "《Chain-of-Thought Prompting Elicits Reasoning in Large Language Models》的参考文献信息发我",
    ]:
        add(query, "citation_export", ["citation_export"], search_then("citation_export"),
            scenario_group="weak_trigger_single", difficulty="medium", notes="弱触发引用")

    add("《Masked Autoencoders Are Scalable Vision Learners》先替我存着", "library_manager", ["library_manager"], search_then("library_manager"),
        scenario_group="weak_trigger_single", difficulty="medium", notes="弱触发加入文库")

    # contextual_followup = 16
    for query, history in [
        ("这一篇大概在讲什么？", ctx_discuss("Segment Anything")),
        ("帮我概括刚才那篇工作", ctx_discuss("PaLM: Scaling Language Modeling with Pathways")),
        ("这篇给我做个一句话摘要", ctx_discuss("Learning Transferable Visual Models From Natural Language Supervision")),
    ]:
        add(query, "paper_summary", ["paper_summary"], search_then("paper_summary"),
            scenario_group="contextual_followup", difficulty="medium", notes="依赖上下文摘要", history=history)

    for query, history in [
        ("它为什么比以前的方法更强？", ctx_discuss("Masked Autoencoders Are Scalable Vision Learners")),
        ("这个工作的主要贡献是什么？", ctx_discuss("Chain-of-Thought Prompting Elicits Reasoning in Large Language Models")),
        ("它的方法核心在哪？", ctx_discuss("FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness")),
    ]:
        add(query, "paper_qa", ["paper_qa"], single("paper_qa"),
            scenario_group="contextual_followup", difficulty="medium", notes="依赖上下文问答", history=history)

    for query, history in [
        ("这篇有中文讲解吗？", ctx_discuss("Swin Transformer: Hierarchical Vision Transformer using Shifted Windows")),
        ("刚才那篇源码在哪", ctx_discuss("Segment Anything")),
        ("它有没有现成实现说明", ctx_discuss("PaLM: Scaling Language Modeling with Pathways")),
    ]:
        add(query, "paper_implementation", ["paper_implementation"], single("paper_implementation"),
            scenario_group="contextual_followup", difficulty="medium", notes="依赖上下文实现查询", history=history)

    for query, history in [
        ("把这篇直接下下来", ctx_discuss("FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness")),
        ("上一条那个存本地", ctx_discuss("Masked Autoencoders Are Scalable Vision Learners")),
    ]:
        add(query, "paper_download", ["paper_download"], search_then("paper_download"),
            scenario_group="contextual_followup", difficulty="medium", notes="依赖上下文下载", history=history)

    for query, history in [
        ("这篇的 BibTeX 发我", ctx_discuss("Segment Anything")),
        ("给我上一条那篇的 APA 引用", ctx_discuss("Self-Consistency Improves Chain of Thought Reasoning in Language Models")),
    ]:
        add(query, "citation_export", ["citation_export"], search_then("citation_export"),
            scenario_group="contextual_followup", difficulty="medium", notes="依赖上下文引用", history=history)

    for query, history in [
        ("把这篇加到文库里", ctx_discuss("Learning Transferable Visual Models From Natural Language Supervision")),
        ("给这篇记个笔记", ctx_discuss("Chain-of-Thought Prompting Elicits Reasoning in Large Language Models")),
        ("先把刚才那篇收进文库", ctx_discuss("Segment Anything")),
    ]:
        add(query, "library_manager", ["library_manager"], search_then("library_manager"),
            scenario_group="contextual_followup", difficulty="medium", notes="依赖上下文文库操作", history=history)

    # ambiguous_clarification = 14
    for query, primary, schedule, note in [
        ("给我找点论文", "paper_search", single("paper_search"), "模糊检索应追问"),
        ("来几篇 paper 看看", "paper_search", single("paper_search"), "模糊检索应追问"),
        ("帮我讲一下", "paper_summary", search_then("paper_summary"), "模糊摘要应追问"),
        ("先概括一下吧", "paper_summary", search_then("paper_summary"), "模糊摘要应追问"),
        ("它为什么强", "paper_qa", single("paper_qa"), "模糊问答应追问"),
        ("方法细节说一下", "paper_qa", single("paper_qa"), "模糊问答应追问"),
        ("有没有复现", "paper_implementation", single("paper_implementation"), "模糊实现应追问"),
        ("源码给我", "paper_implementation", single("paper_implementation"), "模糊实现应追问"),
        ("帮我把 PDF 下下来", "paper_download", search_then("paper_download"), "模糊下载应追问"),
        ("存个论文到本地", "paper_download", search_then("paper_download"), "模糊下载应追问"),
        ("帮我整一下引用", "citation_export", search_then("citation_export"), "模糊引用应追问"),
        ("参考文献格式给下", "citation_export", search_then("citation_export"), "模糊引用应追问"),
        ("帮我记个东西", "library_manager", search_then("library_manager"), "模糊文库操作应追问"),
        ("先收一下", "library_manager", search_then("library_manager"), "模糊文库操作应追问"),
    ]:
        add(query, primary, [primary], schedule,
            scenario_group="ambiguous_clarification", difficulty="hard", clarify=True, notes=note)

    # multi_intent = 14
    for query, primary, intents, schedule, notes in [
        ("先找几篇 FlashAttention 论文，再总结第一篇", "paper_search", ["paper_search", "paper_summary"], search_then_parallel("paper_summary"), "检索后摘要"),
        ("帮我查 Segment Anything 的论文，再导出第一篇 BibTeX", "paper_search", ["paper_search", "citation_export"], search_then_parallel("citation_export"), "检索后引用"),
        ("先搜一些 CLIP 相关论文，然后把第一篇下载下来", "paper_search", ["paper_search", "paper_download"], search_then_parallel("paper_download"), "检索后下载"),
        ("帮我找 reasoning prompting 论文，再看看第一篇有没有实现", "paper_search", ["paper_search", "paper_implementation"], search_then_parallel("paper_implementation"), "检索后实现"),
        ("先找 Swin Transformer 论文，再说下第一篇主要贡献", "paper_search", ["paper_search", "paper_qa"], search_then_parallel("paper_qa"), "检索后问答"),
        ("《Segment Anything》先给我做个摘要，再把它放进文库", "paper_summary", ["paper_summary", "library_manager"], search_then_parallel("paper_summary", "library_manager"), "摘要加文库"),
        ("《Chain-of-Thought Prompting Elicits Reasoning in Large Language Models》有没有实现，顺便一句话讲讲它", "paper_implementation", ["paper_implementation", "paper_summary"], search_then_parallel("paper_implementation", "paper_summary"), "实现加摘要"),
        ("《Masked Autoencoders Are Scalable Vision Learners》下载下来，再给我 APA 引用", "paper_download", ["paper_download", "citation_export"], search_then_parallel("paper_download", "citation_export"), "下载加引用"),
        ("帮我找 few-shot reasoning 论文，再把前两篇加入文库", "paper_search", ["paper_search", "library_manager"], search_then_parallel("library_manager"), "检索后入库"),
        ("先找 Scaling Laws 论文，再讲讲第一篇的方法", "paper_search", ["paper_search", "paper_qa"], search_then_parallel("paper_qa"), "检索后问答"),
        ("《PaLM: Scaling Language Modeling with Pathways》先看有没有中文讲解，再说下它的优点", "paper_implementation", ["paper_implementation", "paper_qa"], search_then_parallel("paper_implementation", "paper_qa"), "实现加问答"),
        ("先找 Segment Anything 论文，再帮我导出第一篇的 APA 和一句话摘要", "paper_search", ["paper_search", "citation_export", "paper_summary"], search_then_parallel("citation_export", "paper_summary"), "检索后多下游"),
        ("帮我查 CLIP 论文，并把第一篇记个笔记", "paper_search", ["paper_search", "library_manager"], search_then_parallel("library_manager"), "检索后记笔记"),
        ("先找 MAE 论文，再看看第一篇能不能直接下载", "paper_search", ["paper_search", "paper_download"], search_then_parallel("paper_download"), "检索后下载"),
    ]:
        add(query, primary, intents, schedule,
            scenario_group="multi_intent", difficulty="hard", notes=notes)

    # noisy_robustness = 10
    noisy_rows = [
        ("给我查 flshattention 的 paper", "paper_search", ["paper_search"], single("paper_search"), "噪声检索", None),
        ("segmnt anything 这篇给我讲一下", "paper_summary", ["paper_summary"], search_then("paper_summary"), "标题错拼摘要", None),
        ("cot prompting 那篇 为什么更强", "paper_qa", ["paper_qa"], single("paper_qa"), "缩写问答", ctx_discuss("Chain-of-Thought Prompting Elicits Reasoning in Large Language Models")),
        ("swin transformer 那篇 code 在哪", "paper_implementation", ["paper_implementation"], single("paper_implementation"), "中英混杂实现", ctx_discuss("Swin Transformer: Hierarchical Vision Transformer using Shifted Windows")),
        ("把 mae 那篇 pdf 下下", "paper_download", ["paper_download"], search_then("paper_download"), "缩写下载", ctx_discuss("Masked Autoencoders Are Scalable Vision Learners")),
        ("给我 clip 那篇的 bib", "citation_export", ["citation_export"], search_then("citation_export"), "缩写引用", ctx_discuss("Learning Transferable Visual Models From Natural Language Supervision")),
        ("把 palm 那篇先收进文库", "library_manager", ["library_manager"], search_then("library_manager"), "缩写入库", ctx_discuss("PaLM: Scaling Language Modeling with Pathways")),
        ("这篇 work 的主要contrib 是啥", "paper_qa", ["paper_qa"], single("paper_qa"), "混中英问答", ctx_discuss("Segment Anything")),
        ("给 self-consistency 那篇整个 summary", "paper_summary", ["paper_summary"], search_then("paper_summary"), "英文夹杂摘要", None),
        ("flash attn 那篇有没有现成实现", "paper_implementation", ["paper_implementation"], single("paper_implementation"), "缩写实现", None),
    ]
    for query, primary, intents, schedule, notes, history in noisy_rows:
        add(query, primary, intents, schedule,
            scenario_group="noisy_robustness", difficulty="hard", notes=notes, history=history or [])

    # adversarial_overlap = 8
    for query, primary, intents, schedule, notes, history, system_memory in [
        ("不用给我源码，先说说这篇方法在干什么", "paper_qa", ["paper_qa", "paper_implementation"], search_then_parallel("paper_qa", "paper_implementation"), "实现词干扰问答", ctx_discuss("FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness"), ""),
        ("不是要下载，我只是想看第一篇的引用格式", "paper_search", ["paper_search", "citation_export"], search_then_parallel("citation_export"), "下载词干扰引用", ctx_search("Segment Anything", "Segment Anything"), ""),
        ("别总结，我要的是它和以前工作差在哪", "paper_qa", ["paper_qa"], single("paper_qa"), "摘要词干扰问答", ctx_discuss("Swin Transformer: Hierarchical Vision Transformer using Shifted Windows"), ""),
        ("我不是要检索新论文，是想确认我库里那篇有没有实现", "paper_implementation", ["paper_implementation", "library_manager"], search_then("paper_implementation"), "检索词干扰实现", None, "用户文库中已有《Segment Anything》"),
        ("先不用讲内容，看看这篇能不能直接下下来", "paper_download", ["paper_download"], search_then("paper_download"), "摘要词干扰下载", ctx_discuss("Masked Autoencoders Are Scalable Vision Learners"), ""),
        ("别给我 BibTeX，我要能直接复制进参考文献里的格式", "citation_export", ["citation_export"], search_then("citation_export"), "同意图内部格式干扰", ctx_discuss("Learning Transferable Visual Models From Natural Language Supervision"), ""),
        ("这篇先别放文库，给我留个笔记就行", "library_manager", ["library_manager"], search_then("library_manager"), "文库和笔记动作重叠", ctx_discuss("PaLM: Scaling Language Modeling with Pathways"), ""),
        ("不是问这篇在讲啥，我只想确认有没有中文讲解", "paper_implementation", ["paper_implementation"], single("paper_implementation"), "摘要词干扰实现", ctx_discuss("Segment Anything"), ""),
    ]:
        add(query, primary, intents, schedule,
            scenario_group="adversarial_overlap", difficulty="hard", notes=notes, history=history, system_memory=system_memory)

    # memory_based = 4
    for query, primary, intents, schedule, notes, system_memory in [
        ("再给我找几篇和我最近常看的多模态方向类似的论文", "paper_search", ["paper_search"], single("paper_search"), "依赖长期偏好检索", "用户长期关注 multimodal learning、vision-language alignment"),
        ("把我之前收藏的那篇 Segment Anything 导出个 BibTeX", "citation_export", ["citation_export"], search_then("citation_export"), "依赖文库记忆引用", "用户文库包含《Segment Anything》"),
        ("我记过笔记的那篇 Swin Transformer 再给我概括一下", "paper_summary", ["paper_summary"], search_then("paper_summary"), "依赖笔记记忆摘要", "用户最近为《Swin Transformer: Hierarchical Vision Transformer using Shifted Windows》保存过 reading note"),
        ("我存过的 CLIP 那篇有没有实现说明", "paper_implementation", ["paper_implementation"], single("paper_implementation"), "依赖文库记忆实现", "用户文库包含《Learning Transferable Visual Models From Natural Language Supervision》"),
    ]:
        add(query, primary, intents, schedule,
            scenario_group="memory_based", difficulty="hard", notes=notes, system_memory=system_memory)

    expected_counts = {
        "explicit_single": 18,
        "weak_trigger_single": 16,
        "contextual_followup": 16,
        "ambiguous_clarification": 14,
        "multi_intent": 14,
        "noisy_robustness": 10,
        "adversarial_overlap": 8,
        "memory_based": 4,
    }
    if len(rows) != 100:
        raise ValueError(f"Expected 100 rows, got {len(rows)}")
    for scenario_group, expected in expected_counts.items():
        actual = scenario_counter.get(scenario_group, 0)
        if actual != expected:
            raise ValueError(f"Scenario count mismatch for {scenario_group}: expected {expected}, got {actual}")
    return rows


def main() -> int:
    rows = build_rows()
    templates = [to_template(row) for row in rows]
    write_jsonl(OUTPUT_TEMPLATE, templates)
    print(f"Wrote holdout template : {OUTPUT_TEMPLATE}")
    print(f"Total rows             : {len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
