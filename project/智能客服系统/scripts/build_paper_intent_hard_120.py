#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Build a harder 120-item paper intent dataset.

Outputs:
1. hard_120_seed.jsonl
   Pre-filled gold labels, useful for immediate dry-run evaluation.
2. hard_120_template.jsonl
   Blank gold labels + candidate_* suggestions, useful for annotation/review.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_SEED = PROJECT_ROOT / "data" / "eval" / "paper_intent_eval_dataset.hard_120_seed.jsonl"
OUTPUT_TEMPLATE = PROJECT_ROOT / "data" / "eval" / "paper_intent_eval_dataset.hard_120_template.jsonl"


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


def direct_parallel(*agent_names: str) -> List[Dict[str, Any]]:
    return [{"agent_name": agent_name, "priority": 1, "depends_on": []} for agent_name in agent_names]


def ctx_discuss(title: str) -> List[Dict[str, str]]:
    return [{"role": "assistant", "content": f"刚才我们讨论的是《{title}》这篇论文。"}]


def ctx_search(topic: str, first_title: str, count: int = 3) -> List[Dict[str, str]]:
    return [{"role": "assistant", "content": f"我给你找到了 {count} 篇 {topic} 相关论文，第一篇是 {first_title}。"}]


def normalize_schedule(schedule: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    normalized: List[Dict[str, Any]] = []
    for item in schedule:
        normalized.append(
            {
                "agent_name": item["agent_name"],
                "priority": int(item.get("priority", 1)),
                "depends_on": list(item.get("depends_on", [])),
            }
        )
    return normalized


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
        "candidate_primary_intent": row["gold_primary_intent"],
        "candidate_intents": row["gold_intents"],
        "candidate_agent_schedule": row["gold_agent_schedule"],
        "candidate_should_clarify": row["gold_should_clarify"],
        "annotation_status": "pending",
        "annotator": "",
        "reviewer": "",
        "review_comment": "",
        "notes": row.get("notes", ""),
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
        row = {
            "id": f"paper_hard_{idx:03d}",
            "split": "dev" if idx % 2 == 1 else "test",
            "scenario_group": scenario_group,
            "difficulty": difficulty,
            "query": query,
            "history": history or [],
            "system_memory": system_memory,
            "gold_primary_intent": primary,
            "gold_intents": intents,
            "gold_agent_schedule": normalize_schedule(schedule),
            "gold_should_clarify": clarify,
            "notes": notes,
        }
        rows.append(row)
        scenario_counter[scenario_group] += 1

    # ------------------------------------------------------------------
    # explicit_single = 24
    # ------------------------------------------------------------------
    for query, notes in [
        ("帮我找 few-shot learning 论文", "显式单意图检索"),
        ("检索稀疏注意力相关论文", "显式单意图检索"),
        ("给我推荐几篇 RLHF 论文", "显式单意图检索"),
        ("搜索 graph transformer 论文", "显式单意图检索"),
        ("找几篇 prompt tuning 论文", "显式单意图检索"),
        ("帮我查 retrieval-augmented generation 论文", "显式单意图检索"),
    ]:
        add(query, "paper_search", ["paper_search"], single("paper_search"),
            scenario_group="explicit_single", difficulty="easy", notes=notes)

    for query in [
        "总结《Language Models are Few-Shot Learners》",
        "概述《Graph Attention Networks》",
        "简述《Proximal Policy Optimization Algorithms》",
        "帮我概括《Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks》",
    ]:
        add(query, "paper_summary", ["paper_summary"], search_then("paper_summary"),
            scenario_group="explicit_single", difficulty="easy", notes="显式标题摘要")

    for query in [
        "《Language Models are Few-Shot Learners》证明了什么？",
        "《Denoising Diffusion Probabilistic Models》为什么有效？",
        "《An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale》的方法优势是什么？",
        "《BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding》为什么采用双向表示？",
    ]:
        add(query, "paper_qa", ["paper_qa"], single("paper_qa"),
            scenario_group="explicit_single", difficulty="easy", notes="显式标题问答")

    for query in [
        "《Language Models are Few-Shot Learners》有本地实现吗？",
        "《Graph Attention Networks》源码在哪？",
        "《Denoising Diffusion Probabilistic Models》有没有中文讲解？",
    ]:
        add(query, "paper_implementation", ["paper_implementation"], single("paper_implementation"),
            scenario_group="explicit_single", difficulty="easy", notes="显式标题实现查询")

    for query in [
        "下载《Language Models are Few-Shot Learners》",
        "帮我拉取《Graph Attention Networks》的 PDF",
        "帮我下载《Proximal Policy Optimization Algorithms》",
    ]:
        add(query, "paper_download", ["paper_download"], search_then("paper_download"),
            scenario_group="explicit_single", difficulty="easy", notes="显式标题下载")

    for query, note in [
        ("给我《Language Models are Few-Shot Learners》的 BibTeX", "显式标题引用导出"),
        ("导出《Graph Attention Networks》的 APA 引用", "显式标题引用导出"),
    ]:
        add(query, "citation_export", ["citation_export"], search_then("citation_export"),
            scenario_group="explicit_single", difficulty="easy", notes=note)

    add("我的文库里有哪些论文？", "library_manager", ["library_manager"], single("library_manager"),
        scenario_group="explicit_single", difficulty="easy", notes="查看文库")
    add("把《Language Models are Few-Shot Learners》加入文库", "library_manager", ["library_manager"], search_then("library_manager"),
        scenario_group="explicit_single", difficulty="easy", notes="显式标题加入文库")

    # ------------------------------------------------------------------
    # weak_trigger_single = 18
    # ------------------------------------------------------------------
    for query in [
        "想看点检索增强生成方向的经典工作",
        "最近想补一下图神经网络那块的代表性论文",
        "我想先看看多智能体大模型方向有什么值得读的",
    ]:
        add(query, "paper_search", ["paper_search"], single("paper_search"),
            scenario_group="weak_trigger_single", difficulty="medium", notes="弱触发检索")

    for query in [
        "给我过一下《LoRA: Low-Rank Adaptation of Large Language Models》的核心思路",
        "《Graph Attention Networks》大概在讲什么",
        "想快速了解《Language Models are Few-Shot Learners》的主要内容",
    ]:
        add(query, "paper_summary", ["paper_summary"], search_then("paper_summary"),
            scenario_group="weak_trigger_single", difficulty="medium", notes="弱触发摘要")

    for query in [
        "《Attention Is All You Need》到底解决了什么问题",
        "《BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding》为什么要这样预训练",
        "《Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks》里检索模块起什么作用",
    ]:
        add(query, "paper_qa", ["paper_qa"], single("paper_qa"),
            scenario_group="weak_trigger_single", difficulty="medium", notes="弱触发问答")

    for query in [
        "《LoRA: Low-Rank Adaptation of Large Language Models》能找到现成代码吗",
        "《Graph Attention Networks》有没有能直接看的实现说明",
    ]:
        add(query, "paper_implementation", ["paper_implementation"], single("paper_implementation"),
            scenario_group="weak_trigger_single", difficulty="medium", notes="弱触发实现")

    for query in [
        "《Graph Attention Networks》那篇给我存下来",
        "想把《Language Models are Few-Shot Learners》留到本地",
        "《LoRA: Low-Rank Adaptation of Large Language Models》这篇帮我收一下 PDF",
    ]:
        add(query, "paper_download", ["paper_download"], search_then("paper_download"),
            scenario_group="weak_trigger_single", difficulty="medium", notes="弱触发下载")

    for query in [
        "《Graph Attention Networks》的参考文献信息发我",
        "《Language Models are Few-Shot Learners》引用怎么写",
    ]:
        add(query, "citation_export", ["citation_export"], search_then("citation_export"),
            scenario_group="weak_trigger_single", difficulty="medium", notes="弱触发引用")

    add("《LoRA: Low-Rank Adaptation of Large Language Models》先替我存着，后面再看",
        "library_manager", ["library_manager"], search_then("library_manager"),
        scenario_group="weak_trigger_single", difficulty="medium", notes="弱触发加入文库")
    add("给《Graph Attention Networks》留个笔记",
        "library_manager", ["library_manager"], search_then("library_manager"),
        scenario_group="weak_trigger_single", difficulty="medium", notes="弱触发记笔记")

    # ------------------------------------------------------------------
    # contextual_followup = 18
    # ------------------------------------------------------------------
    for query, history in [
        ("这一篇主要讲什么？", ctx_discuss("Language Models are Few-Shot Learners")),
        ("帮我总结刚才那篇论文", ctx_discuss("Graph Attention Networks")),
        ("这篇给我概括一下", ctx_discuss("Proximal Policy Optimization Algorithms")),
    ]:
        add(query, "paper_summary", ["paper_summary"], search_then("paper_summary"),
            scenario_group="contextual_followup", difficulty="medium", notes="依赖上下文摘要", history=history)

    for query, history in [
        ("这篇论文为什么更稳定？", ctx_discuss("Proximal Policy Optimization Algorithms")),
        ("它主要用了什么方法？", ctx_discuss("Graph Attention Networks")),
        ("这个工作的核心贡献是什么？", ctx_discuss("LoRA: Low-Rank Adaptation of Large Language Models")),
        ("那篇实验结论怎么样？", ctx_discuss("Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks")),
    ]:
        add(query, "paper_qa", ["paper_qa"], single("paper_qa"),
            scenario_group="contextual_followup", difficulty="medium", notes="依赖上下文问答", history=history)

    for query, history in [
        ("这篇有实现代码吗？", ctx_discuss("Denoising Diffusion Probabilistic Models")),
        ("刚才那篇源码在哪", ctx_discuss("Graph Attention Networks")),
        ("那个工作有没有中文讲解", ctx_discuss("An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale")),
    ]:
        add(query, "paper_implementation", ["paper_implementation"], single("paper_implementation"),
            scenario_group="contextual_followup", difficulty="medium", notes="依赖上下文实现查询", history=history)

    for query, history in [
        ("把这篇论文下载下来", ctx_discuss("Denoising Diffusion Probabilistic Models")),
        ("上一条那个给我存本地", ctx_discuss("LoRA: Low-Rank Adaptation of Large Language Models")),
        ("这篇下载一下", ctx_discuss("Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks")),
    ]:
        add(query, "paper_download", ["paper_download"], search_then("paper_download"),
            scenario_group="contextual_followup", difficulty="medium", notes="依赖上下文下载", history=history)

    for query, history in [
        ("这篇的 BibTeX 发我", ctx_discuss("Language Models are Few-Shot Learners")),
        ("给我上一条那篇的 APA 引用", ctx_discuss("Graph Attention Networks")),
        ("这篇参考文献格式给我一下", ctx_discuss("LoRA: Low-Rank Adaptation of Large Language Models")),
    ]:
        add(query, "citation_export", ["citation_export"], search_then("citation_export"),
            scenario_group="contextual_followup", difficulty="medium", notes="依赖上下文引用导出", history=history)

    for query, history, note in [
        ("把这篇加到我的文库", ctx_discuss("Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks"), "依赖上下文加入文库"),
        ("给刚才那篇记个笔记", ctx_discuss("BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding"), "依赖上下文记笔记"),
    ]:
        add(query, "library_manager", ["library_manager"], search_then("library_manager"),
            scenario_group="contextual_followup", difficulty="medium", notes=note, history=history)

    # ------------------------------------------------------------------
    # ambiguous_clarification = 16
    # ------------------------------------------------------------------
    for query in [
        "帮我找论文",
        "想看点文章",
        "给我来几篇 paper",
    ]:
        add(query, "paper_search", ["paper_search"], single("paper_search"),
            scenario_group="ambiguous_clarification", difficulty="hard", clarify=True, notes="模糊检索应追问")

    for query in [
        "帮我总结一下",
        "先讲讲这篇文章",
        "给我个摘要",
    ]:
        add(query, "paper_summary", ["paper_summary"], search_then("paper_summary"),
            scenario_group="ambiguous_clarification", difficulty="hard", clarify=True, notes="模糊摘要应追问")

    for query in [
        "它的方法怎么样",
        "这个工作为什么有效",
    ]:
        add(query, "paper_qa", ["paper_qa"], single("paper_qa"),
            scenario_group="ambiguous_clarification", difficulty="hard", clarify=True, notes="模糊问答应追问")

    for query in [
        "有没有实现",
        "代码在哪",
    ]:
        add(query, "paper_implementation", ["paper_implementation"], single("paper_implementation"),
            scenario_group="ambiguous_clarification", difficulty="hard", clarify=True, notes="模糊实现查询应追问")

    for query in [
        "帮我下载论文",
        "给我存个 PDF",
        "这篇下下来",
    ]:
        add(query, "paper_download", ["paper_download"], search_then("paper_download"),
            scenario_group="ambiguous_clarification", difficulty="hard", clarify=True, notes="模糊下载应追问")

    for query in [
        "帮我导出引用",
        "参考文献格式给我一下",
    ]:
        add(query, "citation_export", ["citation_export"], search_then("citation_export"),
            scenario_group="ambiguous_clarification", difficulty="hard", clarify=True, notes="模糊引用应追问")

    add("帮我记一下", "library_manager", ["library_manager"], search_then("library_manager"),
        scenario_group="ambiguous_clarification", difficulty="hard", clarify=True, notes="模糊文库操作应追问")

    # ------------------------------------------------------------------
    # multi_intent = 18
    # ------------------------------------------------------------------
    for query, primary, intents, schedule, notes in [
        ("先帮我找 RAG 论文，再总结第一篇", "paper_search", ["paper_search", "paper_summary"], search_then_parallel("paper_summary"), "检索后摘要"),
        ("帮我找 ViT 论文，再把第一篇下载下来", "paper_search", ["paper_search", "paper_download"], search_then_parallel("paper_download"), "检索后下载"),
        ("帮我找 LoRA 论文，再导出第一篇的 BibTeX", "paper_search", ["paper_search", "citation_export"], search_then_parallel("citation_export"), "检索后引用导出"),
        ("先搜几篇图神经网络论文，然后讲一下第一篇的主要方法", "paper_search", ["paper_search", "paper_qa"], search_then_parallel("paper_qa"), "检索后问答"),
        ("帮我找扩散模型论文，并看看第一篇有没有实现", "paper_search", ["paper_search", "paper_implementation"], search_then_parallel("paper_implementation"), "检索后实现查询"),
        ("给我找几篇 retrieval-augmented generation 论文，再放进我的文库", "paper_search", ["paper_search", "library_manager"], search_then_parallel("library_manager"), "检索后入库"),
        ("《Graph Attention Networks》这篇先给我一句话总结，再把引用导出来", "paper_summary", ["paper_summary", "citation_export"], search_then_parallel("paper_summary", "citation_export"), "摘要加引用导出"),
        ("《LoRA: Low-Rank Adaptation of Large Language Models》有没有实现，顺便帮我概括一下它在做什么", "paper_implementation", ["paper_implementation", "paper_summary"], search_then_parallel("paper_implementation", "paper_summary"), "实现加摘要"),
        ("《Language Models are Few-Shot Learners》下载下来，再给我 BibTeX", "paper_download", ["paper_download", "citation_export"], search_then_parallel("paper_download", "citation_export"), "下载加引用导出"),
        ("帮我找 few-shot learning 论文，然后把前两篇都加入文库", "paper_search", ["paper_search", "library_manager"], search_then_parallel("library_manager"), "检索后入库"),
        ("先找 PPO 论文，再说下第一篇为什么有效", "paper_search", ["paper_search", "paper_qa"], search_then_parallel("paper_qa"), "检索后问答"),
        ("先找 transformer 机器翻译论文，再帮我导出第一篇 APA", "paper_search", ["paper_search", "citation_export"], search_then_parallel("citation_export"), "检索后APA"),
        ("《Denoising Diffusion Probabilistic Models》先看有没有中文讲解，再说下它的核心贡献", "paper_implementation", ["paper_implementation", "paper_qa"], search_then_parallel("paper_implementation", "paper_qa"), "实现加问答"),
        ("帮我查 graph transformer 论文，并下载第一篇", "paper_search", ["paper_search", "paper_download"], search_then_parallel("paper_download"), "检索后下载"),
        ("帮我找 multi-agent LLM 论文，再把第一篇记个笔记", "paper_search", ["paper_search", "library_manager"], search_then_parallel("library_manager"), "检索后记笔记"),
        ("《BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding》先给我做个摘要，然后把它放进文库", "paper_summary", ["paper_summary", "library_manager"], search_then_parallel("paper_summary", "library_manager"), "摘要加入库"),
        ("先找 prompt tuning 论文，再看看第一篇有没有本地实现", "paper_search", ["paper_search", "paper_implementation"], search_then_parallel("paper_implementation"), "检索后实现查询"),
        ("帮我找 RLHF 论文，再把第一篇的 BibTeX 和一句话摘要发我", "paper_search", ["paper_search", "citation_export", "paper_summary"], search_then_parallel("citation_export", "paper_summary"), "检索后多下游任务"),
    ]:
        add(query, primary, intents, schedule,
            scenario_group="multi_intent", difficulty="hard", notes=notes)

    # ------------------------------------------------------------------
    # noisy_robustness = 12
    # ------------------------------------------------------------------
    noisy_cases = [
        ("帮我找 lora 相关 paper", "paper_search", ["paper_search"], single("paper_search"), "噪声检索", None, ""),
        ("想看 rag 这块的 经典papre", "paper_search", ["paper_search"], single("paper_search"), "噪声检索", None, ""),
        ("帮我总结《Attetion Is All You Need》", "paper_summary", ["paper_summary"], search_then("paper_summary"), "标题拼写错误摘要", None, ""),
        ("这篇论文的方法亮点 sh啥?", "paper_qa", ["paper_qa"], single("paper_qa"), "中英混杂问答", ctx_discuss("Graph Attention Networks"), ""),
        ("《Langauge Models are Few-Shot Learners》有 implementation 吗", "paper_implementation", ["paper_implementation"], single("paper_implementation"), "实现查询含英文和拼写错误", None, ""),
        ("把《Graph Attenton Networks》下载下啦", "paper_download", ["paper_download"], search_then("paper_download"), "标题错拼下载", None, ""),
        ("给我《LORA: Low-Rank Adaptation of Large Language Models》的 bib", "citation_export", ["citation_export"], search_then("citation_export"), "噪声引用导出", None, ""),
        ("把《Bret: Pre-training of Deep Bidirectional Transformers for Language Understanding》加入文库", "library_manager", ["library_manager"], search_then("library_manager"), "标题错拼入库", None, ""),
        ("loar 那篇给我存个 pdf", "paper_download", ["paper_download"], search_then("paper_download"), "错别字加上下文下载", ctx_discuss("LoRA: Low-Rank Adaptation of Large Language Models"), ""),
        ("这篇的 ref 格式发我", "citation_export", ["citation_export"], search_then("citation_export"), "缩写加上下文引用", ctx_discuss("Denoising Diffusion Probabilistic Models"), ""),
        ("帮我过下《Denoising Diffusion Probablistic Models》在讲啥", "paper_summary", ["paper_summary"], search_then("paper_summary"), "标题错拼摘要", None, ""),
        ("graph attention 那篇 code 在哪", "paper_implementation", ["paper_implementation"], single("paper_implementation"), "英文夹杂实现查询", ctx_discuss("Graph Attention Networks"), ""),
    ]
    for query, primary, intents, schedule, notes, history, system_memory in noisy_cases:
        add(query, primary, intents, schedule,
            scenario_group="noisy_robustness", difficulty="hard", notes=notes, history=history, system_memory=system_memory)

    # ------------------------------------------------------------------
    # adversarial_overlap = 8
    # ------------------------------------------------------------------
    for query, primary, intents, schedule, notes, history, system_memory in [
        ("不用给我源码，先看看这篇有没有现成实现，顺便一句话讲讲它在做什么", "paper_implementation", ["paper_implementation", "paper_summary"], search_then_parallel("paper_implementation", "paper_summary"), "实现与摘要重叠", ctx_discuss("Denoising Diffusion Probabilistic Models"), ""),
        ("帮我找 LoRA 论文，但先别下载，只告诉我第一篇的引用格式", "paper_search", ["paper_search", "citation_export"], search_then_parallel("citation_export"), "下载词干扰引用导出", None, ""),
        ("不是要摘要，我是想知道这篇方法跟以前有什么区别", "paper_qa", ["paper_qa"], single("paper_qa"), "摘要词干扰问答", ctx_discuss("BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding"), ""),
        ("别给我 BibTeX，我要的是能直接看的参考文献信息格式", "citation_export", ["citation_export"], search_then("citation_export"), "同一意图内部格式描述干扰", ctx_discuss("Graph Attention Networks"), ""),
        ("我不是要检索新论文，是想看看我库里那篇还有没有实现说明", "paper_implementation", ["paper_implementation", "library_manager"], search_then_parallel("paper_implementation"), "检索词干扰实现查询", None, "用户文库中已有《Graph Attention Networks》"),
        ("先不用总结，看看第一篇能不能直接下下来", "paper_search", ["paper_search", "paper_download"], search_then_parallel("paper_download"), "总结词干扰下载", ctx_search("LoRA", "LoRA: Low-Rank Adaptation of Large Language Models"), ""),
        ("这篇先别放文库，给我记个笔记就行", "library_manager", ["library_manager"], search_then("library_manager"), "文库和笔记动作混合", ctx_discuss("LoRA: Low-Rank Adaptation of Large Language Models"), ""),
        ("不是问这篇讲什么，我想确认它有没有中文讲解", "paper_implementation", ["paper_implementation"], single("paper_implementation"), "摘要词干扰实现查询", ctx_discuss("An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale"), ""),
    ]:
        add(query, primary, intents, schedule,
            scenario_group="adversarial_overlap", difficulty="hard", notes=notes, history=history, system_memory=system_memory)

    # ------------------------------------------------------------------
    # memory_based = 6
    # ------------------------------------------------------------------
    for query, primary, intents, schedule, notes, system_memory in [
        ("再给我找几篇和我之前常看的扩散模型类似的论文", "paper_search", ["paper_search"], single("paper_search"), "依赖长期偏好检索", "用户长期关注 diffusion models、score-based models"),
        ("把我之前收藏的那篇 LoRA 导出个 BibTeX", "citation_export", ["citation_export"], search_then("citation_export"), "依赖文库记忆导出引用", "用户文库包含《LoRA: Low-Rank Adaptation of Large Language Models》"),
        ("我上次记过笔记的那篇论文再给我概括一下", "paper_summary", ["paper_summary"], search_then("paper_summary"), "依赖笔记记忆摘要", "用户最近为《Graph Attention Networks》保存过 reading note"),
        ("我之前存过的 BERT 那篇有没有实现说明", "paper_implementation", ["paper_implementation"], single("paper_implementation"), "依赖文库记忆实现查询", "用户文库包含《BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding》"),
        ("把我最近关注的 retrieval 方向来几篇新的", "paper_search", ["paper_search"], single("paper_search"), "依赖偏好记忆检索", "用户长期研究偏好包含 retrieval、RAG、knowledge-intensive NLP"),
        ("我收藏过的那篇 PPO 给我下载一下", "paper_download", ["paper_download"], search_then("paper_download"), "依赖文库记忆下载", "用户文库包含《Proximal Policy Optimization Algorithms》"),
    ]:
        add(query, primary, intents, schedule,
            scenario_group="memory_based", difficulty="hard", notes=notes, system_memory=system_memory)

    expected_counts = {
        "explicit_single": 24,
        "weak_trigger_single": 18,
        "contextual_followup": 18,
        "ambiguous_clarification": 16,
        "multi_intent": 18,
        "noisy_robustness": 12,
        "adversarial_overlap": 8,
        "memory_based": 6,
    }

    if len(rows) != 120:
        raise ValueError(f"Expected 120 rows, got {len(rows)}")
    for scenario_group, expected in expected_counts.items():
        actual = scenario_counter.get(scenario_group, 0)
        if actual != expected:
            raise ValueError(f"Scenario count mismatch for {scenario_group}: expected {expected}, got {actual}")
    return rows


def main() -> int:
    rows = build_rows()
    templates = [to_template(row) for row in rows]

    write_jsonl(OUTPUT_SEED, rows)
    write_jsonl(OUTPUT_TEMPLATE, templates)

    print(f"Wrote seed dataset     : {OUTPUT_SEED}")
    print(f"Wrote template dataset : {OUTPUT_TEMPLATE}")
    print(f"Total rows             : {len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
