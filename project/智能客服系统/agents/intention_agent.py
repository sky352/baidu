"""
Intent agent for the paper assistant skeleton.
"""

import json
import logging
import re
from typing import Any, Dict, List, Optional, Tuple, Union

from agentscope.agent import AgentBase
from agentscope.message import Msg

logger = logging.getLogger(__name__)


class IntentionAgent(AgentBase):
    """Rule-first intention router for paper workflows."""

    INTENT_PATTERNS = {
        "paper_search": [
            re.compile(r"(找|搜索|检索|查|推荐).*(论文|paper)"),
            re.compile(r"(transformer|rag|lora|bert|gpt|vit|ppo|ddpm|图神经|扩散|强化学习)", re.IGNORECASE),
        ],
        "paper_qa": [
            re.compile(r"(这篇|那篇|前一篇|刚才那篇|这篇论文|那篇论文).*(方法|实验|结论|创新|贡献|怎么做|性能|结果|区别|局限)"),
            re.compile(r"[《\"].+[》\"].*(方法|实验|结论|创新|贡献|怎么做|性能|结果|区别|局限)"),
            re.compile(r"(论文|paper).*(方法|实验|结论|创新|贡献|怎么做|性能|结果|区别|局限)"),
            re.compile(r"(这篇|那篇|前一篇|刚才那篇|这篇论文|那篇论文).*(什么问题|什么能力|任务是什么|为什么|原理|作用|优势)"),
            re.compile(r"[《\"].+[》\"].*(什么问题|什么能力|任务是什么|为什么|原理|作用|优势)"),
            re.compile(r"(论文|paper).*(什么问题|什么能力|任务是什么|为什么|原理|作用|优势)"),
        ],
        "paper_implementation": [
            re.compile(r"(这篇|那篇|前一篇|刚才那篇|这篇论文|那篇论文).*(实现|源码|代码|复现|本地实现|中文讲解|implementation|source code|repo|reproduce)", re.IGNORECASE),
            re.compile(r"[《\"].+[》\"].*(实现|源码|代码|复现|本地实现|中文讲解|implementation|source code|repo|reproduce)", re.IGNORECASE),
            re.compile(r"(论文|paper).*(实现|源码|代码|复现|本地实现|中文讲解|implementation|source code|repo|reproduce)", re.IGNORECASE),
            re.compile(r"(有没有|有无|哪里有|在哪).*(实现|源码|代码|复现|implementation|source code|repo)", re.IGNORECASE),
            re.compile(r"(实现|源码|代码|复现|implementation|source code|repo|reproduce).*(在哪|哪里|有吗|有没有|教程)", re.IGNORECASE),
        ],
        "paper_reproduction": [
            re.compile(r"(这篇|那篇|前一篇|刚才那篇|这篇论文|那篇论文).*(怎么复现|如何复现|怎么跑|如何跑|运行命令|训练脚本|experiment|config|配置类|notebook)", re.IGNORECASE),
            re.compile(r"[《\"].+[》\"].*(怎么复现|如何复现|怎么跑|如何跑|运行命令|训练脚本|experiment|config|配置类|notebook)", re.IGNORECASE),
            re.compile(r"(论文|paper).*(怎么复现|如何复现|怎么跑|如何跑|运行命令|训练脚本|experiment|config|配置类|notebook)", re.IGNORECASE),
            re.compile(r"(复现|运行命令|训练脚本|experiment|config|配置类|notebook).*(在哪|哪里|有吗|怎么写)", re.IGNORECASE),
        ],
        "paper_summary": [
            re.compile(r"(总结|摘要|概述|讲什么|主要内容|核心内容|简述|概括).*(论文|paper)?"),
        ],
        "paper_download": [
            re.compile(r"(下载|获取|拉取|保存pdf|保存 PDF).*(论文|paper)?", re.IGNORECASE),
        ],
        "citation_export": [
            re.compile(r"(引用|参考文献|bibtex|apa|gb/?t|导出引用)", re.IGNORECASE),
        ],
        "library_manager": [
            re.compile(r"(加入文库|加入收藏|保存到文库|我的文库|收藏夹|阅读清单|记个笔记|写笔记|留个笔记|放进文库|放进我的文库)"),
        ],
    }

    CONTEXTUAL_CUE_PATTERN = re.compile(r"(这篇|那篇|第一篇|第二篇|上一条|刚才那篇|前一篇|它|这个工作|那个工作)")
    PAPER_TARGET_PATTERN = re.compile(r"[《\"].+[》\"]")
    SEARCH_VERB_PATTERN = re.compile(r"(找|搜索|检索|查|推荐|看看|搜几篇|来几篇|想看)")
    SUMMARY_CUE_PATTERN = re.compile(
        r"(总结|摘要|概述|讲什么|主要内容|核心内容|简述|概括|概括一下|过一下|大概在讲什么|主要讲什么|一句话总结|在讲啥|在做什么)"
    )
    QA_CUE_PATTERN = re.compile(
        r"(方法|实验|结论|创新|贡献|怎么做|性能|结果|区别|局限|为什么|原理|作用|优势|证明了什么|解决了什么问题|起什么作用|核心贡献)"
    )
    IMPL_CUE_PATTERN = re.compile(
        r"(实现|源码|代码|复现|本地实现|中文讲解|implementation|source code|repo|code|教程)",
        re.IGNORECASE,
    )
    REPRO_CUE_PATTERN = re.compile(
        r"(怎么复现|如何复现|怎么跑|如何跑|运行命令|训练脚本|experiment|config|配置类|notebook|复现指南)",
        re.IGNORECASE,
    )
    DOWNLOAD_CUE_PATTERN = re.compile(
        r"(下载|获取|拉取|存本地|存下来|存个\s*pdf|存个\s*PDF|收一下\s*pdf|留到本地|下下来|\bpdf\b)",
        re.IGNORECASE,
    )
    CITATION_CUE_PATTERN = re.compile(
        r"(引用|参考文献|bibtex|apa|gb/?t|gbt|\bbib\b|参考文献信息|ref\s*格式)",
        re.IGNORECASE,
    )
    LIBRARY_CUE_PATTERN = re.compile(
        r"(加入文库|加入收藏|保存到文库|我的文库|收藏夹|阅读清单|记个笔记|写笔记|留个笔记|放进文库|放进我的文库|帮我记一下|替我存着)"
    )
    MULTI_STEP_PATTERN = re.compile(r"(再|然后|顺便|并|并且|同时|先)")
    RANK_REFERENCE_PATTERN = re.compile(r"(第一篇|第二篇|前两篇|前两条)")
    GENERIC_TOPIC_PATTERN = re.compile(
        r"^(文章|论文|paper|来几篇paper|来几篇论文|几篇paper|几篇论文|想看点文章|想看点论文|给我来几篇paper|给我来几篇论文)$",
        re.IGNORECASE,
    )
    WEAK_QUERY_PATTERNS = {
        "paper_search": re.compile(r"(想看点文章|来几篇\s*paper|给我来几篇\s*paper|给我来几篇文章|想看点论文)"),
        "paper_summary": re.compile(r"(给我个摘要|先讲讲这篇文章|讲讲这篇文章|讲一下这篇文章|概括这篇)"),
        "paper_qa": re.compile(r"(它的方法怎么样|这个工作为什么有效|这篇为什么有效|方法怎么样)"),
        "paper_implementation": re.compile(r"(有没有实现|代码在哪|有没有代码|现成实现)"),
        "paper_reproduction": re.compile(r"(怎么复现|怎么跑|运行命令|训练脚本|配置类|notebook)"),
        "paper_download": re.compile(r"(给我存个\s*pdf|给我存个\s*PDF|这篇下下来|存本地|留到本地)"),
        "citation_export": re.compile(r"(参考文献格式给我一下|帮我导出引用|引用怎么写)"),
        "library_manager": re.compile(r"(帮我记一下|替我存着|先替我存着)"),
    }

    INTENT_DISPLAY = {
        "paper_search": "论文检索",
        "paper_qa": "论文问答",
        "paper_implementation": "论文实现",
        "paper_reproduction": "论文复现",
        "paper_summary": "论文摘要",
        "paper_download": "论文下载",
        "citation_export": "引用导出",
        "library_manager": "文库管理",
    }

    INTENT_PRIORITY = {
        "paper_search": 10,
        "paper_download": 50,
        "paper_implementation": 49,
        "paper_reproduction": 49,
        "paper_qa": 48,
        "paper_summary": 45,
        "citation_export": 40,
        "library_manager": 35,
    }

    def __init__(self, name: str = "IntentionAgent", model=None, **kwargs):
        super().__init__()
        self.name = name
        self.model = model

    @staticmethod
    def _normalize(value: Any) -> str:
        return str(value or "").strip()

    def _extract_user_query(self, x: Optional[Union[Msg, List[Msg]]]) -> Tuple[str, str]:
        if isinstance(x, list):
            messages = x
        elif isinstance(x, Msg):
            messages = [x]
        else:
            messages = []

        user_query = ""
        context_parts: List[str] = []
        for msg in messages:
            if getattr(msg, "role", "") == "user":
                user_query = self._normalize(getattr(msg, "content", ""))
            elif getattr(msg, "role", "") in {"assistant", "system"}:
                context_parts.append(self._normalize(getattr(msg, "content", "")))
        return user_query, "\n".join(part for part in context_parts if part)

    @staticmethod
    def _upsert_hit(
        hit_map: Dict[str, Tuple[float, str]],
        intent_name: str,
        confidence: float,
        reason: str,
    ) -> None:
        previous = hit_map.get(intent_name)
        if previous is None or confidence > previous[0]:
            hit_map[intent_name] = (confidence, reason)

    def _detect_intents(self, user_query: str) -> List[Tuple[str, float, str]]:
        query = self._normalize(user_query)
        hit_map: Dict[str, Tuple[float, str]] = {}

        for intent_name, patterns in self.INTENT_PATTERNS.items():
            matched = sum(1 for pattern in patterns if pattern.search(query))
            if matched:
                confidence = min(0.95, 0.76 + 0.08 * matched)
                self._upsert_hit(hit_map, intent_name, confidence, "命中了高置信规则路由。")

        for intent_name, pattern in self.WEAK_QUERY_PATTERNS.items():
            if pattern.search(query):
                self._upsert_hit(hit_map, intent_name, 0.82, "命中了弱触发短语规则。")

        if self.SUMMARY_CUE_PATTERN.search(query):
            self._upsert_hit(hit_map, "paper_summary", 0.84, "检测到摘要类表达。")
        if self.QA_CUE_PATTERN.search(query):
            self._upsert_hit(hit_map, "paper_qa", 0.84, "检测到论文细节提问表达。")
        if self.IMPL_CUE_PATTERN.search(query):
            self._upsert_hit(hit_map, "paper_implementation", 0.84, "检测到实现/代码类表达。")
        if self.REPRO_CUE_PATTERN.search(query):
            self._upsert_hit(hit_map, "paper_reproduction", 0.86, "检测到复现指导类表达。")
        if self.DOWNLOAD_CUE_PATTERN.search(query):
            self._upsert_hit(hit_map, "paper_download", 0.84, "检测到下载类表达。")
        if self.CITATION_CUE_PATTERN.search(query):
            self._upsert_hit(hit_map, "citation_export", 0.84, "检测到引用导出表达。")
        if self.LIBRARY_CUE_PATTERN.search(query):
            self._upsert_hit(hit_map, "library_manager", 0.84, "检测到文库管理表达。")
        if re.search(r"(我库里那篇|库里那篇)", query):
            self._upsert_hit(hit_map, "library_manager", 0.72, "检测到文库来源引用表达。")
        if self.SEARCH_VERB_PATTERN.search(query) and ("论文" in query or "paper" in query.lower()):
            self._upsert_hit(hit_map, "paper_search", 0.8, "检测到检索类表达。")

        if not hit_map and "论文" in query:
            self._upsert_hit(hit_map, "paper_search", 0.68, "检测到泛论文查询表达。")

        self._apply_negative_filters(query, hit_map)

        if self.RANK_REFERENCE_PATTERN.search(query):
            has_specific = any(
                name in hit_map
                for name in {
                    "paper_summary",
                    "paper_qa",
                    "paper_implementation",
                    "paper_download",
                    "citation_export",
                    "library_manager",
                }
            )
            if has_specific and "paper_search" not in hit_map:
                self._upsert_hit(hit_map, "paper_search", 0.83, "检测到排序引用，需依赖检索结果。")

        explicit_target = bool(self.PAPER_TARGET_PATTERN.search(query) or self.CONTEXTUAL_CUE_PATTERN.search(query))
        has_specific_intent = any(
            intent_name in {
                "paper_qa",
                "paper_implementation",
                "paper_reproduction",
                "paper_summary",
                "paper_download",
                "citation_export",
                "library_manager",
            }
            for intent_name in hit_map
        )
        has_search_verb = bool(self.SEARCH_VERB_PATTERN.search(query) and ("论文" in query or "paper" in query.lower()))
        if explicit_target and has_specific_intent and not has_search_verb:
            hit_map.pop("paper_search", None)

        if "paper_search" in hit_map and has_search_verb and self.MULTI_STEP_PATTERN.search(query):
            search_reason = hit_map["paper_search"][1]
            self._upsert_hit(hit_map, "paper_search", 0.96, search_reason)

        hits = [
            (intent_name, confidence, reason)
            for intent_name, (confidence, reason) in hit_map.items()
        ]
        hits.sort(key=lambda item: (item[1], self.INTENT_PRIORITY.get(item[0], 0)), reverse=True)
        return hits

    def _apply_negative_filters(self, query: str, hit_map: Dict[str, Tuple[float, str]]) -> None:
        if re.search(r"(不是要摘要|不用总结|先不用总结|不是问这篇讲什么|不是要总结|别总结)", query):
            hit_map.pop("paper_summary", None)
        if re.search(r"(先别下载|别下载|不是要下载|不用下载)", query):
            hit_map.pop("paper_download", None)
        if re.search(r"(不是要检索新论文|不是要检索|不用检索|别检索)", query):
            hit_map.pop("paper_search", None)

    def _extract_entities(self, user_query: str) -> Dict[str, str]:
        query = self._normalize(user_query)
        entities = {
            "paper_id": "",
            "paper_title": "",
            "topic": "",
            "author": "",
            "year": "",
            "question_focus": "",
            "library_action": "",
            "citation_format": "",
        }

        paper_id_match = re.search(r"PAPER-\d{4}", query, re.IGNORECASE)
        if paper_id_match:
            entities["paper_id"] = paper_id_match.group(0).upper()

        title_match = re.search(r"[《\"]([^》\"]+)[》\"]", query)
        if title_match:
            entities["paper_title"] = title_match.group(1).strip()

        year_match = re.search(r"(20\d{2}|19\d{2})", query)
        if year_match:
            entities["year"] = year_match.group(1)

        author_match = re.search(r"(作者|by)\s*[:：]?\s*([A-Za-z][A-Za-z .-]{2,})", query, re.IGNORECASE)
        if author_match:
            entities["author"] = author_match.group(2).strip()

        if "bibtex" in query.lower() or re.search(r"\bbib\b", query.lower()):
            entities["citation_format"] = "bibtex"
        elif "apa" in query.lower():
            entities["citation_format"] = "apa"
        elif any(token in query.lower() for token in ("gb/t", "gbt")):
            entities["citation_format"] = "gbt7714"

        for focus in ("方法", "实验", "结论", "创新", "贡献", "局限", "结果", "性能"):
            if focus in query:
                entities["question_focus"] = focus
                break

        if any(token in query for token in ("加入文库", "加入收藏", "保存到文库", "放进文库", "放进我的文库", "加到文库", "加到我的文库", "替我存着")):
            entities["library_action"] = "save"
        elif any(token in query for token in ("我的文库", "收藏夹", "阅读清单")):
            entities["library_action"] = "list"
        elif any(token in query for token in ("记个笔记", "写笔记", "留个笔记", "帮我记一下")):
            entities["library_action"] = "note"

        topic = query
        for noise in [
            "帮我", "给我", "请", "论文", "paper", "一下", "推荐", "检索", "搜索",
            "找", "总结", "摘要", "下载", "引用", "导出", "加入文库", "收藏", "我的文库",
            "概述", "简述", "帮我查", "帮我搜", "给我来几篇", "来几篇", "看看", "想看点",
        ]:
            topic = topic.replace(noise, " ")
        topic = re.sub(r"\s+", " ", topic).strip(" ，。,.")
        if re.fullmatch(r"(一篇|这篇|那篇|第一篇|第二篇|前一篇|某篇|这个|那个|一篇论文|文章)", topic):
            topic = ""
        if self.GENERIC_TOPIC_PATTERN.fullmatch(topic.replace(" ", "")):
            topic = ""
        if topic and not entities["paper_title"]:
            entities["topic"] = topic

        return entities

    def _has_contextual_target(self, query: str, has_context_support: bool) -> bool:
        return bool(has_context_support and self.CONTEXTUAL_CUE_PATTERN.search(query))

    def _query_has_target(self, query: str, entities: Dict[str, str], has_context_support: bool) -> bool:
        topic = entities.get("topic", "")
        return bool(
            entities.get("paper_title")
            or entities.get("paper_id")
            or self._has_meaningful_topic(topic)
            or self._has_contextual_target(query, has_context_support)
        )

    def _has_meaningful_topic(self, topic: str) -> bool:
        normalized_topic = self._normalize(topic)
        compact_topic = normalized_topic.replace(" ", "")
        if not normalized_topic:
            return False
        if len(compact_topic) <= 2:
            return False
        if self.GENERIC_TOPIC_PATTERN.fullmatch(compact_topic):
            return False
        if compact_topic in {
            "先讲讲这篇文章",
            "它的方法怎么样",
            "这个工作为什么有效",
            "有没有实现",
            "代码在哪",
            "存个PDF",
            "这篇下下来",
            "参考文献格式",
            "记",
        }:
            return False
        if self.SUMMARY_CUE_PATTERN.fullmatch(normalized_topic):
            return False
        if self.QA_CUE_PATTERN.fullmatch(normalized_topic):
            return False
        if self.IMPL_CUE_PATTERN.fullmatch(normalized_topic):
            return False
        if self.DOWNLOAD_CUE_PATTERN.fullmatch(normalized_topic):
            return False
        if self.CITATION_CUE_PATTERN.fullmatch(normalized_topic):
            return False
        if self.LIBRARY_CUE_PATTERN.fullmatch(normalized_topic):
            return False
        return True

    def _is_broad_search_request(self, query: str, entities: Dict[str, str]) -> bool:
        if self._has_meaningful_topic(entities.get("topic", "")):
            return True
        if self.SEARCH_VERB_PATTERN.search(query) and ("论文" in query or "paper" in query.lower()):
            return self._has_meaningful_topic(entities.get("topic", ""))
        if any(keyword in query.lower() for keyword in ("rag", "lora", "bert", "transformer", "vit", "ppo", "ddpm")):
            return True
        if any(keyword in query for keyword in ("图神经", "扩散", "强化学习")):
            return True
        return False

    def _has_explicit_implementation_request(self, query: str) -> bool:
        return bool(
            re.search(
                r"(源码|代码|中文讲解|实现说明|现成实现|本地实现|实现代码)",
                query,
                re.IGNORECASE,
            )
        )

    def _candidate_intents_for_query(self, query: str) -> List[str]:
        candidates: List[str] = []
        if self.SEARCH_VERB_PATTERN.search(query) and ("论文" in query or "paper" in query.lower()):
            candidates.append("paper_search")
        if self.SUMMARY_CUE_PATTERN.search(query):
            candidates.append("paper_summary")
        if self.QA_CUE_PATTERN.search(query):
            candidates.append("paper_qa")
        if self.IMPL_CUE_PATTERN.search(query):
            candidates.append("paper_implementation")
        if self.REPRO_CUE_PATTERN.search(query):
            candidates.append("paper_reproduction")
        if self.DOWNLOAD_CUE_PATTERN.search(query):
            candidates.append("paper_download")
        if self.CITATION_CUE_PATTERN.search(query):
            candidates.append("citation_export")
        if self.LIBRARY_CUE_PATTERN.search(query):
            candidates.append("library_manager")
        return candidates

    def _needs_clarification(
        self,
        intent_name: str,
        user_query: str,
        entities: Dict[str, str],
        has_context_support: bool,
    ) -> Optional[Dict[str, Any]]:
        query = self._normalize(user_query)
        query_has_target = self._query_has_target(query, entities, has_context_support)

        if not query_has_target:
            candidates = self._candidate_intents_for_query(query)
            if candidates and "paper_search" not in candidates:
                return {
                    "required": True,
                    "reason": "缺少目标论文",
                    "question": "你具体指的是哪篇论文？给我论文标题，或者先说研究主题，我先帮你检索。",
                    "candidates": [],
                }

        if intent_name == "paper_search" and not self._is_broad_search_request(query, entities):
            return {
                "required": True,
                "reason": "缺少明确检索主题",
                "question": "你想找哪个方向的论文？可以直接给我主题、方法名、作者或会议名。",
                "candidates": [],
            }

        if intent_name in {"paper_qa", "paper_implementation", "paper_reproduction", "paper_summary", "paper_download", "citation_export"}:
            if not query_has_target:
                return {
                    "required": True,
                    "reason": "缺少目标论文",
                    "question": "请告诉我具体论文标题，或者先说你想查的主题，我先帮你检索。",
                    "candidates": [],
                }

        if intent_name == "library_manager" and entities.get("library_action") in {"save", "note"} and not query_has_target:
            return {
                "required": True,
                "reason": "缺少目标论文",
                "question": "你想保存或记笔记的是哪篇论文？给我论文标题，或者先说主题我帮你找。",
                "candidates": [],
            }

        return None

    def _build_single_intent_schedule(
        self,
        intent_name: str,
        entities: Dict[str, str],
        user_query: str,
        has_context_support: bool,
    ) -> List[Dict[str, Any]]:
        direct_target = bool(
            entities.get("paper_id")
            or entities.get("paper_title")
            or self._has_contextual_target(user_query, has_context_support)
        )

        if intent_name == "paper_search":
            return [
                {
                    "agent_name": "paper_search",
                    "priority": 1,
                    "depends_on": [],
                    "reason": "用户要检索论文，需要先返回候选论文列表。",
                    "expected_output": "论文列表与摘要要点",
                }
            ]

        if intent_name == "paper_qa":
            if direct_target:
                return [
                    {
                        "agent_name": "paper_qa",
                        "priority": 1,
                        "depends_on": [],
                        "reason": "用户已经指向具体论文，可直接做论文问答。",
                        "expected_output": "基于论文内容的定向回答",
                    }
                ]
            return [
                {
                    "agent_name": "paper_search",
                    "priority": 1,
                    "depends_on": [],
                    "reason": "先定位用户问的是哪篇论文。",
                    "expected_output": "目标论文候选",
                },
                {
                    "agent_name": "paper_qa",
                    "priority": 2,
                    "depends_on": ["paper_search"],
                    "reason": "基于目标论文回答具体问题。",
                    "expected_output": "论文方法、实验或结论相关回答",
                },
            ]

        if intent_name == "paper_implementation":
            if direct_target:
                return [
                    {
                        "agent_name": "paper_implementation",
                        "priority": 1,
                        "depends_on": [],
                        "reason": "用户已经指向具体论文，可直接查询本地实现与文档。",
                        "expected_output": "实现文档、源码路径和中文讲解入口",
                    }
                ]
            return [
                {
                    "agent_name": "paper_search",
                    "priority": 1,
                    "depends_on": [],
                    "reason": "先定位用户问的是哪篇论文。",
                    "expected_output": "目标论文候选",
                },
                {
                    "agent_name": "paper_implementation",
                    "priority": 2,
                    "depends_on": ["paper_search"],
                    "reason": "基于目标论文返回本地实现资源。",
                    "expected_output": "实现文档、代码入口和复现线索",
                },
            ]

        if intent_name == "paper_reproduction":
            if direct_target:
                return [
                    {
                        "agent_name": "paper_reproduction",
                        "priority": 1,
                        "depends_on": [],
                        "reason": "用户已经指向具体论文，可直接生成复现指导。",
                        "expected_output": "运行命令、配置类和实验入口",
                    }
                ]
            return [
                {
                    "agent_name": "paper_search",
                    "priority": 1,
                    "depends_on": [],
                    "reason": "先定位用户想复现的是哪篇论文。",
                    "expected_output": "目标论文候选",
                },
                {
                    "agent_name": "paper_reproduction",
                    "priority": 2,
                    "depends_on": ["paper_search"],
                    "reason": "基于目标论文生成复现指导。",
                    "expected_output": "运行命令、配置类和实验入口",
                },
            ]

        if intent_name == "paper_summary":
            return [
                {
                    "agent_name": "paper_search",
                    "priority": 1,
                    "depends_on": [],
                    "reason": "先定位相关论文。",
                    "expected_output": "目标论文候选",
                },
                {
                    "agent_name": "paper_summary",
                    "priority": 2,
                    "depends_on": ["paper_search"],
                    "reason": "基于目标论文生成摘要。",
                    "expected_output": "论文摘要和阅读建议",
                },
            ]

        if intent_name == "paper_download":
            return [
                {
                    "agent_name": "paper_search",
                    "priority": 1,
                    "depends_on": [],
                    "reason": "先定位目标论文。",
                    "expected_output": "论文候选结果",
                },
                {
                    "agent_name": "paper_download",
                    "priority": 2,
                    "depends_on": ["paper_search"],
                    "reason": "为目标论文创建下载任务。",
                    "expected_output": "下载任务信息",
                },
            ]

        if intent_name == "citation_export":
            return [
                {
                    "agent_name": "paper_search",
                    "priority": 1,
                    "depends_on": [],
                    "reason": "先定位目标论文。",
                    "expected_output": "目标论文候选",
                },
                {
                    "agent_name": "citation_export",
                    "priority": 2,
                    "depends_on": ["paper_search"],
                    "reason": "为目标论文生成引用格式。",
                    "expected_output": "BibTeX、APA 或 GB/T 引用",
                },
            ]

        if intent_name == "library_manager":
            action = entities.get("library_action", "")
            if action == "list":
                return [
                    {
                        "agent_name": "library_manager",
                        "priority": 1,
                        "depends_on": [],
                        "reason": "用户想查看文库，直接读取文库即可。",
                        "expected_output": "已保存论文列表",
                    }
                ]

            return [
                {
                    "agent_name": "paper_search",
                    "priority": 1,
                    "depends_on": [],
                    "reason": "先定位要加入文库的目标论文。",
                    "expected_output": "目标论文候选",
                },
                {
                    "agent_name": "library_manager",
                    "priority": 2,
                    "depends_on": ["paper_search"],
                    "reason": "将目标论文保存到用户文库。",
                    "expected_output": "文库更新结果",
                },
            ]

        return [
            {
                "agent_name": "paper_search",
                "priority": 1,
                "depends_on": [],
                "reason": "默认回退为论文检索。",
                "expected_output": "论文列表",
            }
        ]

    @staticmethod
    def _expected_output_for_intent(intent_name: str) -> str:
        mapping = {
            "paper_summary": "论文摘要和阅读建议",
            "paper_qa": "基于论文内容的定向回答",
            "paper_implementation": "实现文档、代码入口和复现线索",
            "paper_reproduction": "运行命令、配置类和实验入口",
            "paper_download": "下载任务信息",
            "citation_export": "BibTeX、APA 或 GB/T 引用",
            "library_manager": "文库更新结果",
            "paper_search": "论文列表与摘要要点",
        }
        return mapping.get(intent_name, "任务结果")

    def _merge_multi_intent_schedule(
        self,
        primary_intent: str,
        pred_intent_names: List[str],
        entities: Dict[str, str],
        user_query: str,
        has_context_support: bool,
    ) -> List[Dict[str, Any]]:
        ordered_intents: List[str] = []
        for intent_name in [primary_intent] + pred_intent_names:
            if intent_name and intent_name not in ordered_intents:
                ordered_intents.append(intent_name)

        if (
            "paper_reproduction" in ordered_intents
            and "paper_implementation" in ordered_intents
            and not self._has_explicit_implementation_request(user_query)
        ):
            ordered_intents = [name for name in ordered_intents if name != "paper_implementation"]

        if len(ordered_intents) <= 1:
            return self._build_single_intent_schedule(primary_intent, entities, user_query, has_context_support)

        schedule: List[Dict[str, Any]] = [
            {
                "agent_name": "paper_search",
                "priority": 1,
                "depends_on": [],
                "reason": "复合请求需要先定位论文候选。",
                "expected_output": "目标论文候选",
            }
        ]

        for intent_name in ordered_intents:
            if intent_name == "paper_search":
                continue
            if intent_name == "library_manager" and not entities.get("library_action") and any(
                name in ordered_intents for name in {"paper_qa", "paper_implementation", "paper_summary", "paper_download", "citation_export"}
            ):
                continue
            schedule.append(
                {
                    "agent_name": intent_name,
                    "priority": 2,
                    "depends_on": ["paper_search"],
                    "reason": "基于检索结果继续执行后续子任务。",
                    "expected_output": self._expected_output_for_intent(intent_name),
                }
            )
        return schedule

    async def reply(self, x: Optional[Union[Msg, List[Msg]]] = None) -> Msg:
        user_query, context_str = self._extract_user_query(x)
        if not user_query:
            result = {
                "reasoning": "未收到有效用户问题。",
                "emotion": {"type": "neutral", "intensity": "low"},
                "intents": [],
                "key_entities": {},
                "rewritten_query": "",
                "agent_schedule": [],
                "clarification": {
                    "required": True,
                    "reason": "空问题",
                    "question": "请告诉我你想查什么论文，或者想对哪篇论文做摘要、下载或引用导出。",
                    "candidates": [],
                },
            }
            return Msg(name=self.name, content=json.dumps(result, ensure_ascii=False), role="assistant")

        hits = self._detect_intents(user_query)
        primary_intent, confidence, reason = hits[0] if hits else ("paper_search", 0.6, "默认回退到论文检索。")
        entities = self._extract_entities(user_query)
        has_context_support = bool(context_str)
        clarification = self._needs_clarification(primary_intent, user_query, entities, has_context_support)
        pred_intent_names = [intent_name for intent_name, _, _ in hits[:4]]

        intents = [
            {
                "type": intent_name,
                "confidence": round(score, 2),
                "description": self.INTENT_DISPLAY.get(intent_name, intent_name),
                "reason": hit_reason,
            }
            for intent_name, score, hit_reason in hits[:4]
        ]
        if not intents:
            intents = [
                {
                    "type": primary_intent,
                    "confidence": round(confidence, 2),
                    "description": self.INTENT_DISPLAY.get(primary_intent, primary_intent),
                    "reason": reason,
                }
            ]

        agent_schedule = self._merge_multi_intent_schedule(
            primary_intent,
            pred_intent_names,
            entities,
            user_query,
            has_context_support,
        )
        if clarification and clarification.get("required") and primary_intent in {"paper_qa", "paper_implementation"}:
            agent_schedule = [
                {
                    "agent_name": primary_intent,
                    "priority": 1,
                    "depends_on": [],
                    "reason": "用户意图已明确，但缺少目标论文，需要先澄清再执行。",
                    "expected_output": self._expected_output_for_intent(primary_intent),
                }
            ]

        result = {
            "reasoning": f"识别到用户当前需求更接近“{self.INTENT_DISPLAY.get(primary_intent, primary_intent)}”。",
            "emotion": {"type": "neutral", "intensity": "low"},
            "_emotion_meta": {"confidence": 0.0, "display": "", "priority_boost": 0},
            "intents": intents,
            "key_entities": entities,
            "rewritten_query": user_query,
            "agent_schedule": agent_schedule,
            "clarification": clarification or {
                "required": False,
                "reason": "",
                "question": "",
                "candidates": [],
            },
            "_routing_meta": {
                "source": "rule_first",
                "context_used": bool(context_str),
                "context_dependency": bool(self.CONTEXTUAL_CUE_PATTERN.search(user_query)),
                "predicted_intent_count": len(intents),
            },
        }
        return Msg(name=self.name, content=json.dumps(result, ensure_ascii=False), role="assistant")
