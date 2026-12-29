# -*- coding: utf-8 -*-
"""Core service layer for the paper assistant skeleton."""

import asyncio
import json
import logging
import os
import sys
import uuid
from typing import AsyncGenerator, Dict, List, Optional

project_root = os.path.dirname(os.path.abspath(__file__))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from agentscope.message import Msg
from agentscope.model import OpenAIChatModel

from agents.intention_agent import IntentionAgent
from agents.orchestration_agent import OrchestrationAgent
from config import (
    DOWNLOAD_CONFIG,
    IMPLEMENTATION_CONFIG,
    LLM_CONFIG,
    MEMORY_CONFIG,
    PAPER_CONFIG,
    RESILIENCE_CONFIG,
    ROUTING_CONFIG,
    SYSTEM_CONFIG,
    TRACING_CONFIG,
    VALIDATION_CONFIG,
)
from config_agentscope import init_agentscope
from context.memory_manager import MemoryManager
from models.download_task_db import DownloadTaskDB
from models.paper_db import PaperDB
from utils.circuit_breaker import CircuitBreaker, CircuitOpenError
from utils.implementation_index import load_implementation_index
from utils.llm_resilience import retry_with_backoff, run_health_check as check_llm_health

logger = logging.getLogger(__name__)


class SmartCSService:
    """Shared service used by Gradio and FastAPI."""

    def __init__(self):
        self.user_id: Optional[str] = None
        self.session_id: Optional[str] = None
        self.memory_manager: Optional[MemoryManager] = None
        self.orchestrator: Optional[OrchestrationAgent] = None
        self.intention_agent: Optional[IntentionAgent] = None
        self.model = None
        self._agent_cache: dict = {}
        self.circuit_breaker: Optional[CircuitBreaker] = None
        self.tracer = None
        self.output_validator = None
        self.paper_db: Optional[PaperDB] = None
        self.download_task_db: Optional[DownloadTaskDB] = None
        self.implementation_index = None
        self._initialized = False

    @property
    def initialized(self) -> bool:
        return self._initialized

    async def initialize(self, user_id: str = "research_user") -> Dict:
        self.user_id = user_id
        self.session_id = str(uuid.uuid4())[:8]

        init_agentscope()

        self.model = None
        if SYSTEM_CONFIG.get("enable_llm", True) and LLM_CONFIG.get("api_key"):
            timeout_sec = SYSTEM_CONFIG.get("timeout", 60)
            self.model = OpenAIChatModel(
                model_name=LLM_CONFIG["model_name"],
                api_key=LLM_CONFIG["api_key"],
                client_kwargs={"base_url": LLM_CONFIG["base_url"], "timeout": float(timeout_sec)},
                generate_kwargs={
                    "temperature": LLM_CONFIG.get("temperature", 0.3),
                    "max_tokens": LLM_CONFIG.get("max_tokens", 4096),
                },
            )
        else:
            logger.warning("LLM is disabled or ARK_API_KEY is missing; running in rule-based mode.")

        self.memory_manager = MemoryManager(
            user_id=self.user_id,
            session_id=self.session_id,
            llm_model=self.model,
        )
        self.intention_agent = IntentionAgent(name="IntentionAgent", model=self.model)

        from agents.lazy_agent_registry import LazyAgentRegistry

        self._agent_cache = {}
        lazy_registry = LazyAgentRegistry(
            model=self.model,
            cache=self._agent_cache,
            memory_manager=self.memory_manager,
        )

        from engine.tracer import Tracer
        self.tracer = Tracer(
            max_traces=TRACING_CONFIG.get("max_traces", 100),
            enabled=TRACING_CONFIG.get("enabled", True),
        )

        from engine.output_validator import OutputValidator
        self.output_validator = OutputValidator(
            min_quality_score=VALIDATION_CONFIG.get("min_quality_score", 0.6),
            max_retries=VALIDATION_CONFIG.get("max_retries", 2),
            enabled=VALIDATION_CONFIG.get("enabled", True),
        )

        self.paper_db = PaperDB(PAPER_CONFIG["paper_db_path"])
        self.paper_db.seed_demo_data()
        self.implementation_index = load_implementation_index(
            enabled=IMPLEMENTATION_CONFIG.get("enabled", True),
            repo_root=IMPLEMENTATION_CONFIG.get("repo_root", ""),
        )
        implementation_matches = 0
        if self.implementation_index:
            implementation_matches = self.implementation_index.sync_paper_db(self.paper_db)
        self.download_task_db = DownloadTaskDB(DOWNLOAD_CONFIG["download_task_db_path"])

        self.orchestrator = OrchestrationAgent(
            name="OrchestrationAgent",
            agent_registry=lazy_registry,
            memory_manager=self.memory_manager,
            tracer=self.tracer,
            output_validator=self.output_validator,
            ticket_db=None,
            order_db=None,
        )

        rc = RESILIENCE_CONFIG
        self.circuit_breaker = CircuitBreaker(
            failure_threshold=rc.get("circuit_failure_threshold", 5),
            recovery_timeout_sec=rc.get("circuit_recovery_timeout_sec", 60.0),
            half_open_successes=rc.get("circuit_half_open_successes", 2),
        )

        self._initialized = True
        stats = self.paper_db.get_statistics(self.user_id)
        return {
            "status": "ok",
            "user_id": self.user_id,
            "session_id": self.session_id,
            "papers_indexed": stats.get("total_papers", 0),
            "library_count": stats.get("library_count", 0),
            "llm_enabled": bool(self.model),
            "implementation_matches": implementation_matches,
        }

    async def chat(self, user_input: str) -> Dict:
        if not self._initialized:
            return {"type": "error", "answer": "系统未初始化", "raw": {}}

        if self.circuit_breaker:
            try:
                self.circuit_breaker.raise_if_open()
            except CircuitOpenError:
                return {"type": "error", "answer": "服务暂时不可用，请稍后再试。", "raw": {}}

        return await self._process_query(user_input)

    async def chat_stream(self, user_input: str) -> AsyncGenerator[str, None]:
        yield self._sse_event("status", {"stage": "intent", "message": "正在分析论文需求..."})
        result = await self.chat(user_input)

        agents = result.get("agents_called", [])
        if agents:
            yield self._sse_event("agents", {"agents": agents})

        answer = result.get("answer", "")
        chunk_size = 6
        for idx in range(0, len(answer), chunk_size):
            yield self._sse_event("token", {"text": answer[idx: idx + chunk_size]})
            await asyncio.sleep(0.01)

        yield self._sse_event(
            "done",
            {
                "trace_id": result.get("trace_id", ""),
                "duration_ms": result.get("duration_ms", 0),
            },
        )

    async def _process_query(self, user_input: str) -> Dict:
        rc = RESILIENCE_CONFIG
        max_retries = rc.get("max_retries", 3)

        long_term_summary = await self._get_long_term_summary(user_input)

        recent_context = self.memory_manager.short_term.get_recent_context(n_turns=5)
        context_messages: List[Msg] = []
        if long_term_summary:
            context_messages.append(Msg(name="system", content=long_term_summary, role="system"))
        for msg in recent_context:
            context_messages.append(Msg(name=msg["role"], content=msg["content"], role=msg["role"]))
        context_messages.append(Msg(name="user", content=user_input, role="user"))

        try:
            intention_result = await retry_with_backoff(
                lambda: self.intention_agent.reply(context_messages),
                max_retries=max_retries,
                base_delay_sec=rc.get("retry_base_delay_sec", 1.0),
                max_delay_sec=rc.get("retry_max_delay_sec", 15.0),
            )
            if self.circuit_breaker:
                self.circuit_breaker.record_success()
        except Exception as exc:
            if self.circuit_breaker:
                self.circuit_breaker.record_failure()
            return {"type": "error", "answer": f"意图识别失败: {exc}", "raw": {}}

        try:
            intention_data = json.loads(intention_result.content)
        except json.JSONDecodeError:
            return {"type": "error", "answer": "无法理解当前论文请求，请换一种说法。", "raw": {}}

        clarification = intention_data.get("clarification", {})
        if isinstance(clarification, dict) and clarification.get("required"):
            answer = clarification.get("question", "我需要你补充一下论文主题或标题。")
            self.memory_manager.add_message("user", user_input)
            self.memory_manager.add_message("assistant", answer)
            return {
                "type": "clarification",
                "answer": answer,
                "raw": {"clarification": clarification, "intention": intention_data},
                "agents_called": [],
            }

        self.memory_manager.add_message("user", user_input)

        try:
            orchestration_result = await retry_with_backoff(
                lambda: self.orchestrator.reply(intention_result),
                max_retries=max_retries,
                base_delay_sec=rc.get("retry_base_delay_sec", 1.0),
                max_delay_sec=rc.get("retry_max_delay_sec", 15.0),
            )
            if self.circuit_breaker:
                self.circuit_breaker.record_success()
        except Exception as exc:
            if self.circuit_breaker:
                self.circuit_breaker.record_failure()
            return {"type": "error", "answer": f"执行论文流程失败: {exc}", "raw": {}}

        try:
            result_data = json.loads(orchestration_result.content)
        except json.JSONDecodeError:
            result_data = {"status": "error", "results": [], "message": str(orchestration_result.content)}

        answer = self._extract_answer(result_data)
        agents_called = self._extract_agents_called(result_data)
        self.memory_manager.add_message("assistant", answer)

        return {
            "type": "answer",
            "answer": answer,
            "raw": result_data,
            "agents_called": agents_called,
            "trace_id": result_data.get("trace_id", ""),
            "duration_ms": result_data.get("total_duration_ms", 0),
        }

    async def health_check(self) -> Dict:
        cb_state = "unknown"
        if self.circuit_breaker:
            cb_state = self.circuit_breaker.get_status()["state"]

        if self.model and LLM_CONFIG.get("api_key"):
            ok, msg = await check_llm_health(
                base_url=LLM_CONFIG["base_url"],
                api_key=LLM_CONFIG["api_key"],
                model_name=LLM_CONFIG["model_name"],
                timeout_sec=RESILIENCE_CONFIG.get("health_check_timeout_sec", 10.0),
            )
        else:
            ok, msg = False, "LLM disabled or ARK_API_KEY is not configured"

        task_stats = self.download_task_db.get_statistics(self.user_id) if self.download_task_db else {}
        return {
            "llm_ok": ok,
            "llm_message": msg,
            "circuit_breaker": cb_state,
            "queued_downloads": task_stats.get("queued", 0),
        }

    def get_papers(self, limit: int = 10) -> List[Dict]:
        if not self.paper_db:
            return []
        return self._enrich_papers(self.paper_db.list_recent_papers(limit=limit))

    def search_papers(self, query: str, limit: int = None) -> List[Dict]:
        if not self.paper_db:
            return []
        papers = self.paper_db.search_papers(query, limit or PAPER_CONFIG.get("default_search_limit", 8))
        return self._enrich_papers(papers)

    def get_library(self, limit: int = 20) -> List[Dict]:
        if not self.paper_db:
            return []
        return self._enrich_papers(self.paper_db.get_library(self.user_id, limit=limit))

    def get_download_tasks(self, limit: int = 20) -> List[Dict]:
        if not self.download_task_db:
            return []
        return self.download_task_db.list_tasks(self.user_id, limit=limit)

    def get_notes(self, limit: int = 20) -> List[Dict]:
        if not self.paper_db:
            return []
        return self.paper_db.get_notes(self.user_id, limit=limit)

    def get_profile(self) -> Dict:
        if not self.memory_manager:
            return {}
        prefs = self.memory_manager.long_term.get_preference()
        frequent = self.memory_manager.long_term.get_frequent_categories(top_n=5)
        stats = self.memory_manager.long_term.data.get("statistics", {})
        paper_stats = self.paper_db.get_statistics(self.user_id) if self.paper_db else {}
        return {
            "research_preferences": prefs,
            "frequent_categories": frequent,
            "total_interactions": stats.get("total_interactions", 0),
            "paper_statistics": paper_stats,
        }

    def get_history(self, limit: int = 10) -> List[Dict]:
        if not self.memory_manager:
            return []
        return self.memory_manager.long_term.get_interaction_history(limit)

    def get_system_status(self) -> Dict:
        status = {"agents_loaded": len(self._agent_cache)}
        if self.memory_manager:
            ctx = self.memory_manager.get_full_context()
            status["short_term_messages"] = ctx["short_term"]["statistics"]["total_messages"]
            status["long_term_interactions"] = ctx["long_term"]["statistics"]["total_interactions"]
        if self.circuit_breaker:
            status["circuit_breaker"] = self.circuit_breaker.get_status()["state"]
        if self.tracer:
            status["trace_stats"] = self.tracer.get_statistics()
        if self.paper_db:
            status["paper_stats"] = self.paper_db.get_statistics(self.user_id)
            if self.implementation_index:
                papers = self.paper_db.list_recent_papers(limit=5000)
                status["paper_stats"]["implementation_count"] = sum(
                    1 for paper in papers if (paper.get("metadata_json", {}) or {}).get("has_implementation")
                )
        if self.download_task_db:
            status["download_task_stats"] = self.download_task_db.get_statistics(self.user_id)
        return status

    def get_traces(self, limit: int = 5) -> List[Dict]:
        if not self.tracer:
            return []
        traces = self.tracer.get_recent_traces(limit)
        return [
            {
                "trace_id": t.trace_id,
                "duration_ms": t.total_duration_ms,
                "tree": t.format_tree(),
                "spans": [
                    {
                        "agent": s.agent_name,
                        "duration_ms": s.duration_ms,
                        "status": s.status,
                    }
                    for s in t.spans
                ],
            }
            for t in traces
        ]

    def shutdown(self) -> None:
        if self.memory_manager:
            self.memory_manager.end_session()
        if self.paper_db:
            self.paper_db.close()
        if self.download_task_db:
            self.download_task_db.close()

    async def _get_long_term_summary(self, user_input: str = "") -> str:
        summary_parts: List[str] = []
        prefs = self.memory_manager.long_term.get_preference()
        if prefs:
            pref_lines = ["【长期研究偏好】"]
            for pref_key, pref_value in prefs.items():
                if not pref_value:
                    continue
                if isinstance(pref_value, list):
                    pref_lines.append(f"• {pref_key}: {', '.join(str(v) for v in pref_value)}")
                else:
                    pref_lines.append(f"• {pref_key}: {pref_value}")
            if len(pref_lines) > 1:
                summary_parts.extend(pref_lines)

        retrieved_memories = []
        if user_input.strip():
            retrieved_memories = self.memory_manager.search_relevant_memory(
                query=user_input,
                limit=MEMORY_CONFIG.get("retrieval_limit", 4),
            )

        if retrieved_memories:
            summary_parts.append("\n【相关历史记忆】")
            summary_parts.extend(self._format_retrieved_memories(retrieved_memories))

        should_use_summary = MEMORY_CONFIG.get("summary_enabled", True)
        if should_use_summary and MEMORY_CONFIG.get("summary_fallback_only", True):
            should_use_summary = not retrieved_memories

        if should_use_summary:
            chat_summary = await self.memory_manager.get_long_term_summary_async(
                max_messages=MEMORY_CONFIG.get("summary_max_messages", 40)
            )
            if chat_summary:
                summary_parts.append("\n【跨会话摘要】")
                summary_parts.append(chat_summary)

        return "\n".join(summary_parts) if summary_parts else ""

    def _enrich_papers(self, papers: List[Dict]) -> List[Dict]:
        if not self.implementation_index:
            return papers
        return [self.implementation_index.enrich_paper(paper) for paper in papers]

    @staticmethod
    def _format_retrieved_memories(memories: List[Dict]) -> List[str]:
        lines = []
        for idx, item in enumerate(memories, 1):
            timestamp = item.get("timestamp", "")
            date_str = timestamp[:10] if timestamp else ""
            score = item.get("score", 0.0)
            if item.get("memory_type") == "interaction":
                category = item.get("category", "interaction")
                summary = item.get("summary") or item.get("content", "")
                lines.append(f"{idx}. [互动/{category}] {summary} ({date_str}, score={score:.2f})")
            else:
                role = item.get("role", "chat")
                content = item.get("content", "")
                lines.append(f"{idx}. [对话/{role}] {content} ({date_str}, score={score:.2f})")
        return lines

    def _extract_answer(self, result_data: Dict) -> str:
        results = result_data.get("results", [])
        if not results:
            if result_data.get("status") == "no_agents":
                return "已经记录你的请求，但当前没有匹配的论文流程。"
            return "没有得到有效结果，请换一种说法再试一次。"

        successful_agents = {
            item.get("agent_name", "")
            for item in results
            if item.get("status", "") not in {"error", "skipped"}
        }
        hide_search_answer = "paper_search" in successful_agents and bool(
            successful_agents.intersection(
                {
                    "paper_qa",
                    "paper_summary",
                    "paper_implementation",
                    "paper_reproduction",
                    "paper_download",
                    "citation_export",
                    "library_manager",
                }
            )
        )
        hide_implementation_answer = "paper_reproduction" in successful_agents and "paper_implementation" in successful_agents

        parts: List[str] = []
        for result in results:
            agent_name = result.get("agent_name", "")
            status = result.get("status", "")
            data = result.get("data", {})

            if status == "error":
                parts.append(f"[{self._agent_display(agent_name)}] 处理失败: {data.get('error', '未知错误')}")
                continue
            if status == "skipped":
                continue
            if hide_search_answer and agent_name == "paper_search":
                continue
            if hide_implementation_answer and agent_name == "paper_implementation":
                continue

            text = self._extract_text_from_data(agent_name, data)
            if text:
                parts.append(text)
        return "\n\n".join(parts) if parts else "已处理你的论文请求。"

    def _extract_text_from_data(self, agent_name: str, data: Dict) -> str:
        if agent_name in {"paper_search", "paper_qa", "paper_summary", "paper_implementation", "paper_reproduction", "library_manager", "citation_export", "paper_download"}:
            return data.get("answer", "") or data.get("summary", "")

        for key in ("answer", "content", "result", "message", "summary", "text"):
            value = data.get(key)
            if isinstance(value, str) and value.strip():
                return value
        return ""

    def _extract_agents_called(self, result_data: Dict) -> List[Dict]:
        results = result_data.get("results", [])
        agents = []
        for item in results:
            agents.append(
                {
                    "name": item.get("agent_name", ""),
                    "display_name": self._agent_display(item.get("agent_name", "")),
                    "status": item.get("status", ""),
                    "duration_ms": item.get("duration_ms", 0),
                }
            )
        return agents

    @staticmethod
    def _agent_display(name: str) -> str:
        mapping = {
            "paper_search": "论文检索",
            "paper_qa": "论文问答",
            "paper_summary": "论文摘要",
            "paper_implementation": "论文实现",
            "paper_reproduction": "论文复现",
            "library_manager": "文库管理",
            "citation_export": "引用导出",
            "paper_download": "下载任务",
        }
        return mapping.get(name, name)

    @staticmethod
    def _sse_event(event_type: str, data: Dict) -> str:
        return json.dumps({"event": event_type, **data}, ensure_ascii=False)
