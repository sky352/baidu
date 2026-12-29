"""
SwarmCoordinator：Swarm 入口和智能路由

职责：
1. 智能路由（简单 → 单 Agent，复杂 → Swarm）
2. 初始化 SharedContext
3. 启动和监控 Swarm
4. 生成 SessionSummary
"""
import asyncio
import uuid
from datetime import datetime
from typing import Dict, Any, Optional, List
from loguru import logger

from core import LLMClient
from .shared_context import SharedContext
from .lead_agent import LeadAgent
from .events import Event, EventType
from agents import DataQueryAgent, AnalysisAgent, ModelingAgent
from memory import SessionSummaryManager, SessionSummary, ShortTermMemory, LongTermMemory


class SwarmCoordinator:
    """Swarm 协调器"""

    def __init__(
        self,
        llm_client: Optional[LLMClient] = None,
        enable_swarm: bool = True
    ):
        self.llm_client = llm_client or LLMClient()
        self.enable_swarm = enable_swarm

        self.lead_agent = LeadAgent(llm_client=self.llm_client)
        self.data_query_agent = DataQueryAgent()
        self.analysis_agent = AnalysisAgent()
        self.modeling_agent = ModelingAgent()

        self.worker_pool: List[Any] = [
            self.data_query_agent,
            self.analysis_agent,
            self.modeling_agent
        ]

        self.session_manager = SessionSummaryManager()
        self.short_term_memory = ShortTermMemory(storage_type="memory")
        self.long_term_memory = LongTermMemory()

        for worker in self.worker_pool:
            if hasattr(worker, 'loop'):
                worker.loop.short_term_memory = self.short_term_memory

        logger.info(f"SwarmCoordinator initialized with {len(self.worker_pool)} workers")

    def _get_agent_by_id(self, agent_id: str):
        mapping = {
            "data_query_agent": self.data_query_agent,
            "analysis_agent": self.analysis_agent,
            "modeling_agent": self.modeling_agent
        }
        return mapping.get(agent_id)

    async def process(
        self,
        question: str,
        context: Optional[Dict[str, Any]] = None,
        session_id: Optional[str] = None
    ) -> Dict[str, Any]:
        start_time = datetime.now()
        if session_id is None:
            session_id = f"{start_time.strftime('%Y%m%d-%H%M%S')}-{str(uuid.uuid4())[:8]}"

        logger.info(f"Processing question (session={session_id}): {question[:50]}...")

        # 统一记忆检索
        recent_history = self.short_term_memory.get_recent_messages(session_id=session_id, limit=10)
        similar_memories = self.long_term_memory.search_similar_sessions(query=question, limit=3)

        enhanced_context = context or {}
        if recent_history:
            enhanced_context["recent_history"] = [
                {"role": msg.get("role", ""), "content": msg.get("content", "")}
                for msg in recent_history
            ]
        if similar_memories:
            enhanced_context["historical_cases"] = [
                {"summary": mem["content"], "score": mem["score"]}
                for mem in similar_memories
            ]

        # LeadAgent 分解任务
        assessment = await self.lead_agent.assess_and_decompose(question, enhanced_context)
        subtasks = assessment.get("subtasks", [])
        logger.info(f"LeadAgent decomposed: {len(subtasks)} subtasks")

        final_answer = None
        mode = None

        if len(subtasks) == 1:
            task = subtasks[0]
            agent_id = task.get("assigned_agent")
            agent = self._get_agent_by_id(agent_id)
            if agent is None:
                logger.warning(f"Unknown agent_id: {agent_id}, fallback to DataQueryAgent")
                agent = self.data_query_agent

            logger.info(f"Route: Single Agent ({agent_id})")
            mode = "single_agent"
            result = await agent.process({
                'question': question,
                'context': enhanced_context,
                'session_id': session_id
            })
            final_answer = result.get('answer', '')
            result.update({
                'swarm_enabled': False,
                'session_id': session_id,
                'route_reason': f'单任务路由到 {agent_id}'
            })
            if 'disclaimer' not in result:
                result['disclaimer'] = "以上数据和分析仅供参考，具体以实际业务系统为准。"
            if 'suggestions' not in result:
                result['suggestions'] = []

        elif len(subtasks) >= 2 and self.enable_swarm:
            logger.info(f"Route: Swarm (Multi-Agent) - {len(subtasks)} tasks")
            mode = "swarm"
            result = await self._process_with_swarm(
                question=question,
                context=enhanced_context,
                assessment=assessment,
                session_id=session_id,
                start_time=start_time
            )
            final_answer = result.get('answer', '')
            return result

        else:
            if len(subtasks) == 0:
                logger.warning("No subtasks generated, fallback to DataQueryAgent")
                mode = "fallback"
            else:
                logger.info("Swarm disabled, fallback")
                mode = "disabled_swarm"

            result = await self.data_query_agent.process({
                'question': question,
                'context': enhanced_context,
                'session_id': session_id
            })
            final_answer = result.get('answer', '')
            result.update({'swarm_enabled': False, 'session_id': session_id})

        # 保存长期记忆
        end_time = datetime.now()
        try:
            self.long_term_memory.add_session_summary(
                session_id=session_id,
                question=question,
                answer=final_answer,
                metadata={
                    "mode": mode,
                    "subtasks_count": len(subtasks),
                    "total_time": (end_time - start_time).total_seconds(),
                }
            )
        except Exception as e:
            logger.error(f"Failed to save long-term memory: {e}")

        return result

    async def _process_with_swarm(
        self,
        question: str,
        context: Optional[Dict[str, Any]],
        assessment: Dict[str, Any],
        session_id: str,
        start_time: datetime
    ) -> Dict[str, Any]:
        shared_context = SharedContext(session_id=session_id)

        for worker in self.worker_pool:
            worker.attach_shared_context(shared_context)

        shared_context.publish_event(Event(
            type=EventType.SWARM_STARTED,
            source_agent="swarm_coordinator",
            data={"question": question, "num_subtasks": len(assessment.get("subtasks", []))}
        ))

        subtasks = self.lead_agent.create_subtasks(assessment, shared_context)
        logger.info(f"Created {len(subtasks)} subtasks")

        tasks = []
        for worker in self.worker_pool:
            task = asyncio.create_task(
                self._worker_execute_assigned_tasks(worker, shared_context)
            )
            tasks.append(task)

        timeout_occurred = False
        try:
            await asyncio.wait_for(
                asyncio.gather(*tasks, return_exceptions=True),
                timeout=90.0
            )
        except asyncio.TimeoutError:
            timeout_occurred = True
            logger.warning("Swarm execution timeout (90s)")

        final_answer = await self.lead_agent.synthesize_results(
            question=question,
            shared_context=shared_context,
            timeout_occurred=timeout_occurred
        )

        end_time = datetime.now()

        try:
            summary = SessionSummary.from_shared_context(
                session_id=session_id,
                question=question,
                shared_context=shared_context,
                final_answer=final_answer,
                start_time=start_time,
                end_time=end_time
            )
            self.session_manager.save_summary(summary)
        except Exception as e:
            logger.error(f"Failed to generate session summary: {e}")

        try:
            self.long_term_memory.add_session_summary(
                session_id=session_id,
                question=question,
                answer=final_answer,
                metadata={
                    "mode": "swarm",
                    "agents_count": len(shared_context.agent_contributions),
                    "total_time": (end_time - start_time).total_seconds(),
                    "timeout_occurred": timeout_occurred
                }
            )
        except Exception as e:
            logger.error(f"Failed to save Mem0: {e}")

        completed_agents = list(shared_context.agent_contributions.keys())
        result = {
            'answer': final_answer,
            'swarm_enabled': True,
            'session_id': session_id,
            'agents_involved': completed_agents,
            'subtasks_completed': len(shared_context.get_all_completed_subtasks()),
            'total_time': (end_time - start_time).total_seconds(),
            'swarm_metadata': shared_context.get_summary(),
            'timeout_occurred': timeout_occurred
        }

        result['suggestions'] = self._extract_suggestions(final_answer)

        if timeout_occurred and not completed_agents:
            result['disclaimer'] = "由于系统超时，未能提供完整分析。建议简化问题重试。"
        elif timeout_occurred:
            result['disclaimer'] = f"以上分析基于 {len(completed_agents)} 个 Agent 的部分结果，仅供参考。"
        else:
            result['disclaimer'] = "以上分析基于多个专业 Agent 的协作，数据仅供参考，具体以业务系统为准。"

        return result

    async def _worker_execute_assigned_tasks(self, worker, shared_context):
        try:
            assigned_tasks = shared_context.get_subtasks_for_agent(worker.agent_id)
            if not assigned_tasks:
                return

            tasks = []
            for subtask in assigned_tasks:
                logger.info(f"{worker.agent_id}: Starting {subtask.type}")
                shared_context.start_subtask(subtask.id)
                task = asyncio.create_task(
                    self._execute_single_subtask(worker, subtask, shared_context)
                )
                tasks.append(task)
            await asyncio.gather(*tasks, return_exceptions=True)
        except Exception as e:
            logger.error(f"{worker.agent_id}: Error: {e}")

    async def _execute_single_subtask(self, worker, subtask, shared_context):
        try:
            result = await worker.process_subtask(subtask)
            shared_context.complete_subtask(subtask.id, worker.agent_id, result)
            logger.info(f"{worker.agent_id}: Completed {subtask.type}")
        except Exception as e:
            logger.error(f"{worker.agent_id}: Error in {subtask.type}: {e}")

    def _extract_suggestions(self, final_answer: str) -> List[str]:
        suggestions = []
        final_response = final_answer
        if "【行动建议】" in final_response:
            start_idx = final_response.find("【行动建议】")
            end_idx = final_response.find("【", start_idx + 1) if "【" in final_response[start_idx + 1:] else len(final_response)
            suggestions_text = final_response[start_idx:end_idx]
            import re
            matches = re.findall(r'\d+\.\s*([^\n]+)', suggestions_text)
            suggestions = matches[:5]
        elif "【核心建议】" in final_answer:
            start_idx = final_answer.find("【核心建议】")
            end_idx = final_answer.find("【", start_idx + 1) if "【" in final_answer[start_idx + 1:] else len(final_answer)
            suggestions_text = final_answer[start_idx:end_idx]
            import re
            matches = re.findall(r'\d+\.\s*([^\n]+)', suggestions_text)
            suggestions = matches[:5]

        return suggestions or ["请根据分析结论制定下一步行动计划"]


async def process_with_swarm(
    question: str,
    context: Optional[Dict[str, Any]] = None,
    enable_swarm: bool = True,
    session_id: Optional[str] = None
) -> Dict[str, Any]:
    coordinator = SwarmCoordinator(enable_swarm=enable_swarm)
    return await coordinator.process(question, context, session_id=session_id)
