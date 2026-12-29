# -*- coding: utf-8 -*-
"""
协调器智能体 OrchestrationAgent — 增强版
新增：DAG 执行引擎 / 分布式追踪 / Agent 输出校验 / 工单自动创建 / 情绪感知路由

执行模式：
- 使用 DAG 拓扑排序代替简单优先级分组
- 同层节点并行执行（asyncio.gather）
- 支持条件分支和依赖链
- 每次请求生成完整 Trace
"""
from agentscope.agent import AgentBase
from agentscope.message import Msg
from typing import Optional, Union, List, Dict, Any
import json
import logging
import asyncio
import time

logger = logging.getLogger(__name__)


class OrchestrationAgent(AgentBase):
    """协调器智能体 - DAG 调度 + 追踪 + 校验 + 工单"""

    def __init__(
        self,
        name: str = "OrchestrationAgent",
        agent_registry: Dict[str, AgentBase] = None,
        memory_manager=None,
        tracer=None,
        output_validator=None,
        ticket_db=None,
        order_db=None,
        **kwargs
    ):
        super().__init__()
        self.name = name
        self.agent_registry = agent_registry or {}
        self.memory_manager = memory_manager
        self.tracer = tracer
        self.output_validator = output_validator
        self.ticket_db = ticket_db
        self.order_db = order_db

    def register_agent(self, agent_name: str, agent: AgentBase):
        """注册子智能体"""
        self.agent_registry[agent_name] = agent
        logger.info(f"Registered agent: {agent_name}")

    def unregister_agent(self, agent_name: str):
        """注销子智能体"""
        if agent_name in self.agent_registry:
            del self.agent_registry[agent_name]
            logger.info(f"Unregistered agent: {agent_name}")

    async def reply(self, x: Optional[Union[Msg, List[Msg]]] = None) -> Msg:
        """
        协调执行流程 — 增强版

        1. 解析 IntentionAgent 输出（含 DAG depends_on + 情绪信息）
        2. 构建 DAG 执行图
        3. 按拓扑层级并行执行，带追踪和输出校验
        4. 投诉自动创建工单
        5. 更新记忆
        """
        if x is None:
            return Msg(name=self.name, content=json.dumps({"error": "No input provided"}), role="assistant")

        # 解析输入
        if isinstance(x, list):
            intention_output = x[-1].content if x else "{}"
        elif isinstance(x, Msg):
            intention_output = x.content
        else:
            intention_output = "{}"

        try:
            intention_data = json.loads(intention_output) if isinstance(intention_output, str) else intention_output
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse intention output: {e}")
            return Msg(name=self.name, content=json.dumps({"error": "Invalid intention format"}), role="assistant")

        # 获取调度计划
        agent_schedule = intention_data.get("agent_schedule", [])
        if not agent_schedule:
            return Msg(name=self.name, content=json.dumps({"status": "no_agents", "message": "没有需要调度的智能体"}), role="assistant")

        # 准备上下文
        context = self._prepare_context(intention_data)

        # 获取情绪信息
        emotion_meta = intention_data.get("_emotion_meta", {})
        emotion_info = intention_data.get("emotion", {})

        # ===== 启动 Trace =====
        trace = None
        if self.tracer:
            query = intention_data.get("rewritten_query", "")
            trace = self.tracer.start_trace(user_query=query)

        # ===== DAG 执行 =====
        try:
            from engine.dag_engine import DAGEngine
            dag = DAGEngine()
            dag.build_from_schedule(agent_schedule)

            validation = dag.validate()
            if not validation["valid"]:
                logger.warning(f"DAG validation issues: {validation['issues']}")

            # 使用 DAG 引擎执行
            dag_results = await self._execute_with_dag(dag, context, trace, emotion_meta)

        except Exception as e:
            logger.warning(f"DAG execution failed, falling back to priority mode: {e}")
            # 回退到传统优先级模式
            dag_results = await self._execute_priority_fallback(agent_schedule, context, trace)

        # ===== 结束 Trace =====
        if self.tracer and trace:
            self.tracer.end_trace(trace)

        # 聚合结果
        final_result = self._aggregate_results(dag_results, intention_data)

        # 注入追踪信息
        if trace:
            final_result["trace_id"] = trace.trace_id
            final_result["total_duration_ms"] = trace.total_duration_ms

        # 注入情绪信息
        if emotion_info:
            final_result["emotion"] = emotion_info
            final_result["emotion_display"] = emotion_meta.get("display", "")

        # ===== 工单创建 =====
        self._auto_create_ticket(intention_data, dag_results, emotion_meta)

        # ===== 更新记忆 =====
        if self.memory_manager:
            self._update_memory(intention_data, dag_results)

        return Msg(name=self.name, content=json.dumps(final_result, ensure_ascii=False), role="assistant")

    def _prepare_context(self, intention_data: Dict[str, Any]) -> Dict[str, Any]:
        """准备上下文信息"""
        context = {
            "reasoning": intention_data.get("reasoning", ""),
            "intents": intention_data.get("intents", []),
            "key_entities": intention_data.get("key_entities", {}),
            "rewritten_query": intention_data.get("rewritten_query", ""),
        }

        if self.memory_manager:
            recent_context = self.memory_manager.short_term.get_recent_context(3)
            context["recent_dialogue"] = recent_context
            preferences = self.memory_manager.long_term.get_preference()
            context["user_preferences"] = preferences
            # 注入会员等级
            member_level = self.memory_manager.long_term.get_member_level()
            context["member_level"] = member_level
            benefits = self.memory_manager.long_term.get_tier_benefits()
            context["tier_benefits"] = benefits

        return context

    async def _execute_with_dag(
        self,
        dag,
        context: Dict[str, Any],
        trace,
        emotion_meta: Dict,
    ) -> List[Dict]:
        """使用 DAG 引擎执行，带追踪和输出校验"""
        from engine.dag_engine import DAGExecutionResult

        execution_order = dag._execution_order
        all_results = {}
        output_list = []

        for layer_idx, layer in enumerate(execution_order):
            tasks = []
            for agent_name in layer:
                node = dag.nodes[agent_name]

                # 条件检查
                if not dag._evaluate_condition(node.condition, all_results):
                    skip_result = DAGExecutionResult(
                        agent_name=agent_name, status="skipped",
                        skip_reason=f"条件不满足: {node.condition}"
                    )
                    all_results[agent_name] = skip_result
                    output_list.append({
                        "agent_name": agent_name,
                        "priority": node.priority,
                        "result": {"status": "skipped", "data": {}, "skip_reason": skip_result.skip_reason}
                    })
                    continue

                tasks.append((agent_name, node))

            if not tasks:
                continue

            # 并行执行同层节点
            coroutines = []
            for agent_name, node in tasks:
                prev_data = {}
                for dep in node.dependencies:
                    if dep in all_results and all_results[dep].status == "success":
                        prev_data[dep] = all_results[dep].data

                coroutines.append(self._execute_single_agent(
                    agent_name=agent_name,
                    context=context,
                    reason=node.reason,
                    expected_output=node.expected_output,
                    previous_results=prev_data,
                    trace=trace,
                    emotion_meta=emotion_meta,
                ))

            exec_results = await asyncio.gather(*coroutines, return_exceptions=True)

            for (agent_name, node), exec_result in zip(tasks, exec_results):
                if isinstance(exec_result, Exception):
                    result_dict = {"status": "error", "agent_name": agent_name, "data": {"error": str(exec_result)}}
                    dag_res = DAGExecutionResult(agent_name=agent_name, status="error", data={"error": str(exec_result)})
                else:
                    result_dict = exec_result
                    dag_res = DAGExecutionResult(
                        agent_name=agent_name,
                        status=exec_result.get("result", {}).get("status", "success"),
                        data=exec_result.get("result", {}).get("data", {}),
                    )

                all_results[agent_name] = dag_res
                output_list.append(result_dict)

        return output_list

    async def _execute_single_agent(
        self,
        agent_name: str,
        context: Dict[str, Any],
        reason: str,
        expected_output: str,
        previous_results: Dict,
        trace=None,
        emotion_meta: Dict = None,
    ) -> Dict:
        """执行单个 Agent，带 trace span 和输出校验"""
        start_time = time.time()

        # 启动 trace span
        span = None
        if self.tracer and trace:
            span = self.tracer.start_span(agent_name)

        try:
            if agent_name not in self.agent_registry:
                raise ValueError(f"Agent '{agent_name}' 未注册")

            agent = self.agent_registry[agent_name]

            input_data = {
                "context": context,
                "reason": reason,
                "expected_output": expected_output,
                "previous_results": previous_results,
            }

            input_msg = Msg(
                name="Orchestrator",
                content=json.dumps(input_data, ensure_ascii=False),
                role="user"
            )

            response = await agent.reply(input_msg)

            # 解析响应
            if isinstance(response.content, str):
                try:
                    result_data = json.loads(response.content)
                except json.JSONDecodeError:
                    result_data = {"output": response.content}
            else:
                result_data = response.content

            # ===== 输出质量校验 =====
            validation_info = None
            if self.output_validator:
                validation = self.output_validator.validate(agent_name, result_data)
                validation_info = {
                    "quality_score": validation.quality_score,
                    "valid": validation.valid,
                    "issues": validation.issues,
                }

                if validation.needs_retry:
                    logger.warning(f"[Validator] {agent_name} quality low ({validation.quality_score:.0%}), retrying...")
                    # 重试一次
                    response2 = await agent.reply(input_msg)
                    try:
                        result_data2 = json.loads(response2.content)
                    except (json.JSONDecodeError, AttributeError):
                        result_data2 = {"output": str(response2.content)}

                    validation2 = self.output_validator.validate(agent_name, result_data2)
                    if validation2.quality_score > validation.quality_score:
                        result_data = result_data2
                        validation_info = {
                            "quality_score": validation2.quality_score,
                            "valid": validation2.valid,
                            "issues": validation2.issues,
                            "retried": True,
                        }

            duration_ms = (time.time() - start_time) * 1000

            if span and self.tracer:
                output_str = json.dumps(result_data, ensure_ascii=False)
                self.tracer.end_span(span, status="success", output_size=len(output_str))

            result = {
                "agent_name": agent_name,
                "priority": 0,
                "result": {
                    "status": result_data.get("status", "success") if isinstance(result_data, dict) else "success",
                    "agent_name": agent_name,
                    "data": result_data,
                    "duration_ms": round(duration_ms, 1),
                }
            }
            if validation_info:
                result["result"]["validation"] = validation_info

            return result

        except Exception as e:
            duration_ms = (time.time() - start_time) * 1000
            logger.error(f"Agent execution failed: {agent_name}, error: {e}")

            if span and self.tracer:
                self.tracer.end_span(span, status="error", error=str(e))

            return {
                "agent_name": agent_name,
                "priority": 0,
                "result": {
                    "status": "error",
                    "agent_name": agent_name,
                    "data": {"error": str(e)},
                    "duration_ms": round(duration_ms, 1),
                }
            }

    async def _execute_priority_fallback(
        self,
        agent_schedule: List[Dict],
        context: Dict[str, Any],
        trace=None,
    ) -> List[Dict]:
        """传统优先级分组回退模式"""
        sorted_schedule = sorted(agent_schedule, key=lambda x: x.get("priority", 999))
        results = []
        current_priority = None
        parallel_tasks = []

        for task in sorted_schedule:
            priority = task.get("priority", 0)
            if current_priority is not None and priority != current_priority:
                if parallel_tasks:
                    batch_results = await self._execute_parallel_batch(parallel_tasks, context, results, trace)
                    results.extend(batch_results)
                    parallel_tasks = []
            current_priority = priority
            parallel_tasks.append(task)

        if parallel_tasks:
            batch_results = await self._execute_parallel_batch(parallel_tasks, context, results, trace)
            results.extend(batch_results)

        return results

    async def _execute_parallel_batch(
        self,
        tasks: List[Dict],
        context: Dict[str, Any],
        previous_results: List[Dict],
        trace=None,
    ) -> List[Dict]:
        """并行执行一批任务（回退模式用）"""
        prev_data = {}
        for r in previous_results:
            name = r.get("agent_name", "")
            if r.get("result", {}).get("status") == "success":
                prev_data[name] = r.get("result", {}).get("data", {})

        coroutines = [
            self._execute_single_agent(
                agent_name=t["agent_name"],
                context=context,
                reason=t.get("reason", ""),
                expected_output=t.get("expected_output", ""),
                previous_results=prev_data,
                trace=trace,
            )
            for t in tasks
        ]

        exec_results = await asyncio.gather(*coroutines, return_exceptions=True)
        results = []
        for task, res in zip(tasks, exec_results):
            if isinstance(res, Exception):
                results.append({
                    "agent_name": task["agent_name"],
                    "priority": task.get("priority", 0),
                    "result": {"status": "error", "data": {"error": str(res)}}
                })
            else:
                res["priority"] = task.get("priority", 0)
                results.append(res)
        return results

    def _aggregate_results(self, results: List[Dict], intention_data: Dict[str, Any]) -> Dict[str, Any]:
        """聚合多个智能体的结果"""
        aggregated = {
            "status": "completed",
            "intention": {
                "intents": intention_data.get("intents", []),
                "key_entities": intention_data.get("key_entities", {})
            },
            "agents_executed": len(results),
            "results": []
        }

        for result in results:
            r = result.get("result", {})
            entry = {
                "agent_name": result.get("agent_name", r.get("agent_name", "")),
                "priority": result.get("priority", 0),
                "status": r.get("status", "unknown"),
                "data": r.get("data", {}),
            }
            if "duration_ms" in r:
                entry["duration_ms"] = r["duration_ms"]
            if "validation" in r:
                entry["validation"] = r["validation"]
            aggregated["results"].append(entry)

        errors = [r for r in results if r.get("result", {}).get("status") == "error"]
        if errors:
            aggregated["status"] = "partial_failure"
            aggregated["errors"] = len(errors)

        return aggregated

    def _auto_create_ticket(self, intention_data: Dict, results: List[Dict], emotion_meta: Dict):
        """投诉类自动创建工单"""
        if not self.ticket_db:
            return

        intents = intention_data.get("intents", [])
        complaint_intents = [i for i in intents if i.get("type") == "complaint_handling"]
        if not complaint_intents:
            return

        # 查找投诉结果
        for result in results:
            if result.get("agent_name") != "complaint_handling":
                continue
            r = result.get("result", {})
            if r.get("status") != "success":
                continue

            data = r.get("data", {})
            complaint_type = data.get("complaint_type", "general")
            priority = data.get("priority", "normal")
            summary = data.get("summary", "用户投诉")
            solution = data.get("solution", "")
            entities = intention_data.get("key_entities", {})
            order_id = entities.get("order_id")

            # 情绪提升优先级
            emotion_boost = emotion_meta.get("priority_boost", 0)
            if emotion_boost >= 2 and priority not in ("urgent",):
                priority = "urgent"
            elif emotion_boost >= 1 and priority == "normal":
                priority = "high"

            # 会员等级提升优先级
            if self.memory_manager:
                tier_benefits = self.memory_manager.long_term.get_tier_benefits()
                tier_boost = tier_benefits.get("priority_boost", 0)
                if tier_boost >= 2 and priority not in ("urgent",):
                    priority = "urgent"
                elif tier_boost >= 1 and priority in ("normal", "low"):
                    priority = "high"

            user_id = self.memory_manager.user_id if self.memory_manager else "unknown"

            ticket = self.ticket_db.create_ticket(
                user_id=user_id,
                category="complaint",
                title=summary[:50],
                description=f"投诉类型: {complaint_type}\n{summary}",
                priority=priority,
                order_id=order_id,
            )

            if solution and ticket:
                self.ticket_db.resolve_ticket(ticket["ticket_id"], solution)

            logger.info(f"Auto-created ticket: {ticket['ticket_id']} for complaint ({priority})")

            # 把工单号注入结果
            data["ticket_id"] = ticket["ticket_id"]
            data["ticket_priority"] = priority

    def _update_memory(self, intention_data: Dict[str, Any], results: List[Dict]):
        """更新记忆系统"""
        if not self.memory_manager:
            return

        for result in results:
            agent_name = result.get("agent_name", "")
            r = result.get("result", {})
            data = r.get("data", {})

            if not isinstance(data, dict):
                continue

            # 用户画像/偏好更新
            if agent_name == "user_profile":
                preferences_data = data.get("preferences", {})

                if isinstance(preferences_data, list):
                    for pref_item in preferences_data:
                        if not isinstance(pref_item, dict):
                            continue
                        pref_type = pref_item.get("type")
                        pref_value = pref_item.get("value")
                        pref_action = pref_item.get("action", "replace")

                        if not pref_type or not pref_value:
                            continue

                        if pref_action == "append":
                            current_prefs = self.memory_manager.long_term.get_preference()
                            existing_value = current_prefs.get(pref_type)
                            if isinstance(existing_value, list):
                                if pref_value not in existing_value:
                                    existing_value.append(pref_value)
                                self.memory_manager.long_term.save_preference(pref_type, existing_value)
                            else:
                                new_list = [existing_value, pref_value] if existing_value else [pref_value]
                                self.memory_manager.long_term.save_preference(pref_type, new_list)
                        else:
                            self.memory_manager.long_term.save_preference(pref_type, pref_value)

                elif isinstance(preferences_data, dict):
                    for pref_type, value in preferences_data.items():
                        if value and pref_type not in ("has_preferences", "error"):
                            self.memory_manager.long_term.save_preference(pref_type, value)

            if agent_name == "paper_search":
                query = data.get("query", "")
                papers = data.get("papers", [])
                top_paper = papers[0] if papers else {}
                if query or top_paper:
                    self.memory_manager.long_term.save_interaction({
                        "category": "paper_search",
                        "paper_id": top_paper.get("paper_id", ""),
                        "title": top_paper.get("title", ""),
                        "authors": ", ".join(top_paper.get("authors", [])[:3]),
                        "venue": top_paper.get("venue", ""),
                        "summary": data.get("summary", f"论文检索: {query}"),
                    })

            if agent_name == "paper_summary":
                if data.get("paper_id") or data.get("title"):
                    self.memory_manager.long_term.save_interaction({
                        "category": "paper_summary",
                        "paper_id": data.get("paper_id", ""),
                        "title": data.get("title", ""),
                        "summary": data.get("summary", data.get("answer", "")[:120]),
                    })

            if agent_name == "paper_qa":
                if data.get("paper_id") or data.get("title"):
                    self.memory_manager.long_term.save_interaction({
                        "category": "paper_qa",
                        "paper_id": data.get("paper_id", ""),
                        "title": data.get("title", ""),
                        "question": data.get("question", ""),
                        "summary": data.get("summary", data.get("answer", "")[:120]),
                    })

            if agent_name == "paper_implementation":
                if data.get("paper_id") or data.get("title"):
                    self.memory_manager.long_term.save_interaction({
                        "category": "paper_implementation",
                        "paper_id": data.get("paper_id", ""),
                        "title": data.get("title", ""),
                        "summary": data.get("summary", data.get("answer", "")[:120]),
                    })

            if agent_name == "paper_download":
                if data.get("task_id") or data.get("paper_id"):
                    self.memory_manager.long_term.save_interaction({
                        "category": "download_task",
                        "paper_id": data.get("paper_id", ""),
                        "title": data.get("title", ""),
                        "task_id": data.get("task_id", ""),
                        "summary": data.get("summary", f"下载任务: {data.get('title', '')}"),
                    })

            if agent_name == "citation_export":
                if data.get("paper_id") or data.get("title"):
                    self.memory_manager.long_term.save_interaction({
                        "category": "citation_export",
                        "paper_id": data.get("paper_id", ""),
                        "title": data.get("title", ""),
                        "citation_format": ",".join(sorted(data.get("citations", {}).keys())),
                        "summary": data.get("summary", f"引用导出: {data.get('title', '')}"),
                    })

            if agent_name == "library_manager":
                saved_papers = data.get("saved_papers", [])
                if saved_papers:
                    paper = saved_papers[0]
                    self.memory_manager.long_term.save_interaction({
                        "category": "library",
                        "paper_id": paper.get("paper_id", ""),
                        "title": paper.get("title", ""),
                        "summary": data.get("summary", data.get("answer", "")),
                    })
                elif data.get("action") == "list":
                    self.memory_manager.long_term.save_interaction({
                        "category": "library",
                        "summary": data.get("summary", "查看文库"),
                    })

            # 投诉处理 → 保存互动记录
            if agent_name == "complaint_handling":
                complaint_type = data.get("complaint_type", "")
                summary = data.get("summary", f"投诉类型: {complaint_type}")
                if complaint_type or summary:
                    self.memory_manager.long_term.save_interaction({
                        "category": "complaint",
                        "complaint_type": complaint_type,
                        "priority": data.get("priority", ""),
                        "solution": data.get("solution", ""),
                        "summary": summary,
                        "ticket_id": data.get("ticket_id", ""),
                    })

            # 订单查询 → 保存互动记录
            if agent_name == "order_query":
                order_id = data.get("order_id", "")
                summary = data.get("summary", f"订单查询: {order_id}")
                if order_id or summary:
                    self.memory_manager.long_term.save_interaction({
                        "category": "order",
                        "order_id": order_id,
                        "order_status": data.get("order_status", ""),
                        "summary": summary,
                    })

            # 反馈收集 → 保存互动记录
            if agent_name == "feedback_collection":
                feedback_type = data.get("feedback_type", "")
                summary = data.get("summary", f"反馈: {feedback_type}")
                if feedback_type or summary:
                    self.memory_manager.long_term.save_interaction({
                        "category": "feedback",
                        "feedback_type": feedback_type,
                        "sentiment": data.get("sentiment", ""),
                        "satisfaction": data.get("satisfaction", ""),
                        "summary": summary,
                    })

        logger.info("Memory updated after orchestration")
