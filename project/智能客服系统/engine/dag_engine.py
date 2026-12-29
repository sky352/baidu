# -*- coding: utf-8 -*-
"""
SmartCS DAG 执行引擎
基于有向无环图的 Agent 调度：拓扑排序 → 并行执行无依赖节点 → 结果向下传递
替代简单的优先级分组调度，支持真正的依赖链和条件分支
"""
import asyncio
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Callable
from collections import defaultdict


@dataclass
class DAGNode:
    """DAG 中的一个节点（对应一个 Agent 任务）"""
    agent_name: str
    dependencies: List[str] = field(default_factory=list)  # 前置依赖的 agent_name
    condition: Optional[str] = None   # 条件表达式（如 "order_query.status == 'success'"）
    reason: str = ""
    expected_output: str = ""
    priority: int = 1
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DAGExecutionResult:
    """单个节点的执行结果"""
    agent_name: str
    status: str  # success / error / skipped
    data: Dict[str, Any] = field(default_factory=dict)
    duration_ms: float = 0
    skip_reason: str = ""


class DAGEngine:
    """
    DAG 执行引擎

    从 IntentionAgent 输出的 agent_schedule 构建 DAG，执行流程：
    1. 解析 schedule 为 DAGNode 列表
    2. 验证无环
    3. 拓扑排序，得到执行层级（同层并行）
    4. 逐层执行，前层结果传入后层
    5. 条件分支：某节点的 condition 不满足时跳过
    """

    def __init__(self):
        self.nodes: Dict[str, DAGNode] = {}
        self._execution_order: List[List[str]] = []  # 分层的执行序列

    def build_from_schedule(self, agent_schedule: List[Dict[str, Any]]):
        """
        从 IntentionAgent 的 agent_schedule 构建 DAG

        agent_schedule 格式:
        [
          {
            "agent_name": "order_query",
            "priority": 1,
            "depends_on": [],           # 新增：显式依赖
            "condition": null,           # 新增：执行条件
            "reason": "...",
            "expected_output": "..."
          },
          {
            "agent_name": "complaint_handling",
            "priority": 2,
            "depends_on": ["order_query", "user_profile"],
            "condition": "order_query.status == 'success'",
            "reason": "...",
            "expected_output": "..."
          }
        ]

        兼容模式：如果没有 depends_on 字段，则按 priority 推断依赖
        （低优先级依赖所有更高优先级的节点）
        """
        self.nodes.clear()

        # 先创建所有节点
        for task in agent_schedule:
            node = DAGNode(
                agent_name=task["agent_name"],
                dependencies=task.get("depends_on", []),
                condition=task.get("condition"),
                reason=task.get("reason", ""),
                expected_output=task.get("expected_output", ""),
                priority=task.get("priority", 1),
                metadata=task.get("metadata", {}),
            )
            self.nodes[node.agent_name] = node

        # 兼容模式：没有 depends_on 时，按 priority 推断
        has_explicit_deps = any(node.dependencies for node in self.nodes.values())
        if not has_explicit_deps:
            self._infer_dependencies_from_priority()

        # 拓扑排序
        self._execution_order = self._topological_sort()

    def _infer_dependencies_from_priority(self):
        """从优先级推断依赖关系：当前优先级的所有节点依赖上一优先级的所有节点"""
        by_priority = defaultdict(list)
        for node in self.nodes.values():
            by_priority[node.priority].append(node.agent_name)

        sorted_priorities = sorted(by_priority.keys())
        for i in range(1, len(sorted_priorities)):
            prev_agents = by_priority[sorted_priorities[i - 1]]
            curr_agents = by_priority[sorted_priorities[i]]
            for agent in curr_agents:
                self.nodes[agent].dependencies = list(prev_agents)

    def _topological_sort(self) -> List[List[str]]:
        """
        Kahn 算法拓扑排序，返回分层的执行序列
        每一层内的节点可以并行执行
        """
        in_degree = {name: 0 for name in self.nodes}
        for node in self.nodes.values():
            for dep in node.dependencies:
                if dep in self.nodes:
                    in_degree[node.agent_name] += 1

        # 初始层：入度为 0 的节点
        layers = []
        current_layer = [name for name, deg in in_degree.items() if deg == 0]

        while current_layer:
            layers.append(sorted(current_layer))  # 排序保证确定性
            next_layer = []
            for name in current_layer:
                for node in self.nodes.values():
                    if name in node.dependencies:
                        in_degree[node.agent_name] -= 1
                        if in_degree[node.agent_name] == 0:
                            next_layer.append(node.agent_name)
            current_layer = next_layer

        # 检查环
        processed = sum(len(layer) for layer in layers)
        if processed < len(self.nodes):
            unprocessed = [n for n in self.nodes if n not in {a for layer in layers for a in layer}]
            raise ValueError(f"DAG 存在环，无法完成拓扑排序。涉及节点: {unprocessed}")

        return layers

    def validate(self) -> Dict[str, Any]:
        """验证 DAG 的合法性"""
        issues = []

        # 检查依赖引用是否有效
        for node in self.nodes.values():
            for dep in node.dependencies:
                if dep not in self.nodes:
                    issues.append(f"节点 '{node.agent_name}' 依赖不存在的节点 '{dep}'")

        # 检查环
        try:
            self._topological_sort()
        except ValueError as e:
            issues.append(str(e))

        return {
            "valid": len(issues) == 0,
            "issues": issues,
            "total_nodes": len(self.nodes),
            "total_layers": len(self._execution_order),
            "execution_plan": self._execution_order,
        }

    def _evaluate_condition(self, condition: str, previous_results: Dict[str, DAGExecutionResult]) -> bool:
        """
        评估条件表达式
        支持格式:
          - "agent_name.status == 'success'"
          - "agent_name.data.field_name exists"
          - None (无条件 → True)
        """
        if not condition:
            return True

        try:
            # 解析 "agent_name.status == 'value'" 格式
            if "==" in condition:
                left, right = condition.split("==", 1)
                left = left.strip()
                right = right.strip().strip("'\"")

                parts = left.split(".")
                agent_name = parts[0]

                if agent_name not in previous_results:
                    return False

                result = previous_results[agent_name]
                if len(parts) == 2 and parts[1] == "status":
                    return result.status == right
                elif len(parts) >= 3 and parts[1] == "data":
                    value = result.data
                    for key in parts[2:]:
                        if isinstance(value, dict):
                            value = value.get(key)
                        else:
                            return False
                    return str(value) == right

            # 解析 "agent_name.data.field exists" 格式
            if condition.endswith("exists"):
                path = condition.replace("exists", "").strip()
                parts = path.split(".")
                agent_name = parts[0]

                if agent_name not in previous_results:
                    return False

                result = previous_results[agent_name]
                value = result.data
                for key in parts[1:]:
                    if key == "data" and parts.index(key) == 1:
                        continue  # skip redundant .data
                    if isinstance(value, dict):
                        value = value.get(key)
                    else:
                        return False
                return value is not None

        except Exception:
            pass

        # 解析失败时默认执行
        return True

    async def execute(
        self,
        agent_registry,
        context: Dict[str, Any],
        tracer=None,
    ) -> List[DAGExecutionResult]:
        """
        执行 DAG

        Args:
            agent_registry: LazyAgentRegistry，通过 agent_registry[name] 获取 agent
            context: 上下文信息（传给每个 agent 的 reply 方法）
            tracer: 可选的追踪器

        Returns:
            所有节点的执行结果列表
        """
        from agentscope.message import Msg
        import json

        all_results: Dict[str, DAGExecutionResult] = {}

        for layer_idx, layer in enumerate(self._execution_order):
            # 同层节点并行执行
            tasks = []
            for agent_name in layer:
                node = self.nodes[agent_name]

                # 条件判断
                if not self._evaluate_condition(node.condition, all_results):
                    all_results[agent_name] = DAGExecutionResult(
                        agent_name=agent_name,
                        status="skipped",
                        skip_reason=f"条件不满足: {node.condition}",
                    )
                    continue

                tasks.append(self._execute_single(
                    agent_name=agent_name,
                    node=node,
                    agent_registry=agent_registry,
                    context=context,
                    previous_results=all_results,
                    tracer=tracer,
                ))

            if tasks:
                layer_results = await asyncio.gather(*tasks, return_exceptions=True)
                for res in layer_results:
                    if isinstance(res, Exception):
                        # 异常转为错误结果
                        err_result = DAGExecutionResult(
                            agent_name="unknown",
                            status="error",
                            data={"error": str(res)},
                        )
                        all_results[err_result.agent_name] = err_result
                    elif isinstance(res, DAGExecutionResult):
                        all_results[res.agent_name] = res

        return list(all_results.values())

    async def _execute_single(
        self,
        agent_name: str,
        node: DAGNode,
        agent_registry,
        context: Dict[str, Any],
        previous_results: Dict[str, DAGExecutionResult],
        tracer=None,
    ) -> DAGExecutionResult:
        """执行单个 Agent 节点"""
        from agentscope.message import Msg
        import json

        start_time = time.time()

        # 启动 trace span
        trace_span = None
        if tracer:
            trace_span = tracer.start_span(agent_name)

        try:
            agent = agent_registry[agent_name]
            if agent is None:
                raise ValueError(f"Agent '{agent_name}' 未找到")

            # 构建 Agent 输入：上下文 + 前置结果
            prev_data = {}
            for dep_name in node.dependencies:
                if dep_name in previous_results and previous_results[dep_name].status == "success":
                    prev_data[dep_name] = previous_results[dep_name].data

            input_data = {
                "context": context,
                "reason": node.reason,
                "expected_output": node.expected_output,
                "previous_results": prev_data,
            }

            input_msg = Msg(
                name="orchestrator",
                content=json.dumps(input_data, ensure_ascii=False),
                role="assistant"
            )

            # 调用 Agent
            response = await agent.reply(input_msg)

            # 解析响应
            try:
                result_data = json.loads(response.content)
            except (json.JSONDecodeError, AttributeError):
                result_data = {"raw_response": str(response.content) if response else ""}

            duration = (time.time() - start_time) * 1000

            result = DAGExecutionResult(
                agent_name=agent_name,
                status=result_data.get("status", "success"),
                data=result_data,
                duration_ms=round(duration, 1),
            )

            if trace_span and tracer:
                tracer.end_span(trace_span, status=result.status,
                                output_size=len(json.dumps(result_data, ensure_ascii=False)))

            return result

        except Exception as e:
            duration = (time.time() - start_time) * 1000
            result = DAGExecutionResult(
                agent_name=agent_name,
                status="error",
                data={"error": str(e)},
                duration_ms=round(duration, 1),
            )

            if trace_span and tracer:
                tracer.end_span(trace_span, status="error", error=str(e))

            return result

    def get_execution_plan(self) -> str:
        """获取可视化的执行计划"""
        if not self._execution_order:
            return "（空 DAG）"

        lines = []
        for layer_idx, layer in enumerate(self._execution_order):
            nodes_info = []
            for name in layer:
                node = self.nodes[name]
                deps = f" ← [{', '.join(node.dependencies)}]" if node.dependencies else ""
                cond = f" (if {node.condition})" if node.condition else ""
                nodes_info.append(f"{name}{deps}{cond}")
            parallel_str = " ‖ ".join(nodes_info)
            lines.append(f"  Layer {layer_idx + 1}: {parallel_str}")

        return "\n".join(lines)
