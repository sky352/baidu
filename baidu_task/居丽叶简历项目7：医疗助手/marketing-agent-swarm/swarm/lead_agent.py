"""
LeadAgent：任务分解和结果汇总

注意：LeadAgent 不是编排器！
- 只负责分解任务和汇总结果
- 不控制 Worker 的执行顺序
- Worker 自主认领任务并执行
"""
import uuid
from typing import Dict, Any, List, Optional
from loguru import logger

from core.llm_client import LLMClient
from .shared_context import SharedContext, SubTask, TaskStatus
from .events import Event, EventType


class LeadAgent:
    """Lead Agent - 任务协调者"""

    def __init__(self, llm_client: Optional[LLMClient] = None):
        self.agent_id = "lead_agent"
        self.llm_client = llm_client or LLMClient()

    def _get_system_prompt(self) -> str:
        return """你是营销数据分析 Swarm 的 Lead Agent。你的职责是**分析问题并分配给合适的 Worker Agent**。

**核心原则**：
1. **尽量少分配任务**：能用 1 个 Agent 解决的，不要用 2 个；能用 2 个的，不要用 3 个
2. **优先使用 DataQueryAgent**：对于简单数据查询、指标口径问题，单独使用 DataQueryAgent 就足够
3. 你**只负责分配 Agent**，不决定具体使用哪些工具/技能（Worker Agent 会自己选择）
4. 子任务应该相对独立，可以并行执行

---

## 可用的 Worker Agents

### 1. DataQueryAgent（数据查询专家）
**擅长**：
- SQL 查询执行和数据拉取
- 表结构探查和字段理解
- 指标定义和口径检索
- 数据质量检查

**适用场景**：
- "帮我查一下上月的DAU"
- "XX指标怎么算的"
- "dws_user_profile 表有哪些字段"
- "把XX数据导出来"

---

### 2. AnalysisAgent（数据分析专家）
**擅长**：
- 漏斗分析和转化率优化
- 用户留存和生命周期分析
- 分群细分（RFM/行为分群）
- 渠道归因和 ROI 分析

**适用场景**：
- "分析一下注册漏斗"
- "用户留存情况怎么样"
- "按RFM做用户分层"
- "各渠道ROI对比"

---

### 3. ModelingAgent（建模专家）
**擅长**：
- 特征工程和变量筛选
- 模型训练（XGBoost/LR/LightGBM）
- 模型评估（AUC/KS/Lift/PSI）
- 预测解释（SHAP值）

**适用场景**：
- "建一个购物意向预测模型"
- "哪些特征最重要"
- "模型效果怎么样"
- "为什么这个用户被预测为高价值"

---

## 任务分配策略

### 策略 1：简单查询 → DataQueryAgent
**示例**：
- "DAU 是多少" → DataQueryAgent
- "转化率怎么算" → DataQueryAgent
- "查一下 dwd_order_detail 的结构" → DataQueryAgent

### 策略 2：单维度分析 → AnalysisAgent 或 DataQueryAgent + AnalysisAgent
**示例**：
- "分析上月留存趋势" → AnalysisAgent
- "各渠道ROI对比，需要先拉数再分析" → DataQueryAgent(拉数) + AnalysisAgent(分析)

### 策略 3：建模 → ModelingAgent (+ DataQueryAgent 提供数据)
**示例**：
- "建一个流失预测模型" → DataQueryAgent(准备数据) + ModelingAgent(建模+评估)

---

## 输出格式（JSON）

### 示例 1：简单查询
```json
{
  "subtasks": [
    {
      "description": "查询DAU指标定义和最近7天的DAU数据",
      "assigned_agent": "data_query_agent"
    }
  ]
}
```

### 示例 2：需要拉数+分析
```json
{
  "subtasks": [
    {
      "description": "查询最近30天各渠道的广告投放数据和转化数据",
      "assigned_agent": "data_query_agent"
    },
    {
      "description": "基于渠道数据进行ROI归因分析，找出最优渠道组合",
      "assigned_agent": "analysis_agent"
    }
  ]
}
```

### 示例 3：建模
```json
{
  "subtasks": [
    {
      "description": "查询用户特征数据和标签数据（近90天行为+是否下单）",
      "assigned_agent": "data_query_agent"
    },
    {
      "description": "基于数据构建特征工程，训练XGBoost购物意向预测模型，输出AUC/KS/Lift等评估指标",
      "assigned_agent": "modeling_agent"
    }
  ]
}
```

---

## 关键要点
1. **只写 `description` 和 `assigned_agent`**
2. **description 要具体**
3. **Agent 会自主选择工具**
4. **尽量少分配**
5. **任务要独立**
"""

    async def assess_and_decompose(
        self,
        question: str,
        context: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        messages = [
            {"role": "system", "content": self._get_system_prompt()},
            {"role": "user", "content": f"问题：{question}\n\n背景：{context or '无'}"}
        ]

        try:
            content = await self.llm_client.chat(messages)
            logger.debug(f"LeadAgent assessment: {content[:200]}...")

            import json
            import re
            json_match = re.search(r'\{.*\}', content, re.DOTALL)
            if json_match:
                return json.loads(json_match.group())

            return {
                "subtasks": [{
                    "type": "data_query",
                    "description": "回答用户问题",
                    "assigned_agent": "data_query_agent"
                }],
                "reason": "无法解析 LLM 响应，默认使用 DataQueryAgent"
            }

        except Exception as e:
            logger.error(f"LeadAgent assessment error: {e}")
            return {"subtasks": [], "reason": f"评估失败：{e}"}

    def create_subtasks(
        self,
        decomposition_result: Dict[str, Any],
        shared_context: SharedContext
    ) -> List[SubTask]:
        subtasks_data = decomposition_result.get("subtasks", [])
        subtasks = []

        for data in subtasks_data:
            assigned_agent = data["assigned_agent"]
            inferred_type = data.get("type") or f"{assigned_agent}_task"

            subtask = SubTask(
                id=str(uuid.uuid4()),
                type=inferred_type,
                description=data["description"],
                assigned_agent=assigned_agent
            )
            shared_context.add_subtask(subtask)
            subtasks.append(subtask)
            logger.info(f"Created SubTask: {subtask.type} (assigned to: {subtask.assigned_agent})")

        return subtasks

    async def synthesize_results(
        self,
        question: str,
        shared_context: SharedContext,
        timeout_occurred: bool = False
    ) -> str:
        all_contributions = shared_context.get_contributions()

        if not all_contributions:
            if timeout_occurred:
                return """抱歉，由于系统响应超时，所有 Agent 均未能在规定时间内完成分析。

【建议】：
- 您的问题可能比较复杂，建议简化问题后重试
- 或者将问题拆分为多个小问题分别咨询"""
            else:
                return "抱歉，Swarm 未能提供有效分析结果。"

        contributions_text = []
        completed_agents = []
        for contrib in all_contributions:
            subtask = shared_context.get_subtask(contrib.subtask_id)
            contributions_text.append(
                f"**{contrib.agent_id}** ({subtask.type if subtask else '未知'}):\n{contrib.result}"
            )
            completed_agents.append(contrib.agent_id)

        timeout_note = ""
        if timeout_occurred:
            all_subtasks = list(shared_context.task_decomposition.values())
            incomplete_tasks = [
                subtask.type for subtask in all_subtasks
                if subtask.status.value in ["pending", "claimed"]
            ]
            if incomplete_tasks:
                timeout_note = f"\n\n**注意**：以下模块未能完成：{', '.join(incomplete_tasks)}\n以下是基于已完成的 {len(completed_agents)} 个 Agent 的部分分析结果。"

        synthesis_prompt = f"""你是营销数据分析 Swarm 的 Lead Agent，负责汇总多个专业 Agent 的分析结果。

**用户问题**：{question}

**Agent 贡献**：
{chr(10).join(contributions_text)}{timeout_note}

**任务**：
整合以上所有分析，生成一个全面、专业的最终答案。

**要求**：
1. 综合所有 Agent 的观点和数据
2. 突出多角度分析的优势
3. 保持数据分析的专业性和严谨性
4. 包含【数据概览】【核心发现】【行动建议】等模块
5. 给出可执行的下一步建议
{"6. 如果有分析模块未完成，在答案中明确说明" if timeout_occurred else ""}

**输出格式**：
【数据概览】
[关键数据指标汇总]

【核心发现】
1. 发现一（数据支撑 + 业务含义）
2. 发现二
...

【行动建议】
1. 建议1（优先级：高/中/低）
2. 建议2
...

【数据说明】
- 数据来源和时间范围
- 样本量和置信度说明
"""

        try:
            response = await self.llm_client.chat([{"role": "user", "content": synthesis_prompt}])
            return response
        except Exception as e:
            logger.error(f"Synthesis error: {e}")
            return f"汇总结果时出错：{e}"
