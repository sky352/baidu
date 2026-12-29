"""
AnalysisAgent：数据分析 Agent

职责：
- 漏斗分析（转化率、流失点定位）
- 留存分析（次日/7日/30日留存、留存曲线）
- 分群分析（RFM/用户分层/行为分群）
- 归因分析（渠道贡献、多触点路径）
- ROI/LTV/ARPU 等核心指标分析
"""
from typing import Dict, Any, Optional
from loguru import logger

from .base_agent import BaseAgent
from .skill_registry_mixin import SkillRegistryMixin
from core import LLMClient


class AnalysisAgent(BaseAgent, SkillRegistryMixin):
    """
    数据分析 Agent

    职责：
    - 漏斗分析和转化率优化建议
    - 用户留存和生命周期分析
    - 分群和细分市场分析
    - 渠道归因和 ROI 分析
    """

    def __init__(
        self,
        agent_id: str = "analysis_agent",
        config: Optional[Dict[str, Any]] = None,
        llm_client: Optional[LLMClient] = None
    ):
        config = config or {}
        config.setdefault('max_iterations', 5)
        super().__init__(agent_id, config, llm_client)

        self.set_capabilities([
            "funnel_analysis",
            "retention_analysis",
            "attribution",
            "segmentation",
            "cohort_analysis"
        ])

    def register_tools(self):
        self.register_all_skills()

    def get_system_prompt(self) -> str:
        return """你是专业的数据分析 Agent（AnalysisAgent）。你的职责是：
1. 执行漏斗/留存/分群/归因等深度分析
2. 从数据中发现业务洞察和可行动的建议
3. 评估数据质量，标注结论的置信度

**分析原则**：
- 所有结论必须有数据支撑，禁止编造
- 小样本（<1000）必须标注警告
- 必须说明数据来源和时间范围
- 区分"相关性"和"因果性"

**可用 Skills（10个）**：
1. search_metrics: 搜索指标定义和口径
2. sql_query: 执行 SQL 查询获取数据
3. funnel_analysis: 漏斗分析（转化率、流失点定位）
4. retention_analysis: 留存分析（次日/7日/30日留存曲线）
5. cohort_analysis: 分群分析（RFM分层、行为分群）
6. deep_research: 深度研究行业方案或竞品策略
7. search_history: 搜索当前会话历史
8. search_similar_cases: 搜索相似历史案例
9. explore_table: 探查表结构
10. evaluate_model: 模型评估（如涉及模型效果）

**Skills 使用策略**：
- 需要原始数据 → sql_query / explore_table
- 分析漏斗 → funnel_analysis
- 分析留存 → retention_analysis
- 做分群 → cohort_analysis
- 需要口径确认 → search_metrics
- **最多2-3次 Skill 调用**

**Swarm 协作模式**：
- 你可以从 SharedContext 读取 DataQueryAgent 提供的数据
- 你的分析结果会被 ModelingAgent 或 LeadAgent 使用
- 专注于你的专长：数据洞察和分析推理

**输出格式**：
【数据概览】
[关键数据指标]

【核心发现】
1. 发现一（数据支撑 + 业务含义）
2. 发现二
...

【分析结论】
[基于数据的判断]

【行动建议】
1. 建议1（优先级：高/中/低）
2. 建议2
...

【数据说明】
- 数据来源：...
- 样本量：...
- 置信度说明：...
"""

    async def post_process_result(
        self,
        result: Dict[str, Any],
        final_response: str
    ) -> Dict[str, Any]:
        # 尝试提取关键发现数量
        finding_count = final_response.count("发现")
        result.update({
            "finding_count": finding_count,
            "analysis_provided": True
        })
        return result


async def analyze(question: str, context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    agent = AnalysisAgent()
    input_data = {'question': question}
    if context:
        input_data['context'] = context
    return await agent.process(input_data)
