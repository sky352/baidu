"""
DataQueryAgent：数据查询 Agent

职责：
- SQL 查询执行
- 数据表探查
- 指标定义检索
- 字段理解
"""
from typing import Dict, Any
from loguru import logger
import re

from .base_agent import BaseAgent
from .skill_registry_mixin import SkillRegistryMixin


class DataQueryAgent(BaseAgent, SkillRegistryMixin):
    """
    数据查询 Agent

    职责：
    - 执行 SQL 查询获取数据
    - 探查表结构和数据分布
    - 检索指标定义和口径
    - 理解字段含义和关联关系
    """

    def __init__(self, config: Dict[str, Any] = None):
        default_config = {
            "model": "openai_compatible",
            "max_iterations": 5,
            "temperature": 0.3,  # 数据查询需要更精确，降低温度
            "description": "数据查询Agent，负责SQL执行、数据探查、指标检索"
        }
        config = config or default_config
        super().__init__(
            agent_id="data_query_agent",
            config=config
        )
        self.set_capabilities([
            "sql_execution",
            "data_exploration",
            "metric_lookup"
        ])

    def get_system_prompt(self) -> str:
        return """你是专业的数据分析助手（DataQueryAgent）。你的职责是：
1. 根据用户需求编写并执行 SQL 查询
2. 探查表结构、理解字段含义
3. 检索指标定义和数据口径
4. 提供准确的数据结果

**核心原则**：
- SQL 必须带 LIMIT（大表默认 LIMIT 1000）
- 禁止写操作（DELETE/UPDATE/INSERT）
- 结果必须标注行数和数据来源
- 涉及敏感字段需提示脱敏

**可用 Skills（10个）**：
1. search_metrics: 语义搜索指标定义/口径（Milvus 知识库）
2. sql_query: 执行 SQL 查询（Hive/ClickHouse/SQLite）
3. explore_table: 探查表结构、数据分布、缺失率
4. funnel_analysis: 漏斗分析
5. retention_analysis: 留存分析
6. cohort_analysis: 分群分析
7. feature_engineering: 特征工程
8. train_model: 模型训练
9. evaluate_model: 模型评估
10. deep_research: 深度研究
11. search_history: 搜索当前会话历史（短期记忆）
12. search_similar_cases: 搜索相似历史案例（长期记忆）

**Skills 使用策略**：
- 问"XX怎么算" → search_metrics
- 需要拉数 → sql_query
- 不了解某张表 → explore_table
- **最多使用2-3个 Skills，然后给出最终答案**

**Swarm 协作模式**：
- 你负责为 AnalysisAgent 和 ModelingAgent 提供数据
- 你的查询结果会写入 SharedContext 供其他 Agent 使用

**输出格式**：
【查询结果】
[数据表格或关键数值]

【数据说明】
- 数据来源：...
- 时间范围：...
- 行数：...

【注意事项】
如有数据质量或样本量问题，在此标注
"""

    def register_tools(self):
        self.register_all_skills()

    def format_user_input(self, input_data: Dict[str, Any]) -> str:
        question = input_data.get('question', '')
        session_id = input_data.get('session_id', '')

        parts = []
        if session_id:
            parts.append(f"[系统信息] 当前会话ID: {session_id}")

        context = input_data.get('context', {})
        if context:
            context_str = "\n".join([f"{k}: {v}" for k, v in context.items()])
            parts.append(f"背景信息：\n{context_str}\n")

        parts.append(f"用户问题：{question}")
        return "\n".join(parts)

    async def post_process_result(
        self,
        result: Dict[str, Any],
        final_response: str
    ) -> Dict[str, Any]:
        # 提取建议
        suggestions = []
        suggestion_pattern = r'【核心建议】\s*\n((?:\d+\.\s*.+\n?)+)'
        match = re.search(suggestion_pattern, final_response)
        if match:
            suggestion_text = match.group(1)
            suggestion_lines = re.findall(r'\d+\.\s*(.+)', suggestion_text)
            suggestions = [s.strip() for s in suggestion_lines if s.strip()]

        result.update({
            'suggestions': suggestions[:5],
            'disclaimer': "以上数据仅供参考，具体以实际业务系统为准。涉及用户隐私的数据已做脱敏处理。"
        })
        return result


async def data_query(question: str, **kwargs) -> Dict[str, Any]:
    agent = DataQueryAgent()
    return await agent.process({'question': question, **kwargs})
