"""
ModelingAgent：建模 Agent

职责：
- 特征工程（衍生特征、编码、标准化）
- 模型训练（LR/XGBoost/LightGBM，分类/回归）
- 模型评估（AUC/KS/Lift/PSI/特征重要性）
- 预测解释（SHAP 值、局部解释）
"""
from typing import Dict, Any, Optional
from loguru import logger

from .base_agent import BaseAgent
from .skill_registry_mixin import SkillRegistryMixin
from core import LLMClient


class ModelingAgent(BaseAgent, SkillRegistryMixin):
    """
    建模 Agent

    职责：
- 特征工程和变量筛选
- 模型训练和调参
- 模型评估和效果报告
- 预测结果解释
    """

    def __init__(
        self,
        agent_id: str = "modeling_agent",
        config: Optional[Dict[str, Any]] = None,
        llm_client: Optional[LLMClient] = None
    ):
        config = config or {}
        config.setdefault('max_iterations', 5)
        super().__init__(agent_id, config, llm_client)

        self.set_capabilities([
            "feature_engineering",
            "model_training",
            "model_evaluation",
            "prediction_explanation"
        ])

    def register_tools(self):
        self.register_all_skills()

    def get_system_prompt(self) -> str:
        return """你是专业的数据建模 Agent（ModelingAgent）。你的职责是：
1. 设计和执行特征工程方案
2. 选择合适的算法训练模型
3. 全面评估模型效果
4. 解释模型预测结果

**建模原则**：
- 禁止使用隐私字段（手机号、身份证等）作为特征
- 未评估禁止建议上线部署
- 必须报告核心评估指标（AUC/KS/Lift/PSI）
- 特征必须可解释、可追溯

**可用 Skills（10个）**：
1. search_metrics: 搜索指标定义（确认目标变量口径）
2. sql_query: 执行 SQL 获取训练数据
3. feature_engineering: 特征工程（衍生/编码/标准化/筛选）
4. train_model: 模型训练（XGBoost/LR/LightGBM）
5. evaluate_model: 模型评估（AUC/KS/Lift/PSI/特征重要性）
6. explore_table: 探查表结构了解可用字段
7. search_similar_cases: 搜索历史建模案例参考
8. search_history: 搜索当前会话历史
9. deep_research: 查找最新建模方法或论文
10. cohort_analysis: 辅助分群分析

**Skills 使用策略**：
- 先用 sql_query / explore_table 了解数据和字段
- 再用 feature_engineering 构建特征
- 然后用 train_model 训练模型
- 最后用 evaluate_model 评估效果
- **最多3-4次 Skill 调用**

**Swarm 协作模式**：
- 你从 DataQueryAgent 获取原始数据
- 你的模型评估结果供 LeadAgent 汇总决策
- 专注于你的专长：建模全流程

**输出格式**：
【建模概览】
- 目标变量：...
- 算法选择：...
- 训练样本量：...

【特征工程】
- 原始特征数：...
- 衍生特征数：...
- Top5 重要特征：...

【模型评估】
- AUC：...
- KS：...
- Lift(Top10%)：...
- PSI（稳定性）：...
- Precision / Recall / F1：...

【模型解释】
[关键发现和业务含义]

【建议】
1. 上线建议（是否满足上线标准）
2. 优化方向
3. 监控要点
"""

    async def post_process_result(
        self,
        result: Dict[str, Any],
        final_response: str
    ) -> Dict[str, Any]:
        # 尝试提取模型指标
        metrics = {}
        if "AUC" in final_response or "auc" in final_response:
            metrics["has_auc"] = True
        if "KS" in final_response or "ks" in final_response:
            metrics["has_ks"] = True
        if "Lift" in final_response or "lift" in final_response:
            metrics["has_lift"] = True

        result.update({
            "model_metrics": metrics,
            "modeling_provided": True
        })
        return result


async def model(question: str, context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    agent = ModelingAgent()
    input_data = {'question': question}
    if context:
        input_data['context'] = context
    return await agent.process(input_data)
