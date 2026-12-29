"""
投诉处理智能体 ComplaintAgent
职责：分类投诉(质量/服务/物流/退款)、定优先级、生成解决方案
"""
from agentscope.agent import AgentBase
from agentscope.message import Msg
from typing import Optional, Union, List
import json
import logging
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../..")))

logger = logging.getLogger(__name__)


class ComplaintAgent(AgentBase):
    """投诉处理智能体"""

    def __init__(self, name: str = "ComplaintAgent", model=None, memory_manager=None, **kwargs):
        super().__init__()
        self.name = name
        self.model = model
        self.memory_manager = memory_manager
        from utils.skill_loader import SkillLoader
        self.skill_loader = SkillLoader()

    async def reply(self, x: Optional[Union[Msg, List[Msg]]] = None) -> Msg:
        if x is None:
            return Msg(name=self.name, content=json.dumps({}), role="assistant")

        content = x.content if not isinstance(x, list) else x[-1].content

        if isinstance(content, str):
            try:
                data = json.loads(content)
                context = data.get("context", {})
                user_query = context.get("rewritten_query", "") or str(data)
                # 检查是否有前序结果（如订单查询结果）
                previous_results = data.get("previous_results", [])
            except json.JSONDecodeError:
                user_query = content
                previous_results = []
        else:
            user_query = str(content)
            previous_results = []

        # 获取历史投诉记录
        complaint_history = ""
        if self.memory_manager:
            complaints = self.memory_manager.long_term.get_interaction_history(limit=10, category="complaint")
            if complaints:
                lines = []
                for c in complaints:
                    lines.append(f"- [{c.get('timestamp', '')}] {c.get('complaint_type', '')}: {c.get('summary', '')}")
                complaint_history = "\n".join(lines)

        # 格式化前序结果（来自 DAG 依赖链，如 order_query 的真实订单数据）
        prev_results_text = ""
        if previous_results:
            if isinstance(previous_results, dict):
                # DAG 模式：{agent_name: data}
                for agent, pr_data in previous_results.items():
                    if isinstance(pr_data, dict):
                        prev_results_text += f"\n【{agent} 查询结果】\n{json.dumps(pr_data, ensure_ascii=False, indent=2)}\n"
            elif isinstance(previous_results, list):
                # 传统模式
                for pr in previous_results:
                    if isinstance(pr, dict):
                        agent = pr.get("agent_name", "")
                        pr_data = pr.get("data", pr.get("result", {}).get("data", {}))
                        prev_results_text += f"\n【{agent} 结果】\n{json.dumps(pr_data, ensure_ascii=False, indent=2)}\n"

        # 获取用户会员等级
        tier_context = ""
        if self.memory_manager:
            try:
                benefits = self.memory_manager.long_term.get_tier_benefits()
                level = self.memory_manager.long_term.get_member_level()
                tier_context = f"\n【用户会员等级】{benefits.get('display', level)}"
                if benefits.get("free_return"):
                    tier_context += "（享有免费退货权益）"
                if benefits.get("dedicated_service"):
                    tier_context += "（享有专属客服权益）"
            except Exception:
                pass

        skill_instruction = self.skill_loader.get_skill_content("complaint")
        if not skill_instruction:
            skill_instruction = "请分析投诉并生成解决方案。"

        prompt = f"""你是一个专业的投诉处理专家，请分析用户的投诉并生成结构化的解决方案。

【用户投诉内容】
{user_query}
{tier_context}

【历史投诉记录】
{complaint_history if complaint_history else "（无历史投诉记录）"}

【前序查询结果（来自 DAG 依赖链）】
{prev_results_text if prev_results_text else "（无前序结果）"}

【任务说明】
{skill_instruction}

请直接输出JSON：
"""
        try:
            response = await self.model([
                {"role": "user", "content": prompt}
            ])

            text = ""
            if hasattr(response, '__aiter__'):
                async for chunk in response:
                    if isinstance(chunk, str):
                        text = chunk
                    elif hasattr(chunk, 'content'):
                        if isinstance(chunk.content, str):
                            text = chunk.content
                        elif isinstance(chunk.content, list):
                            for item in chunk.content:
                                if isinstance(item, dict) and item.get('type') == 'text':
                                    text = item.get('text', '')
            elif hasattr(response, 'text'):
                text = response.text
            elif hasattr(response, 'content'):
                text = response.content
            elif isinstance(response, dict) and 'content' in response:
                text = response['content']
            else:
                text = str(response) if response else ""

            # 清理并解析JSON
            text = text.strip()
            if text.startswith('```json'):
                text = text[7:]
            if text.startswith('```'):
                text = text[3:]
            if text.endswith('```'):
                text = text[:-3]
            text = text.strip()

            start_idx = text.find('{')
            end_idx = text.rfind('}')

            if start_idx != -1 and end_idx != -1:
                json_str = text[start_idx:end_idx+1]
                try:
                    result = json.loads(json_str)
                except json.JSONDecodeError:
                    result = {
                        "complaint_type": "unknown",
                        "priority": "medium",
                        "solution": text,
                        "summary": user_query[:100]
                    }
            else:
                result = {
                    "complaint_type": "unknown",
                    "priority": "medium",
                    "solution": text,
                    "summary": user_query[:100]
                }

            # 确保必要字段存在
            result.setdefault("status", "success")
            result.setdefault("complaint_type", "unknown")
            result.setdefault("priority", "medium")
            result.setdefault("summary", user_query[:100])

        except Exception as e:
            logger.error(f"Complaint handling failed: {e}")
            result = {
                "status": "error",
                "error": str(e),
                "complaint_type": "unknown",
                "priority": "medium",
                "solution": "系统处理异常，请稍后重试或联系人工客服。",
                "summary": user_query[:100]
            }

        return Msg(name=self.name, content=json.dumps(result, ensure_ascii=False), role="assistant")
