"""
反馈收集智能体 FeedbackAgent
职责：提取用户反馈的类型、情感、满意度，存入互动记录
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


class FeedbackAgent(AgentBase):
    """反馈收集智能体"""

    def __init__(self, name: str = "FeedbackAgent", model=None, memory_manager=None, **kwargs):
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
            except json.JSONDecodeError:
                user_query = content
        else:
            user_query = str(content)

        skill_instruction = self.skill_loader.get_skill_content("feedback")
        if not skill_instruction:
            skill_instruction = "请分析用户的反馈。"

        prompt = f"""你是一个用户反馈分析专家，负责提取和分析用户的反馈信息。

【用户反馈内容】
{user_query}

【任务说明】
{skill_instruction}

请直接输出JSON：
"""
        try:
            response = await self.model([{"role": "user", "content": prompt}])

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
                        "feedback_type": "evaluation",
                        "sentiment": "neutral",
                        "satisfaction": 3,
                        "summary": user_query[:100],
                        "response": text
                    }
            else:
                result = {
                    "feedback_type": "evaluation",
                    "sentiment": "neutral",
                    "satisfaction": 3,
                    "summary": user_query[:100],
                    "response": text
                }

            result.setdefault("status", "success")
            result.setdefault("feedback_type", "evaluation")
            result.setdefault("sentiment", "neutral")
            result.setdefault("satisfaction", 3)
            result.setdefault("summary", user_query[:100])

        except Exception as e:
            logger.error(f"Feedback collection failed: {e}")
            result = {
                "status": "error",
                "error": str(e),
                "feedback_type": "unknown",
                "sentiment": "neutral",
                "satisfaction": 3,
                "summary": user_query[:100],
                "response": "感谢您的反馈，我们会认真对待。"
            }

        return Msg(name=self.name, content=json.dumps(result, ensure_ascii=False), role="assistant")
