"""
用户画像智能体 UserProfileAgent
职责：查询用户互动历史和偏好，或更新用户偏好设置
合并了 memory-query 和 preference 的功能
"""
from agentscope.agent import AgentBase
from agentscope.message import Msg
from typing import Optional, Union, List, Dict
import json
import logging
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../..")))

logger = logging.getLogger(__name__)


class UserProfileAgent(AgentBase):
    """用户画像智能体 - 查询历史/偏好 + 更新偏好"""

    def __init__(self, name: str = "UserProfileAgent", model=None, memory_manager=None, **kwargs):
        super().__init__()
        self.name = name
        self.model = model
        self.memory_manager = memory_manager
        from utils.skill_loader import SkillLoader
        self.skill_loader = SkillLoader()

    async def reply(self, x: Optional[Union[Msg, List[Msg]]] = None) -> Msg:
        if x is None:
            return Msg(name=self.name, content=json.dumps({}), role="assistant")

        if isinstance(x, list):
            input_content = x[-1].content if x else "{}"
        else:
            input_content = x.content

        try:
            input_data = json.loads(input_content) if isinstance(input_content, str) else input_content
        except json.JSONDecodeError:
            input_data = {"context": {"rewritten_query": str(input_content)}}

        context = input_data.get("context", {})
        user_query = context.get("rewritten_query", "")
        if not user_query:
            recent_dialogue = context.get("recent_dialogue", [])
            if recent_dialogue:
                for msg in reversed(recent_dialogue):
                    if msg.get("role") == "user":
                        user_query = msg.get("content", "")
                        break

        if not user_query:
            return Msg(name=self.name, content=json.dumps({"status": "error", "message": "无法获取用户查询"}), role="assistant")

        # 判断是查询模式还是更新模式
        is_update = self._is_update_mode(user_query)

        if is_update:
            return await self._handle_update(user_query)
        else:
            return await self._handle_query(user_query)

    def _is_update_mode(self, query: str) -> bool:
        """判断是查询还是更新偏好"""
        update_keywords = ["我喜欢", "我还喜欢", "我也喜欢", "我常用", "我偏好",
                          "搬家到", "改成", "换成", "现在是", "我住在",
                          "我的地址是", "我的电话是", "我的邮箱是"]
        query_keywords = ["我之前", "我的历史", "我投诉过", "我反馈过",
                         "我的偏好是什么", "我的记录", "查看我的", "我去过"]

        for kw in query_keywords:
            if kw in query:
                return False
        for kw in update_keywords:
            if kw in query:
                return True
        return False

    async def _handle_query(self, user_query: str) -> Msg:
        """处理查询请求"""
        interaction_history = []
        preferences = {}
        chat_summary = ""

        if self.memory_manager:
            interaction_history = self.memory_manager.long_term.get_interaction_history(limit=50)
            preferences = self.memory_manager.long_term.get_preference()
            try:
                chat_summary = await self.memory_manager.get_long_term_summary_async(max_messages=30)
            except Exception as e:
                logger.warning(f"Failed to get chat summary: {e}")

        interaction_text = self._format_interaction_history(interaction_history)
        pref_text = self._format_preferences(preferences)

        skill_instruction = self.skill_loader.get_skill_content("user-profile")
        if not skill_instruction:
            skill_instruction = "请基于用户的历史记忆回答问题。"

        prompt = f"""你是一个用户画像助手，请基于用户的互动历史和偏好回答问题。

【用户问题】
{user_query}

【互动历史】
{interaction_text}

【用户偏好】
{pref_text}

【历史对话摘要】
{chat_summary if chat_summary else "（暂无历史对话摘要）"}

【回答要求】
1. 直接基于上述信息回答问题
2. 如果没有相关记录，诚实说明"暂无相关记录"
3. 回答要自然、准确、有条理
4. 如果有多条记录，可以按时间顺序或分类列举
"""
        try:
            response = await self.model([
                {"role": "system", "content": "你是一个用户画像助手。"},
                {"role": "user", "content": prompt}
            ])

            answer = ""
            if hasattr(response, '__aiter__'):
                async for chunk in response:
                    if isinstance(chunk, str):
                        answer = chunk
                    elif hasattr(chunk, 'content'):
                        if isinstance(chunk.content, str):
                            answer = chunk.content
                        elif isinstance(chunk.content, list):
                            for item in chunk.content:
                                if isinstance(item, dict) and item.get('type') == 'text':
                                    answer = item.get('text', '')
            elif hasattr(response, 'text'):
                answer = response.text
            elif hasattr(response, 'content'):
                answer = response.content
            elif isinstance(response, dict) and 'content' in response:
                answer = response['content']
            else:
                answer = str(response) if response else "无法生成回答"

            if not answer:
                answer = "无法基于记录生成回答"

            result = {
                "status": "success",
                "mode": "query",
                "query": user_query,
                "answer": answer,
                "memory_sources": {
                    "interaction_count": len(interaction_history),
                    "has_preferences": any(v for v in preferences.values() if v),
                    "has_chat_summary": bool(chat_summary)
                }
            }

            return Msg(name=self.name, content=json.dumps(result, ensure_ascii=False), role="assistant")

        except Exception as e:
            logger.error(f"User profile query failed: {e}")
            return Msg(name=self.name, content=json.dumps({
                "status": "error", "mode": "query",
                "message": f"查询失败: {str(e)}", "query": user_query
            }), role="assistant")

    async def _handle_update(self, user_query: str) -> Msg:
        """处理偏好更新请求"""
        current_preferences = {}
        if self.memory_manager:
            current_preferences = self.memory_manager.long_term.get_preference()

        current_prefs_str = json.dumps(current_preferences, ensure_ascii=False, indent=2)

        skill_instruction = self.skill_loader.get_skill_content("user-profile")
        if not skill_instruction:
            skill_instruction = "请分析用户的偏好。"

        prompt = f"""你是用户偏好分析专家，负责提取用户的偏好信息。

【当前已保存的用户偏好】
{current_prefs_str}

【新的用户输入】
{user_query}

【任务说明】
判断用户的意图：
1. **追加（append）**：关键词「还」「也」「另外」→ 追加到列表
2. **覆盖（replace）**：关键词「搬家到」「改成」「现在是」→ 覆盖原值
3. **首次设置**：当前偏好中没有这个字段 → 使用 replace

【常见偏好类型】
- address: 地址
- product_preference: 产品偏好
- brand_preference: 品牌偏好
- contact_preference: 联系方式偏好
- service_preference: 服务偏好
- budget_level: 预算等级
（支持自定义新的偏好类型）

【输出格式】(严格JSON)
{{
    "mode": "update",
    "preferences": [
        {{"type": "brand_preference", "value": "苹果", "action": "append"}}
    ],
    "has_preferences": true
}}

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
                    result = {"has_preferences": False, "error": "JSON解析失败"}
            else:
                result = {"has_preferences": False, "error": "未找到JSON"}

            result.setdefault("status", "success")
            result.setdefault("mode", "update")

        except Exception as e:
            logger.error(f"Preference update failed: {e}")
            result = {"status": "error", "mode": "update", "has_preferences": False, "error": str(e)}

        return Msg(name=self.name, content=json.dumps(result, ensure_ascii=False), role="assistant")

    def _format_interaction_history(self, interactions: List[Dict]) -> str:
        if not interactions:
            return "（暂无互动记录）"
        lines = []
        for i, record in enumerate(interactions, 1):
            category = record.get("category", "未知")
            summary = record.get("summary", "")
            timestamp = record.get("timestamp", "")
            lines.append(f"{i}. [{timestamp}] [{category}] {summary}")
        return "\n".join(lines)

    def _format_preferences(self, preferences: Dict) -> str:
        if not preferences or not any(v for v in preferences.values() if v):
            return "（暂无偏好记录）"
        lines = []
        for key, value in preferences.items():
            if value:
                if isinstance(value, list):
                    lines.append(f"- {key}: {', '.join(str(v) for v in value)}")
                else:
                    lines.append(f"- {key}: {value}")
        return "\n".join(lines) if lines else "（暂无偏好记录）"
