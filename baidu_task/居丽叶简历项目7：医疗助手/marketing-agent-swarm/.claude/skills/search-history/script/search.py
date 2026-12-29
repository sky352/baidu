"""
搜索会话历史（短期记忆）
"""
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(project_root))

from memory.short_term import ShortTermMemory


def search_history(session_id: str, limit: int = 10) -> dict:
    """
    搜索当前会话的历史对话

    Args:
        session_id: 会话ID
        limit: 返回消息数量

    Returns:
        历史对话列表
    """
    try:
        memory = ShortTermMemory(storage_type="memory")
        messages = memory.get_recent_messages(session_id=session_id, limit=limit)

        if not messages:
            return {
                "success": True,
                "session_id": session_id,
                "messages": [],
                "message": "当前会话暂无历史对话记录"
            }

        formatted = []
        for msg in messages:
            formatted.append({
                "role": msg.get("role", ""),
                "content": msg.get("content", "")[:500],
                "timestamp": msg.get("timestamp", "")
            })

        return {
            "success": True,
            "session_id": session_id,
            "message_count": len(formatted),
            "messages": formatted
        }

    except Exception as e:
        return {"success": False, "error": str(e), "session_id": session_id}
