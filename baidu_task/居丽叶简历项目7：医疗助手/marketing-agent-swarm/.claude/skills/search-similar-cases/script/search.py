"""
搜索相似历史案例（长期记忆）
"""
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(project_root))

from memory.long_term import LongTermMemory


def search_similar_cases(query: str, limit: int = 5) -> dict:
    """
    搜索相似的历史分析案例

    Args:
        query: 查询文本（如"用户流失分析"、"渠道ROI对比"、"模型训练"）
        limit: 返回结果数量

    Returns:
        相似历史案例列表
    """
    try:
        memory = LongTermMemory()

        if not memory.enabled:
            return {
                "success": True,
                "query": query,
                "cases": [],
                "message": "长期记忆未启用（需要配置 Mem0 API Key）"
            }

        results = memory.search_similar_sessions(query=query, limit=limit)

        if not results:
            return {
                "success": True,
                "query": query,
                "cases": [],
                "message": f"未找到与'{query}'相似的历史案例"
            }

        formatted_cases = []
        for r in results:
            formatted_cases.append({
                "content": r.get("content", "")[:500],
                "score": round(r.get("score", 0), 4),
                "memory_id": r.get("memory_id", ""),
                "timestamp": r.get("metadata", {}).get("timestamp", "")
            })

        return {
            "success": True,
            "query": query,
            "case_count": len(formatted_cases),
            "cases": formatted_cases
        }

    except Exception as e:
        return {"success": False, "error": str(e), "query": query}
