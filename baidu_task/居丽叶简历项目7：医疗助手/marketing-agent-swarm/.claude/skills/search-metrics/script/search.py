"""
搜索营销指标定义和口径
使用 Milvus 向量知识库进行语义检索
"""
import sys
import os
from pathlib import Path

# 添加项目根目录
project_root = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(project_root))

from knowledge.milvus_kb import MarketingKnowledgeBase


def search_metrics(query: str, top_k: int = 5, filter_type: str = "metric_definition") -> dict:
    """
    语义搜索营销指标定义、数据口径、计算公式

    Args:
        query: 查询文本（如"DAU怎么算"、"转化率定义"、"留存率"）
        top_k: 返回结果数量
        filter_type: 过滤类型（metric_definition/table_schema/event_dict/tag_rule/analysis_template/historical_case）

    Returns:
        搜索结果列表，包含指标名称、定义、口径等
    """
    try:
        kb = MarketingKnowledgeBase()
        results = kb.search(query=query, top_k=top_k, filter_type=filter_type)

        if not results:
            return {
                "success": True,
                "query": query,
                "results": [],
                "message": f"未找到与'{query}'相关的指标定义，请尝试其他关键词"
            }

        formatted_results = []
        for r in results:
            formatted_results.append({
                "content": r["content"][:500],
                "score": round(r["score"], 4),
                "type": r["metadata"].get("type", ""),
                "name": r["metadata"].get("name", "")
            })

        return {
            "success": True,
            "query": query,
            "result_count": len(formatted_results),
            "results": formatted_results
        }

    except Exception as e:
        return {"success": False, "error": str(e), "query": query}
