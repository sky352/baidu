"""
漏斗分析 Skill
"""
import sys
import json
from pathlib import Path

project_root = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(project_root))

from analysis.funnel import FunnelAnalyzer


def funnel_analysis(
    data: str,
    steps: str,
    step_column: str = "event_name",
    user_column: str = "user_id"
) -> dict:
    """
    执行漏斗分析

    Args:
        data: JSON 格式的事件数据列表字符串，每条包含用户ID和事件名
        steps: JSON 格式的漏斗步骤数组（按顺序），如 '["曝光","点击","到达","转化"]'
        step_column: 事件名字段名（默认 event_name）
        user_column: 用户ID字段名（默认 user_id）

    Returns:
        漏斗分析结果：各步骤人数、转化率、流失率
    """
    try:
        # 解析参数
        events_list = json.loads(data) if isinstance(data, str) else data
        steps_list = json.loads(steps) if isinstance(steps, str) else steps

        if not events_list:
            return {
                "success": False,
                "error": "数据为空，请先通过 sql_query 获取事件数据"
            }

        if not steps_list:
            return {
                "success": False,
                "error": "漏斗步骤为空，需要指定步骤列表如 ['曝光','点击','转化']"
            }

        analyzer = FunnelAnalyzer()
        result = analyzer.analyze(
            data=events_list,
            steps=steps_list,
            step_column=step_column,
            user_column=user_column
        )

        return result

    except json.JSONDecodeError as e:
        return {"success": False, "error": f"JSON 解析失败: {e}"}
    except Exception as e:
        return {"success": False, "error": str(e)}
