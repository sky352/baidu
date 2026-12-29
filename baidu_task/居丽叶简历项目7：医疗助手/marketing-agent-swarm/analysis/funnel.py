"""
漏斗分析引擎
"""
import pandas as pd
from typing import Dict, Any, List
from loguru import logger


class FunnelAnalyzer:
    """漏斗分析器"""

    def analyze(
        self,
        data: List[Dict[str, Any]],
        steps: List[str],
        step_column: str = "event_name",
        user_column: str = "user_id"
    ) -> Dict[str, Any]:
        """
        执行漏斗分析

        Args:
            data: 事件数据列表
            steps: 漏斗步骤（按顺序）
            step_column: 步骤字段名
            user_column: 用户ID字段名

        Returns:
            漏斗分析结果
        """
        if not data or not steps:
            return {"success": False, "error": "数据或步骤为空"}

        df = pd.DataFrame(data)
        if df.empty:
            return {"success": False, "error": "数据为空"}

        results = []
        total_users = set(df[user_column].unique()) if user_column in df.columns else set()

        prev_users = set(total_users)

        for i, step in enumerate(steps):
            # 当前步骤的用户
            step_users = set(df[df[step_column] == step][user_column].unique()) if step_column in df.columns else set()

            if i == 0:
                # 第一步：总用户数
                step_count = len(step_users) if step_users else len(total_users)
                conversion_rate = 100.0
                overall_rate = 100.0
            else:
                step_count = len(step_users & prev_users)
                prev_count = len(prev_users)
                conversion_rate = round(step_count / max(prev_count, 1) * 100, 2)
                overall_rate = round(step_count / max(len(total_users), 1) * 2, 2)

            drop_rate = 100 - conversion_rate if i > 0 else 0

            results.append({
                "step": i + 1,
                "step_name": step,
                "user_count": step_count,
                "conversion_rate": f"{conversion_rate}%",
                "overall_conversion": f"{overall_rate}%",
                "drop_rate": f"{drop_rate}%",
            })

            prev_users = step_users if step_users else prev_users

        return {
            "success": True,
            "funnel_steps": results,
            "total_users": len(total_users),
            "overall_conversion": results[-1]["overall_conversion"] if results else "N/A"
        }
