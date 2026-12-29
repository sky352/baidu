"""
归因分析引擎
"""
import pandas as pd
from typing import Dict, Any, List
from loguru import logger


class AttributionAnalyzer:
    """归因分析器"""

    def last_click_attribution(
        self,
        data: List[Dict[str, Any]],
        channel_column: str = "channel",
        revenue_column: str = "revenue",
        conversion_column: str = "conversion_id"
    ) -> Dict[str, Any]:
        """
        末次点击归因

        Args:
            data: 转化数据列表
            channel_column: 渠道字段
            revenue_column: 营收字段
            conversion_column: 转化ID字段

        Returns:
            归因分析结果
        """
        if not data:
            return {"success": False, "error": "数据为空"}

        df = pd.DataFrame(data)
        if df.empty:
            return {"success": False, "error": "数据为空"}

        # 按渠道汇总
        channel_summary = df.groupby(channel_column).agg(
            conversions=(conversion_column, 'nunique'),
            total_revenue=(revenue_column, 'sum'),
            avg_revenue=(revenue_column, 'mean')
        ).reset_index()

        total_conversions = channel_summary['conversions'].sum()
        total_revenue = channel_summary['total_revenue'].sum()

        channel_summary['conversion_share'] = round(channel_summary['conversions'] / max(total_conversions, 1) * 100, 2)
        channel_summary['revenue_share'] = round(channel_summary['total_revenue'] / max(total_revenue, 1) * 100, 2)

        # 计算 ROI（简化：假设成本为营收的30%）
        cost_rate = 0.3
        channel_summary['estimated_cost'] = channel_summary['total_revenue'] * cost_rate
        channel_summary['roi'] = round((channel_summary['total_revenue'] - channel_summary['estimated_cost']) / max(channel_summary['estimated_cost'], 1) * 100, 2)
        channel_summary['roas'] = round(channel_summary['total_revenue'] / max(channel_summary['estimated_cost'], 1), 2)

        # 排序
        channel_summary = channel_summary.sort_values('total_revenue', ascending=False)

        return {
            "success": True,
            "attribution_model": "last_click",
            "channel_attribution": channel_summary.to_dict(orient="records"),
            "summary": {
                "total_conversions": int(total_conversions),
                "total_revenue": float(total_revenue),
                "total_channels": len(channel_summary),
                "top_channel": channel_summary.iloc[0][channel_column] if len(channel_summary) > 0 else None,
                "top_channel_revenue_share": f"{channel_summary.iloc[0]['revenue_share']}%" if len(channel_summary) > 0 else "N/A"
            }
        }
