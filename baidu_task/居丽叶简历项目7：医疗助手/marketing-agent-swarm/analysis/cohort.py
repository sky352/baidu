"""
分群分析引擎
"""
import pandas as pd
from typing import Dict, Any, List, Optional
from loguru import logger


class CohortAnalyzer:
    """分群分析器（RFM / 行为分群）"""

    def rfm_segmentation(
        self,
        data: List[Dict[str, Any]],
        user_column: str = "user_id",
        recency_col: str = "recency_days",
        frequency_col: str = "frequency",
        monetary_col: str = "monetary",
        r_weights: tuple = (0.25, 0.25, 0.25, 0.25)
    ) -> Dict[str, Any]:
        """
        RFM 分群

        Args:
            data: 用户数据列表，包含 R/F/M 字段
            user_column: 用户ID字段
            recency_col: 最近购买距今天数字段
            frequency_col: 购买频率字段
            monetary_col: 消费金额字段
            r_weights: R 各分位阈值（R1/R2/R3/R4 边界）

        Returns:
            RFM 分群结果
        """
        if not data:
            return {"success": False, "error": "数据为空"}

        df = pd.DataFrame(data)
        required_cols = [user_column, recency_col, frequency_col, monetary_col]
        for col in required_cols:
            if col not in df.columns:
                return {"success": False, "error": f"缺少字段: {col}"}

        # R 分值：越小越好（最近购买的 R 值高）
        df['R_score'] = pd.qcut(df[recency_col], q=4, labels=[4, 3, 2, 1], duplicates='drop')
        # F 分值：越大越好
        df['F_score'] = pd.qcut(df[frequency_col].rank(method='first'), q=4, labels=[1, 2, 3, 4], duplicates='drop')
        # M 分值：越大越好
        df['M_score'] = pd.qcut(df[monetary_col].rank(method='first'), q=4, labels=[1, 2, 3, 4], duplicates='drop')

        df['RFM_Score'] = df['R_score'].astype(str) + df['F_score'].astype(str) + df['M_score'].astype(str)

        # 映射到群体标签
        def map_segment(row):
            r, f, m = int(row['R_score']), int(row['F_score']), int(row['M_score'])
            if r >= 3 and f >= 3 and m >= 3:
                return "重要价值客户"
            elif r >= 3 and f < 3 and m >= 3:
                return "重要发展客户"
            elif r < 3 and f >= 3 and m >= 3:
                return "重要保持客户"
            elif r < 3 and f < 3 and m >= 3:
                return "重要挽留客户"
            elif r >= 3 and f >= 3 and m < 3:
                return "一般价值客户"
            elif r >= 3 and f < 3 and m < 3:
                return "一般发展客户"
            elif r < 3 and f >= 3 and m < 3:
                return "一般保持客户"
            else:
                return "低价值客户"

        df['segment'] = df.apply(map_segment, axis=1)

        # 汇总统计
        segment_summary = df.groupby('segment').agg(
            user_count=(user_column, 'count'),
            avg_recency=(recency_col, 'mean'),
            avg_frequency=(frequency_col, 'mean'),
            avg_monetary=(monetary_col, 'mean')
        ).reset_index()
        segment_summary['percentage'] = round(segment_summary['user_count'] / len(df) * 100, 2)

        return {
            "success": True,
            "total_users": len(df),
            "segment_distribution": segment_summary.to_dict(orient="records"),
            "segment_counts": df['segment'].value_counts().to_dict(),
            "rfm_boundaries": {
                "R": {f"Q{i}": float(df.groupby('R_score')[recency_col].quantile((i)/4)) if i > 0 else 0 for i in range(1, 5)},
                "F": {f"Q{i}": float(df.groupby('F_score')[frequency_col].quantile(i/4)) for i in range(1, 5)},
                "M": {f"Q{i}": float(df.groupby('M_score')[monetary_col].quantile(i/4)) for i in range(1, 5)},
            }
        }
