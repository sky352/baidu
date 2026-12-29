"""
特征工程引擎
"""
import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional
from loguru import logger


class FeatureEngineer:
    """特征工程器"""

    def transform(
        self,
        data: List[Dict[str, Any]],
        operations: List[Dict[str, Any]] = None,
        target_column: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        执行特征工程

        Args:
            data: 原始数据列表
            operations: 特征工程操作列表（可选，默认自动推断）
            target_column: 目标变量列名

        Returns:
            特征工程结果
        """
        if not data:
            return {"success": False, "error": "数据为空"}

        df = pd.DataFrame(data)
        if df.empty:
            return {"success": False, "error": "数据为空"}

        original_columns = list(df.columns)
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()

        # 默认操作：如果没指定操作，执行标准流程
        if not operations:
            operations = [
                {"type": "fill_missing", "strategy": "median"},
                {"type": "encode_categorical", "method": "onehot"},
                {"type": "normalize", "method": "standard"},
                {"type": "feature_selection", "method": "variance_threshold", "threshold": 0.01}
            ]

        applied_operations = []

        for op in operations:
            op_type = op.get("type")

            if op_type == "fill_missing":
                strategy = op.get("strategy", "median")
                for col in numeric_cols:
                    if df[col].isnull().sum() > 0:
                        if strategy == "median":
                            df[col] = df[col].fillna(df[col].median())
                        elif strategy == "mean":
                            df[col] = df[col].fillna(df[col].mean())
                        elif strategy == "zero":
                            df[col] = df[col].fillna(0)
                applied_operations.append(f"fill_missing({strategy})")

            elif op_type == "encode_categorical":
                method = op.get("method", "onehot")
                if method == "onehot" and categorical_cols:
                    df = pd.get_dummies(df, columns=categorical_cols, prefix=categorical_cols, drop_first=True)
                applied_operations.append(f"encode_categorical({method})")

            elif op_type == "normalize":
                method = op.get("method", "standard")
                current_numeric = df.select_dtypes(include=[np.number]).columns.tolist()
                if target_column and target_column in current_numeric:
                    current_numeric.remove(target_column)

                for col in current_numeric:
                    if method == "standard":
                        mean, std = df[col].mean(), df[col].std()
                        if std > 0:
                            df[f"{col}_std"] = (df[col] - mean) / std
                    elif method == "minmax":
                        min_val, max_val = df[col].min(), df[col].max()
                        if max_val > min_val:
                            df[f"{col}_norm"] = (df[col] - min_val) / (max_val - min_val)
                applied_operations.append(f"normalize({method})")

            elif op_type == "feature_selection":
                method = op.get("method", "variance_threshold")
                threshold = op.get("threshold", 0.01)
                current_numeric = df.select_dtypes(include=[np.number]).columns.tolist()
                low_var_cols = []
                for col in current_numeric:
                    if df[col].var() < threshold:
                        low_var_cols.append(col)
                df = df.drop(columns=low_var_cols)
                applied_operations.append(f"feature_selection({method}, removed={len(low_var_cols)})")

        new_columns = [c for c in df.columns if c not in original_columns]

        return {
            "success": True,
            "original_features": len(original_columns),
            "engineered_features": len(new_columns),
            "total_features": len(df.columns),
            "original_columns": original_columns,
            "new_columns": new_columns[:20],  # 最多显示20个新特征
            "operations_applied": applied_operations,
            "shape": list(df.shape),
            "sample_data": df.head(3).to_dict(orient="records") if len(df) > 0 else []
        }
