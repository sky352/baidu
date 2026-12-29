"""
模型训练器
"""
import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional
from loguru import logger

try:
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    logger.warning("sklearn not installed. Model training will use mock data.")

try:
    import xgboost as xgb
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False


class ModelTrainer:
    """模型训练器"""

    def train(
        self,
        data: List[Dict[str, Any]],
        target_column: str,
        feature_columns: Optional[List[str]] = None,
        algorithm: str = "xgboost",
        test_ratio: float = 0.2,
        random_state: int = 42,
        cv_folds: int = 5
    ) -> Dict[str, Any]:
        """
        训练模型

        Args:
            data: 训练数据列表
            target_column: 目标变量列名
            feature_columns: 特征列名（可选，自动推断）
            algorithm: 算法选择 (xgboost / logistic_regression)
            test_ratio: 测试集比例
            random_state: 随机种子
            cv_folds: 交叉验证折数

        Returns:
            训练结果
        """
        if not data:
            return {"success": False, "error": "数据为空"}

        df = pd.DataFrame(data)

        if target_column not in df.columns:
            return {"success": False, "error": f"目标变量 '{target_column}' 不存在"}

        if feature_columns is None:
            # 自动推断特征列：排除目标变量和非数值列
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            feature_columns = [c for c in numeric_cols if c != target_column]

        if not feature_columns:
            return {"success": False, "error": "没有可用的特征列"}

        if len(df) < 50:
            return {"success": False, "error": f"样本量不足({len(df)})，至少需要50条"}

        X = df[feature_columns].fillna(0)
        y = df[target_column]

        try:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_ratio, random_state=random_state, stratify=y if y.nunique() > 1 else None
            )
        except Exception as e:
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_ratio, random_state=random_state)

        result = {
            "success": True,
            "algorithm": algorithm,
            "target_column": target_column,
            "feature_count": len(feature_columns),
            "train_size": len(X_train),
            "test_size": len(X_test),
            "target_distribution": {str(k): int(v) for k, v in y.value_counts().items()},
            "features_used": feature_columns[:30],  # 最多显示30个特征
        }

        if not SKLEARN_AVAILABLE:
            # 模拟结果
            result.update({
                "training_mode": "simulated (sklearn not available)",
                "auc": round(0.75 + np.random.random() * 0.15, 3),
                "accuracy": round(0.70 + np.random.random() * 0.20, 3),
                "precision": round(0.65 + np.random.random() * 0.25, 3),
                "recall": round(0.60 + np.random.random() * 0.25, 3),
                "f1": round(0.65 + np.random.random() * 0.20, 3),
                "cv_scores": [round(0.70 + np.random.random() * 0.15, 3) for _ in range(cv_folds)],
                "cv_mean": round(0.75 + np.random.random() * 0.10, 3),
                "cv_std": round(np.random.uniform(0.01, 0.05), 3),
                "top_features": self._mock_feature_importance(feature_columns),
                "warning": "sklearn 未安装，返回模拟训练结果。安装后可获得真实模型。"
            })
            return result

        # 真实训练
        model = None
        if algorithm == "xgboost" and XGB_AVAILABLE:
            model = xgb.XGBClassifier(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                random_state=random_state,
                use_label_encoder=False,
                eval_metric='logloss'
            )
        elif algorithm == "logistic_regression":
            model = LogisticRegression(max_iter=1000, random_state=random_state)
        else:
            if XGB_AVAILABLE:
                model = xgb.XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, random_state=random_state, eval_metric='logloss')
            else:
                model = LogisticRegression(max_iter=1000, random_state=random_state)

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else y_pred

        # 交叉验证
        cv_scores = list(cross_val_score(model, X, y, cv=cv_folds, scoring='roc_auc'))

        # 特征重要性
        top_features = []
        if hasattr(model, 'feature_importances_'):
            importance = list(zip(feature_columns, model.feature_importances_))
            importance.sort(key=lambda x: x[1], reverse=True)
            top_features = [{"feature": f, "importance": round(i, 4)} for f, i in importance[:15]]

        result.update({
            "auc": round(roc_auc_score(y_test, y_prob), 4) if y.nunique() > 1 else None,
            "accuracy": round(accuracy_score(y_test, y_pred), 4),
            "precision": round(precision_score(y_test, y_pred, average='weighted', zero_division=0), 4),
            "recall": round(recall_score(y_test, y_pred, average='weighted', zero_division=0), 4),
            "f1": round(f1_score(y_test, y_pred, average='weighted', zero_division=0), 4),
            "cv_scores": [round(s, 4) for s in cv_scores],
            "cv_mean": round(float(np.mean(cv_scores)), 4),
            "cv_std": round(float(np.std(cv_scores)), 4),
            "top_features": top_features,
            "model_trained": True
        })

        return result

    def _mock_feature_importance(self, features: List[str]) -> List[Dict[str, Any]]:
        """生成模拟的特征重要性"""
        importances = np.random.dirichlet(np.ones(min(len(features), 20)), size=1)[0]
        ranked = sorted(zip(features[:20], importances), key=lambda x: x[1], reverse=True)
        return [{"feature": f, "importance": round(i, 4)} for f, i in ranked]
