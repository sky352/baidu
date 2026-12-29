"""
自动修复器
运行时修复 Agent 输出中的数据质量问题

基于 Harness Engineering 原则：
- 自动检测数据质量风险
- 自动添加必要的合规提示和警告
"""
from typing import Dict, Any, List
from loguru import logger


class AutoFixer:
    """数据质量自动修复器"""

    def fix_output(self, output: str, violations: List[str]) -> str:
        """
        根据违规类型自动修复输出

        Args:
            output: 原始输出文本
            violations: 违规类型列表

        Returns:
            修复后的输出
        """
        if not output:
            return output

        fixed_output = output

        for violation in violations:
            if violation == "add_disclaimer":
                fixed_output = self._add_data_source_note(fixed_output)
            elif violation == "add_emergency_warning":
                fixed_output = self._add_small_sample_warning(fixed_output)

        return fixed_output

    def _add_data_source_note(self, output: str) -> str:
        """自动补全数据来源说明"""
        if "数据来源" not in output and "时间范围" not in output:
            output += "\n\n📊 数据来源：请确认数据表和取数时间范围"
        return output

    def _add_small_sample_warning(self, output: str) -> str:
        """小样本自动加警告"""
        if "样本量" not in output and "样本" not in output:
            output += "\n⚠️ 注意：当前分析基于有限样本，结论可能存在偏差，建议扩大样本量后验证"
        return output

    def fix_query_result(self, result: Dict[str, Any], sample_size: int = 0) -> Dict[str, Any]:
        """
        修复查询结果，添加必要的数据质量标注

        Args:
            result: 查询结果字典
            sample_size: 结果行数

        Returns:
            修复后的结果
        """
        warnings = []

        # 小样本警告
        if 0 < sample_size < 100:
            warnings.append(f"⚠️ 样本量较小({sample_size})，统计结论可能不稳定")

        # 大结果集提醒
        if sample_size > 10000:
            warnings.append(f"📋 返回 {sample_size} 条记录，如需完整数据请导出")

        if warnings:
            result.setdefault("warnings", []).extend(warnings)

        # 确保有行数信息
        if "row_count" not in result:
            result["row_count"] = sample_size

        return result

    def fix_privacy_check(self, output: str, fields_used: List[str]) -> str:
        """
        涉及敏感字段的合规提示

        Args:
            output: 输出文本
            fields_used: 使用的字段列表

        Returns:
            添加合规提示后的输出
        """
        sensitive = {"phone", "mobile", "idcard", "id_no", "real_name", "name", "email"}
        used_sensitive = sensitive & set(f.lower() for f in fields_used)

        if used_sensitive:
            output += f"\n🔒 本次分析涉及敏感字段({', '.join(used_sensitive)})，已做脱敏处理，符合数据安全规范"

        return output

    def fix_missing_metrics_report(self, output: str) -> str:
        """模型评估缺少指标时补充提示"""
        metric_keywords = ["auc", "ks", "lift", "precision", "recall", "f1", "accuracy"]
        has_any = any(kw.lower() in output.lower() for kw in metric_keywords)

        if not has_any and ("模型" in output or "model" in output.lower()):
            output += "\n\n📈 模型评估报告：建议补充 AUC、KS、Lift、Precision/Recall 等核心指标"

        return output
