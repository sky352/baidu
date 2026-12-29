# -*- coding: utf-8 -*-
"""
SmartCS Agent 输出校验器
对每个 Agent 的返回结果进行质量校验：
1. Schema 完整性检查（必需字段是否存在）
2. 内容质量评分（空值、过短、格式异常）
3. 幻觉指标检测（可疑模式识别）
4. 决定是否触发重试
"""
import re
from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional


@dataclass
class ValidationResult:
    """校验结果"""
    valid: bool               # 是否通过校验
    quality_score: float      # 质量评分 0.0 ~ 1.0
    issues: List[str] = field(default_factory=list)  # 发现的问题
    needs_retry: bool = False # 是否需要重试
    agent_name: str = ""


# 各 Agent 的期望输出 schema
AGENT_SCHEMAS: Dict[str, Dict[str, Any]] = {
    "paper_search": {
        "required_fields": ["status"],
        "content_fields": ["answer", "summary"],
        "expected_fields": ["papers", "total_hits"],
        "min_content_length": 20,
    },
    "paper_summary": {
        "required_fields": ["status"],
        "content_fields": ["answer", "summary"],
        "expected_fields": ["paper_id", "title"],
        "min_content_length": 20,
    },
    "paper_qa": {
        "required_fields": ["status"],
        "content_fields": ["answer", "summary"],
        "expected_fields": ["paper_id", "title", "question"],
        "min_content_length": 20,
    },
    "paper_implementation": {
        "required_fields": ["status"],
        "content_fields": ["answer", "summary"],
        "expected_fields": ["paper_id", "title", "implementation_refs"],
        "min_content_length": 20,
    },
    "paper_reproduction": {
        "required_fields": ["status"],
        "content_fields": ["answer", "summary"],
        "expected_fields": ["paper_id", "title", "reproduction_hints"],
        "min_content_length": 20,
    },
    "library_manager": {
        "required_fields": ["status", "action"],
        "content_fields": ["answer", "summary"],
        "expected_fields": ["library_items", "saved_papers"],
        "min_content_length": 10,
    },
    "citation_export": {
        "required_fields": ["status"],
        "content_fields": ["answer"],
        "expected_fields": ["citations"],
        "min_content_length": 15,
    },
    "paper_download": {
        "required_fields": ["status"],
        "content_fields": ["answer", "summary"],
        "expected_fields": ["task_id", "download_task"],
        "min_content_length": 10,
    },
    "product_inquiry": {
        "required_fields": ["status"],
        "content_fields": ["product_info", "summary", "message"],  # 至少一个应有内容
        "min_content_length": 20,
    },
    "order_query": {
        "required_fields": ["status"],
        "content_fields": ["answer", "result", "content"],
        "min_content_length": 10,
    },
    "complaint_handling": {
        "required_fields": ["status"],
        "content_fields": ["solution", "response", "summary"],
        "expected_fields": ["complaint_type", "priority"],
        "min_content_length": 30,
    },
    "faq_knowledge": {
        "required_fields": ["status"],
        "content_fields": ["answer", "content"],
        "min_content_length": 15,
    },
    "feedback_collection": {
        "required_fields": ["status"],
        "content_fields": ["response", "summary"],
        "expected_fields": ["feedback_type", "sentiment"],
        "min_content_length": 10,
    },
    "user_profile": {
        "required_fields": ["status"],
        "content_fields": ["answer", "result", "preferences"],
        "min_content_length": 5,
    },
}

# 幻觉/低质量指标模式
HALLUCINATION_PATTERNS = [
    (re.compile(r"作为一个(AI|人工智能|语言模型)"), "AI自我指称"),
    (re.compile(r"我无法(确定|确认|访问|获取)"), "无法回答声明"),
    (re.compile(r"抱歉.{0,5}(我不|无法|没有)"), "道歉式拒绝"),
    (re.compile(r"根据我的训练数据"), "训练数据引用"),
    (re.compile(r"截至\d{4}年"), "知识截止声明"),
    (re.compile(r"请注意.{0,10}(虚构|编造|仅供参考)"), "虚构声明"),
]

# 格式异常模式
FORMAT_ISSUES = [
    (re.compile(r"```json\s*\{"), "输出包含未解析的JSON代码块"),
    (re.compile(r'\\n|\\t|\\r'), "包含转义字符"),
    (re.compile(r"\{\s*\}"), "空JSON对象"),
    (re.compile(r"\[\s*\]"), "空JSON数组"),
]


class OutputValidator:
    """
    Agent 输出质量校验器

    用法：
    1. Agent 返回结果后调用 validate()
    2. 如果 needs_retry == True，重新调用 Agent（最多 max_retries 次）
    3. 最终结果附带 quality_score
    """

    def __init__(self, min_quality_score: float = 0.6, max_retries: int = 2, enabled: bool = True):
        self.min_quality_score = min_quality_score
        self.max_retries = max_retries
        self.enabled = enabled

    def validate(self, agent_name: str, output_data: Dict[str, Any]) -> ValidationResult:
        """
        校验 Agent 输出

        Args:
            agent_name: Agent 名称
            output_data: Agent 的输出数据（已解析为 dict）

        Returns:
            ValidationResult
        """
        if not self.enabled:
            return ValidationResult(valid=True, quality_score=1.0, agent_name=agent_name)

        issues = []
        score = 1.0

        schema = AGENT_SCHEMAS.get(agent_name)
        if not schema:
            # 未定义 schema 的 agent，只做基础检查
            return self._basic_check(agent_name, output_data)

        # 1. 必需字段检查
        for field_name in schema.get("required_fields", []):
            if field_name not in output_data:
                issues.append(f"缺少必需字段: {field_name}")
                score -= 0.3

        # 2. 状态检查
        status = output_data.get("status", "")
        if status == "error":
            error_msg = output_data.get("error", "未知错误")
            issues.append(f"Agent 返回错误: {error_msg}")
            score -= 0.5

        # 3. 内容字段检查（至少一个有内容）
        content_fields = schema.get("content_fields", [])
        has_content = False
        content_text = ""
        for cf in content_fields:
            value = output_data.get(cf)
            # 递归查找 data.field
            if not value and "data" in output_data and isinstance(output_data["data"], dict):
                value = output_data["data"].get(cf)
            if value:
                has_content = True
                if isinstance(value, str):
                    content_text = value
                elif isinstance(value, list) and value:
                    content_text = str(value[0])
                break

        if not has_content and status != "error":
            issues.append("所有内容字段均为空")
            score -= 0.4

        # 4. 内容长度检查
        min_len = schema.get("min_content_length", 0)
        if content_text and len(content_text) < min_len:
            issues.append(f"内容过短（{len(content_text)} < {min_len}字符）")
            score -= 0.2

        # 5. 期望字段检查（有最好，没有扣少量分）
        for ef in schema.get("expected_fields", []):
            if ef not in output_data:
                issues.append(f"缺少期望字段: {ef}")
                score -= 0.1

        # 6. 幻觉检测
        if content_text:
            hallucination_issues = self._detect_hallucination(content_text)
            issues.extend(hallucination_issues)
            score -= len(hallucination_issues) * 0.15

        # 7. 格式异常
        if content_text:
            format_issues = self._check_format(content_text)
            issues.extend(format_issues)
            score -= len(format_issues) * 0.1

        score = max(0.0, min(1.0, score))
        needs_retry = score < self.min_quality_score and status != "error"

        return ValidationResult(
            valid=score >= self.min_quality_score,
            quality_score=round(score, 2),
            issues=issues,
            needs_retry=needs_retry,
            agent_name=agent_name,
        )

    def _basic_check(self, agent_name: str, output_data: Dict[str, Any]) -> ValidationResult:
        """基础检查（无 schema 的 agent）"""
        issues = []
        score = 1.0

        if not output_data:
            return ValidationResult(
                valid=False, quality_score=0.0,
                issues=["输出为空"], needs_retry=True,
                agent_name=agent_name,
            )

        if output_data.get("status") == "error":
            issues.append(f"错误: {output_data.get('error', '未知')}")
            score -= 0.5

        # 检查是否有任何有意义的内容
        content_keys = ["answer", "content", "result", "summary", "message", "response", "data"]
        has_content = any(output_data.get(k) for k in content_keys)
        if not has_content:
            issues.append("无有效内容")
            score -= 0.3

        score = max(0.0, score)
        return ValidationResult(
            valid=score >= self.min_quality_score,
            quality_score=round(score, 2),
            issues=issues,
            needs_retry=score < self.min_quality_score,
            agent_name=agent_name,
        )

    def _detect_hallucination(self, text: str) -> List[str]:
        """检测幻觉指标"""
        issues = []
        for pattern, desc in HALLUCINATION_PATTERNS:
            if pattern.search(text):
                issues.append(f"幻觉指标: {desc}")
        return issues

    def _check_format(self, text: str) -> List[str]:
        """检查格式异常"""
        issues = []
        for pattern, desc in FORMAT_ISSUES:
            if pattern.search(text):
                issues.append(f"格式问题: {desc}")
        return issues

    def format_report(self, result: ValidationResult) -> str:
        """格式化校验报告"""
        status = "✓ 通过" if result.valid else "✗ 未通过"
        lines = [
            f"[{result.agent_name}] 质量校验: {status} (评分: {result.quality_score:.0%})"
        ]
        if result.issues:
            for issue in result.issues:
                lines.append(f"  ⚠ {issue}")
        if result.needs_retry:
            lines.append(f"  → 建议重试")
        return "\n".join(lines)
