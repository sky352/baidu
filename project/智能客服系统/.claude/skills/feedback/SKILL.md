---
name: feedback
description: Use this skill when the user provides feedback, evaluations, suggestions, or satisfaction ratings. Triggers when user says "我觉得", "建议", "评价", "满意", "不满意", "服务很好", "服务很差". This skill uses FeedbackAgent to extract feedback type, sentiment, and satisfaction level.
---

# Feedback Collection (反馈收集)

收集用户反馈，包括提取反馈类型、情感倾向、满意度，并存入互动记录。使用 **FeedbackAgent**。

## When to Use

- 用户说「我觉得服务很好」「建议改进XX」「给个好评」「不满意」等

## Agent

- **FeedbackAgent** (`script/agent.py`)
- 入参：**model**、**memory_manager**（用于保存反馈记录）
- **异步**：`reply()` 为 `async`，需 `await`

## 返回格式

- `status`: `"success"` 或 `"error"`
- `feedback_type`: 反馈类型（建议/表扬/不满/评价）
- `sentiment`: 情感倾向（positive/negative/neutral）
- `satisfaction`: 满意度（1-5）
- `summary`: 反馈摘要
- `response`: 对用户反馈的回复

## 反馈提取规则

【反馈分类】
1. **表扬** (praise): 用户表达满意、感谢
2. **建议** (suggestion): 用户提出改进建议
3. **不满** (dissatisfaction): 用户表达不满但非投诉
4. **评价** (evaluation): 用户对产品/服务的客观评价

【情感分析】
- **positive**: 正面情感（满意、感谢、推荐）
- **negative**: 负面情感（不满、失望、差评）
- **neutral**: 中性情感（客观描述、建议）

【输出格式】(严格JSON)
{
    "feedback_type": "praise",
    "sentiment": "positive",
    "satisfaction": 5,
    "summary": "反馈摘要",
    "response": "感谢您的反馈..."
}
