---
name: complaint
description: Use this skill when the user reports issues, wants to return/exchange products, or files complaints. Triggers when user says "我要退货", "产品有问题", "投诉", "质量问题", "要求赔偿". This skill uses ComplaintAgent to classify complaints, set priority, and generate resolution plans.
---

# Complaint Handling (投诉处理)

处理用户投诉，包括分类（质量/服务/物流/退款）、定优先级、生成解决方案。使用 **ComplaintAgent**。

## When to Use

- 用户说「我要退货」「产品有问题」「投诉」「质量问题」等

## Agent

- **ComplaintAgent** (`script/agent.py`)
- 入参：**model**、**memory_manager**（可选，用于查看历史投诉和订单）
- **异步**：`reply()` 为 `async`，需 `await`

## 返回格式

- `status`: `"success"` 或 `"error"`
- `complaint_type`: 投诉类型（质量/服务/物流/退款）
- `priority`: 优先级（高/中/低）
- `solution`: 解决方案
- `summary`: 投诉摘要

## 投诉处理规则

【投诉分类】
1. **质量问题** (quality): 产品损坏、功能异常、与描述不符
2. **服务问题** (service): 客服态度差、响应慢、信息错误
3. **物流问题** (logistics): 配送延迟、包裹损坏、发错货
4. **退款问题** (refund): 退款未到账、退款金额错误、拒绝退款

【优先级定级】
- **高** (high): 涉及人身安全、大额损失（>500元）、媒体曝光风险
- **中** (medium): 一般质量问题、配送延迟、首次投诉
- **低** (low): 建议性反馈、小额纠纷（<50元）、非紧急

【输出格式】(严格JSON)
{
    "complaint_type": "quality",
    "priority": "high",
    "solution": "详细的解决方案...",
    "summary": "投诉摘要",
    "next_steps": ["步骤1", "步骤2"]
}
