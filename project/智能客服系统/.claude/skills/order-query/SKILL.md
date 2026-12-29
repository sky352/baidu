---
name: order-query
description: Use this skill when the user asks about their orders, delivery status, shipping, or logistics. Triggers when user asks "我的订单到哪了", "订单状态", "什么时候发货", "查询物流". This skill uses OrderQueryAgent to query interaction_history for order records.
---

# Order Query (订单查询)

查询用户的订单记录和物流状态，使用 **OrderQueryAgent** 从长期记忆的互动历史中检索订单信息。

## When to Use

- 用户问「我的订单到哪了」「订单状态」「什么时候发货」等

## Agent

- **OrderQueryAgent** (`script/agent.py`)
- 入参：**model**、**memory_manager**（必选）
- **异步**：`reply()` 为 `async`，需 `await`

## 返回格式

- `status`: `"success"` 或 `"error"`
- `query`: 用户问题
- `answer`: 基于记忆的自然语言回答
- `order_records`: 相关订单记录

## 回答指南

【回答要求】
1. 直接基于互动历史中的订单记录回答问题
2. 如果记录中没有相关信息，诚实说明"暂无相关订单记录"
3. 回答要自然、准确、有条理
4. 如果有多条记录，按时间顺序列举
