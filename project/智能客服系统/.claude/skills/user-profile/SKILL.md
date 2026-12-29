---
name: user-profile
description: Use this skill when the user asks about their history, preferences, past interactions, or wants to update their profile. Triggers when user asks "我之前投诉过什么", "我的偏好", "我的历史记录", "我喜欢XX", "我搬家到XX". This skill uses UserProfileAgent to query and update user profile data.
---

# User Profile (用户画像)

查询用户画像（互动历史、偏好）或更新用户偏好。使用 **UserProfileAgent**。

## When to Use

- 用户问「我之前投诉过什么」「我的偏好是什么」「我的历史记录」等（查询模式）
- 用户说「我喜欢XX」「我搬家到XX了」等（更新模式）

## Agent

- **UserProfileAgent** (`script/agent.py`)
- 入参：**model**、**memory_manager**（必选）
- **异步**：`reply()` 为 `async`，需 `await`

## 行为

### 查询模式
- 查询互动历史（投诉/订单/反馈记录）
- 查询用户偏好设置
- 查询历史对话摘要

### 更新模式
- **append**：识别「还」「也」等，在已有列表上追加
- **replace**：识别「搬家到」「改成」等，覆盖原值
- 偏好类型：`product_preference`, `brand_preference`, `contact_preference`, `address` 等

## 返回格式

查询模式：
- `status`: `"success"`
- `mode`: `"query"`
- `query`: 用户问题
- `answer`: 自然语言回答

更新模式：
- `status`: `"success"`
- `mode`: `"update"`
- `preferences`: `[{"type": "...", "value": "...", "action": "append|replace"}]`
- `has_preferences`: bool

## 偏好提取规则

【追加（append）】关键词：「还」「也」「另外」「以及」
【覆盖（replace）】关键词：「搬家到」「改成」「现在是」「换成」

【输出格式】(严格JSON)
{
    "mode": "update",
    "preferences": [
        {"type": "brand_preference", "value": "苹果", "action": "append"}
    ],
    "has_preferences": true
}
