---
name: product-inquiry
description: Use this skill when the user asks about products, features, prices, comparisons, or recommendations. Triggers when user asks "有什么新品", "XX多少钱", "XX和YY有什么区别", "推荐一下". This skill uses ProductInquiryAgent to search product information via web search and LLM summary.
---

# Product Inquiry (产品咨询)

回答用户关于产品功能、价格、对比、推荐等问题，使用 **ProductInquiryAgent** 通过 DuckDuckGo 搜索产品信息并结合 LLM 生成摘要。

## When to Use

- 用户问「有什么新品推荐」「XX多少钱」「XX和YY有什么区别」等
- 需要查询产品相关信息时

## Agent

- **ProductInquiryAgent** (`script/agent.py`)
- 使用 **model 对象**（非 model_config_name）
- **异步**：`reply()` 为 `async`，需 `await`

## 返回格式

- `status`: `"success"` 或 `"error"`
- `query`: 用户问题
- `product_info`: 产品信息摘要
- `sources`: 参考来源列表

## 回答生成指南

【回答要求】
1. 基于搜索结果提供产品信息摘要
2. 如果涉及价格，注明信息来源和时效性
3. 对比类问题要分点对比，清晰明了
4. 推荐类问题要基于用户需求给出建议
5. 回答要准确、客观、有条理
