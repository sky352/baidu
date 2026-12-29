---
name: ask-faq
description: Use this skill when the user asks questions about policies, rules, membership, payment, shipping, or after-sales service. Triggers when user asks "退货政策", "保修", "会员权益", "支付方式", "配送", "售后". This skill uses RAGKnowledgeAgent to retrieve answers from the customer service knowledge base.
---

# FAQ Knowledge Base (FAQ知识库问答)

回答用户关于退换货政策、保修、会员、支付、配送、售后等问题，使用 **RAGKnowledgeAgent** 从本地知识库检索并生成答案。

## When to Use

- 用户问「退货政策是什么」「保修多久」「会员有什么权益」等
- 需要基于企业知识文档回答时

## Agent

- **RAGKnowledgeAgent** (`script/agent.py`)
- 使用 **model 对象**（非 model_config_name）
- **异步**：`reply()` 为 `async`，需 `await`

## 初始化

首次使用前需执行：`python .claude/skills/ask-faq/script/init_knowledge_base.py`

## 返回格式

- `status`: `"success"` 或 `"no_knowledge"`
- `answer`: 自然语言答案
- `retrieved_documents`: 列表，每项含 `content`, `metadata`
- `query`: 用户问题

## 知识库

- 路径：`data/rag_knowledge/`（Milvus Lite）
- 源文档：`.claude/skills/ask-faq/data/documents/`，共 6 类（退换货、保修、会员、支付、配送、售后）

## 回答生成指南

【回答要求】
1. 必须严格基于知识库中的信息进行回答，严禁编造。
2. 如果检索到的知识库信息与问题无关，或者信息不足以回答问题，请直接回答"知识库中没有相关信息"。
3. 回答要准确、简洁、有条理。
4. 如果有多个相关信息，可以分点说明。

请直接给出答案。
