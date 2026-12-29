---
name: paper-search
description: Use this skill when the user wants to search papers by topic, model, author, venue, or year. Triggers on queries such as "帮我找RAG论文", "检索LoRA相关论文", "Transformer有哪些经典论文".
---

# Paper Search

Search the local paper catalog and return the most relevant papers with short summaries.

## When to Use

- The user asks to find papers by topic, title, author, venue, or year
- The user wants a shortlist of candidate papers before downloading or summarizing

## Agent

- `PaperSearchAgent` in `script/agent.py`
- Uses the local `PaperDB`

## Return Format

- `status`
- `query`
- `answer`
- `papers`
- `total_hits`
