---
name: citation-export
description: Use this skill when the user asks for citation formats such as BibTeX, APA, or GB/T 7714 for a selected paper.
---

# Citation Export

Generate lightweight citation strings for a selected paper.

## When to Use

- The user asks for BibTeX
- The user asks for APA or GB/T citation
- The user wants a ready-to-copy reference entry

## Agent

- `CitationExportAgent` in `script/agent.py`

## Return Format

- `status`
- `paper_id`
- `answer`
- `citations`
