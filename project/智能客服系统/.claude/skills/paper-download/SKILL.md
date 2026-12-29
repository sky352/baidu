---
name: paper-download
description: Use this skill when the user wants to create a paper download task, mark a paper for later download, or inspect the download queue.
---

# Paper Download

Create lightweight download tasks for later execution.

## When to Use

- The user asks to download a paper
- The user wants to queue a paper for later retrieval
- The user asks about pending download tasks

## Agent

- `PaperDownloadAgent` in `script/agent.py`

## Return Format

- `status`
- `task_id`
- `answer`
- `download_task`
