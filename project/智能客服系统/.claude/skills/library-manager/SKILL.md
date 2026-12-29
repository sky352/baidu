---
name: library-manager
description: Use this skill when the user wants to save papers into a personal library, view the saved library, or keep lightweight notes about a paper.
---

# Library Manager

Manage the user's saved paper library and notes.

## When to Use

- The user asks to save a paper
- The user asks to view the saved library
- The user wants to keep a short note

## Agent

- `LibraryManagerAgent` in `script/agent.py`

## Return Format

- `status`
- `action`
- `answer`
- `library_items`
