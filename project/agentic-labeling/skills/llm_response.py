"""Helpers for reading provider-compatible Anthropic responses."""
from __future__ import annotations

from typing import Any


def response_block_types(response: Any) -> list[str]:
    """Return provider block types for diagnostics."""
    result: list[str] = []
    for block in getattr(response, "content", None) or []:
        if isinstance(block, dict):
            block_type = block.get("type")
        else:
            block_type = getattr(block, "type", None)
        result.append(str(block_type or type(block).__name__))
    return result


def response_stop_reason(response: Any) -> str | None:
    """Return the provider stop reason when it is exposed."""
    value = getattr(response, "stop_reason", None)
    if value is None and isinstance(response, dict):
        value = response.get("stop_reason")
    return str(value) if value is not None else None


def extract_response_text(response: Any) -> str:
    """Return visible text from all response blocks.

    Anthropic-compatible providers may prepend a ThinkingBlock before the
    final TextBlock.  Never assume ``response.content[0].text`` exists.
    """
    chunks: list[str] = []
    for block in getattr(response, "content", None) or []:
        text = getattr(block, "text", None)
        if isinstance(text, str) and text:
            chunks.append(text)
        elif isinstance(block, dict) and isinstance(block.get("text"), str):
            chunks.append(block["text"])
    return "\n".join(chunks).strip()
