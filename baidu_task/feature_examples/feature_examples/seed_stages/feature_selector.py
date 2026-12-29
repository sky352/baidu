"""Development wrapper for the canonical frozen selector implementation.

The ML executor injects the exact canonical source into every generated
candidate project as ``feature_selector.py``. This wrapper keeps the seed
workflow runnable before that injection occurs.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
from pathlib import Path


def _load_canonical_module():
    source_path = os.environ.get(
        "FEATURE_SELECTOR_SOURCE_PATH",
        "/home/qianxiyu/task/LoongFlow/.claude/skills/"
        "feature-selector-governance/scripts/selector_engine.py",
    )
    source_path = Path(source_path).expanduser().resolve()
    spec = importlib.util.spec_from_file_location(
        "_canonical_feature_selector", source_path
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load frozen selector source: {source_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, source_path


_MODULE, _SOURCE_PATH = _load_canonical_module()
FrozenFeatureSelector = _MODULE.FrozenFeatureSelector
DEFAULT_POLICY = _MODULE.DEFAULT_POLICY
policy_hash = _MODULE.policy_hash


def source_hash() -> str:
    """Return the SHA-256 hash of the exact canonical selector source."""

    digest = hashlib.sha256(_SOURCE_PATH.read_bytes()).hexdigest()
    return "sha256:" + digest
