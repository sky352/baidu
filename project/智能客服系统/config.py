"""Configuration for the paper assistant skeleton."""

import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def _env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


def _path_env(name: str, default: str) -> str:
    value = _env(name, default)
    if os.path.isabs(value):
        return value
    return os.path.join(BASE_DIR, value)


LLM_CONFIG = {
    "api_key": _env("ARK_API_KEY"),
    "model_name": _env("ARK_MODEL_NAME", "doubao-seed-1-6-flash-250828"),
    "base_url": _env("ARK_BASE_URL", "https://ark.cn-beijing.volces.com/api/v3"),
    "temperature": float(_env("ARK_TEMPERATURE", "0.3")),
    "max_tokens": int(_env("ARK_MAX_TOKENS", "4096")),
}

SYSTEM_CONFIG = {
    "enable_llm": _env("ENABLE_LLM", "true").lower() not in {"0", "false", "no"},
    "log_level": _env("LOG_LEVEL", "INFO"),
    "max_retries": 3,
    "timeout": 60,
}

RAG_CONFIG = {
    "embedding_model": _path_env("EMBEDDING_MODEL_PATH", "data/models/bge-small-zh-v1.5"),
}

ROUTING_CONFIG = {
    "fast_path_enabled": True,
    "intent_confidence_floor": 0.2,
    "clarification_threshold": 0.7,
    "clarification_gap_threshold": 0.1,
    "flow_trigger_threshold": 0.85,
}

MEMORY_CONFIG = {
    "retrieval_limit": 4,
    "summary_enabled": True,
    "summary_max_messages": 40,
    "summary_fallback_only": True,
}

RESILIENCE_CONFIG = {
    "max_retries": 3,
    "retry_base_delay_sec": 1.0,
    "retry_max_delay_sec": 15.0,
    "circuit_failure_threshold": 5,
    "circuit_recovery_timeout_sec": 60.0,
    "circuit_half_open_successes": 2,
    "health_check_timeout_sec": 10.0,
}

PAPER_CONFIG = {
    "paper_db_path": _path_env("PAPER_DB_PATH", "data/papers.db"),
    "default_search_limit": int(_env("PAPER_SEARCH_LIMIT", "8")),
    "library_limit": int(_env("PAPER_LIBRARY_LIMIT", "20")),
}

DOWNLOAD_CONFIG = {
    "download_task_db_path": _path_env("DOWNLOAD_TASK_DB_PATH", "data/download_tasks.db"),
    "download_dir": _path_env("PAPER_DOWNLOAD_DIR", "data/papers"),
    "auto_download": _env("PAPER_AUTO_DOWNLOAD", "false").lower() in {"1", "true", "yes"},
    "connect_timeout_sec": float(_env("PAPER_DOWNLOAD_CONNECT_TIMEOUT", "10")),
    "read_timeout_sec": float(_env("PAPER_DOWNLOAD_READ_TIMEOUT", "60")),
    "max_pdf_bytes": int(_env("PAPER_DOWNLOAD_MAX_BYTES", str(50 * 1024 * 1024))),
    "max_retries": int(_env("PAPER_DOWNLOAD_MAX_RETRIES", "2")),
}

SOURCE_CONFIG = {
    "contact_email": _env("PAPER_SOURCE_EMAIL"),
    "openalex_api_key": _env("OPENALEX_API_KEY"),
    "user_agent": _env("PAPER_USER_AGENT", "SmartPaperAssistant/0.1 (+https://local-agent)"),
    "external_search_enabled": _env("PAPER_EXTERNAL_SEARCH", "true").lower() in {"1", "true", "yes"},
    "allow_landing_page_fetch": _env("ALLOW_LANDING_PAGE_FETCH", "true").lower() in {"1", "true", "yes"},
    "allow_crossref_links": _env("ALLOW_CROSSREF_LINKS", "true").lower() in {"1", "true", "yes"},
}

# Compatibility placeholders for legacy modules not yet migrated.
SLA_CONFIG = {"urgent": 4, "high": 12, "normal": 24, "low": 72}
TIER_CONFIG = {
    "normal": {"priority_boost": 0, "free_return": False, "dedicated_service": False, "display": "普通用户"}
}

TRACING_CONFIG = {
    "enabled": True,
    "max_traces": 100,
}

VALIDATION_CONFIG = {
    "enabled": True,
    "min_quality_score": 0.6,
    "max_retries": 2,
}

IMPLEMENTATION_CONFIG = {
    "enabled": _env("ENABLE_IMPLEMENTATION_INDEX", "true").lower() in {"1", "true", "yes"},
    "repo_root": _env(
        "IMPLEMENTATION_REPO_ROOT",
        "/home/qianxiyu/annotated_deep_learning_paper_implementations",
    ),
}
