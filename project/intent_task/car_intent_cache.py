#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Cache backends for car intent inference.

The on-demand inference path uses a base pickle plus an append-only JSONL
 delta. The resident service uses SQLite so multiple workers can share cache
updates safely.
"""
import json
import os
import pickle
import sqlite3
import time
from typing import Any, Dict, Iterable, Optional, Tuple


CACHE_PATH = os.getenv(
    "CAR_INTENT_CACHE_PATH",
    os.path.join(os.path.dirname(__file__), "car_intent_query_cache.pkl"),
)
CACHE_DELTA_PATH = os.getenv("CAR_INTENT_CACHE_DELTA_PATH", f"{CACHE_PATH}.delta.jsonl")
CACHE_SAVE_INTERVAL = int(os.getenv("CAR_INTENT_CACHE_SAVE_INTERVAL", "0"))
CACHE_COMPACT_DELTA_THRESHOLD = int(os.getenv("CAR_INTENT_CACHE_COMPACT_DELTA_THRESHOLD", "200000"))
CACHE_DB_PATH = os.getenv("CAR_INTENT_CACHE_DB_PATH", os.path.splitext(CACHE_PATH)[0] + ".db")
CACHE_SQLITE_TIMEOUT = float(os.getenv("CAR_INTENT_CACHE_SQLITE_TIMEOUT", "30"))
CACHE_SQLITE_IN_CHUNK = int(os.getenv("CAR_INTENT_CACHE_SQLITE_IN_CHUNK", "900"))
CACHE_ENABLED = os.getenv("CAR_INTENT_CACHE_ENABLED", "1").strip().lower() not in {"0", "false", "no", "off"}


def normalize_cache_query(query: str) -> str:
    """Normalize a query for use as a cache key."""
    return (query or "").strip()


def open_cache_db(db_path: str = CACHE_DB_PATH) -> sqlite3.Connection:
    """Open or create the shared SQLite cache in WAL mode."""
    cache_dir = os.path.dirname(os.path.abspath(db_path))
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
    conn = sqlite3.connect(db_path, timeout=CACHE_SQLITE_TIMEOUT, check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute(
        "CREATE TABLE IF NOT EXISTS query_cache("
        "query TEXT PRIMARY KEY, value TEXT NOT NULL, updated_at REAL)"
    )
    return conn


def sqlite_batch_get(conn: sqlite3.Connection, keys: Iterable[str]) -> Dict[str, Dict[str, Any]]:
    """Read cache values for unique non-empty keys in bounded chunks."""
    result: Dict[str, Dict[str, Any]] = {}
    uniq = [key for key in dict.fromkeys(keys) if key]
    for index in range(0, len(uniq), CACHE_SQLITE_IN_CHUNK):
        part = uniq[index:index + CACHE_SQLITE_IN_CHUNK]
        qmarks = ",".join("?" * len(part))
        rows = conn.execute(
            f"SELECT query, value FROM query_cache WHERE query IN ({qmarks})", part
        ).fetchall()
        for query, value in rows:
            try:
                parsed = json.loads(value)
            except Exception:
                continue
            if isinstance(parsed, dict):
                result[query] = parsed
    return result


def sqlite_upsert(conn: sqlite3.Connection, items: Iterable[Tuple[str, Dict[str, Any]]]) -> int:
    """Insert or update cache values in one transaction."""
    now = time.time()
    rows = [
        (query, json.dumps(value, ensure_ascii=False, separators=(",", ":")), now)
        for query, value in items
        if query and isinstance(value, dict)
    ]
    if not rows:
        return 0
    with conn:
        conn.executemany(
            "INSERT INTO query_cache(query, value, updated_at) VALUES(?,?,?) "
            "ON CONFLICT(query) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at",
            rows,
        )
    return len(rows)


def sqlite_count(conn: sqlite3.Connection) -> int:
    """Return the number of entries in the SQLite cache."""
    try:
        return conn.execute("SELECT COUNT(*) FROM query_cache").fetchone()[0]
    except Exception:
        return 0


def _print_timing(stage: str, elapsed_sec: float, **fields: Any) -> None:
    """Print a structured timing record for a cache operation."""
    details = " ".join(f"{key}={value}" for key, value in fields.items() if value is not None)
    line = f"[TIMING] stage={stage} elapsed_sec={elapsed_sec:.3f}"
    if details:
        line = f"{line} {details}"
    print(line, flush=True)


def query_cache_delta_path(cache_path: str) -> str:
    """Return the JSONL delta path associated with a pickle cache."""
    if os.path.abspath(cache_path) == os.path.abspath(CACHE_PATH):
        return CACHE_DELTA_PATH
    return f"{cache_path}.delta.jsonl"


def load_query_cache_raw(
    cache_path: str,
    *,
    delta_path: Optional[str] = None,
    respect_enabled: bool = True,
) -> Tuple[Dict[str, Dict[str, Any]], int]:
    """Load a pickle base and replay its JSONL delta."""
    total_t0 = time.time()
    if respect_enabled and not CACHE_ENABLED:
        return {}, 0

    cache: Dict[str, Dict[str, Any]] = {}
    if os.path.exists(cache_path):
        try:
            base_t0 = time.time()
            with open(cache_path, "rb") as file_obj:
                loaded_cache = pickle.load(file_obj)
            raw_entries = len(loaded_cache) if isinstance(loaded_cache, dict) else 0
            if isinstance(loaded_cache, dict):
                filter_t0 = time.time()
                cache = {str(key): value for key, value in loaded_cache.items() if isinstance(value, dict)}
                _print_timing(
                    "cache_base_filter",
                    time.time() - filter_t0,
                    raw_entries=raw_entries,
                    entries=len(cache),
                )
            base_size = os.path.getsize(cache_path) if os.path.exists(cache_path) else 0
            _print_timing(
                "cache_base_load",
                time.time() - base_t0,
                path=cache_path,
                bytes=base_size,
                entries=len(cache),
            )
            print(f"[CACHE] loaded base | path={cache_path} | entries={len(cache)}", flush=True)
        except Exception as exc:
            print(f"[CACHE_WARN] load base failed | path={cache_path} | err={repr(exc)}", flush=True)
    else:
        print(f"[CACHE] base not found | path={cache_path}", flush=True)

    resolved_delta_path = delta_path or query_cache_delta_path(cache_path)
    delta_entries = 0
    if os.path.exists(resolved_delta_path):
        try:
            delta_t0 = time.time()
            with open(resolved_delta_path, "r", encoding="utf-8") as file_obj:
                for line in file_obj:
                    line = line.strip()
                    if not line:
                        continue
                    item = json.loads(line)
                    if not isinstance(item, dict):
                        continue
                    query = str(item.get("query") or "").strip()
                    value = item.get("value")
                    if query and isinstance(value, dict):
                        cache[query] = value
                        delta_entries += 1
            delta_size = os.path.getsize(resolved_delta_path) if os.path.exists(resolved_delta_path) else 0
            _print_timing(
                "cache_delta_load",
                time.time() - delta_t0,
                path=resolved_delta_path,
                bytes=delta_size,
                delta_entries=delta_entries,
                entries=len(cache),
            )
            print(
                f"[CACHE] loaded delta | path={resolved_delta_path} | "
                f"delta_entries={delta_entries} | entries={len(cache)}",
                flush=True,
            )
        except Exception as exc:
            print(
                f"[CACHE_WARN] load delta failed | path={resolved_delta_path} | err={repr(exc)}",
                flush=True,
            )
    _print_timing(
        "cache_load_total",
        time.time() - total_t0,
        entries=len(cache),
        delta_entries=delta_entries,
    )
    return cache, delta_entries


def load_query_cache(cache_path: str = CACHE_PATH) -> Dict[str, Dict[str, Any]]:
    """Load the pickle cache and compact it when the delta reaches the threshold."""
    cache, delta_entries = load_query_cache_raw(cache_path)
    if (
        CACHE_ENABLED
        and CACHE_COMPACT_DELTA_THRESHOLD > 0
        and delta_entries >= CACHE_COMPACT_DELTA_THRESHOLD
    ):
        delta_path = query_cache_delta_path(cache_path)
        print(
            f"[CACHE] compact triggered on load | delta_entries={delta_entries} "
            f">= threshold={CACHE_COMPACT_DELTA_THRESHOLD}",
            flush=True,
        )
        compact_query_cache_from_memory(cache, cache_path, delta_path, delta_entries)
    return cache


def save_query_cache(cache: Dict[str, Dict[str, Any]], cache_path: str) -> bool:
    """Atomically save cache entries to a pickle file."""
    if not CACHE_ENABLED:
        return False
    try:
        cache_dir = os.path.dirname(os.path.abspath(cache_path))
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)
        tmp_path = f"{cache_path}.tmp"
        with open(tmp_path, "wb") as file_obj:
            pickle.dump(cache, file_obj, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp_path, cache_path)
        print(f"[CACHE] saved base | path={cache_path} | entries={len(cache)}", flush=True)
        return True
    except Exception as exc:
        print(f"[CACHE_WARN] save base failed | path={cache_path} | err={repr(exc)}", flush=True)
        return False


def compact_query_cache_from_memory(
    merged_cache: Dict[str, Dict[str, Any]],
    cache_path: str,
    delta_path: str,
    delta_entries: int,
) -> bool:
    """Write merged base and delta data to pickle, then clear the delta."""
    t0 = time.time()
    if not save_query_cache(merged_cache, cache_path):
        print(f"[CACHE_WARN] compact skipped, base save failed | path={cache_path}", flush=True)
        return False
    try:
        open(delta_path, "w", encoding="utf-8").close()
    except Exception as exc:
        print(f"[CACHE_WARN] compact clear delta failed | path={delta_path} | err={repr(exc)}", flush=True)
        return False
    _print_timing(
        "cache_compact",
        time.time() - t0,
        base=cache_path,
        delta=delta_path,
        merged_entries=len(merged_cache),
        delta_entries=delta_entries,
    )
    print(
        f"[CACHE] compacted | base={cache_path} | entries={len(merged_cache)} | "
        f"merged_delta={delta_entries} | delta cleared",
        flush=True,
    )
    return True


def compact_query_cache(cache_path: str = CACHE_PATH) -> bool:
    """Merge the pickle base and delta, then clear the delta."""
    if not CACHE_ENABLED:
        print("[CACHE] compact skipped, cache disabled", flush=True)
        return False
    delta_path = query_cache_delta_path(cache_path)
    if not os.path.exists(delta_path) or os.path.getsize(delta_path) == 0:
        print(f"[CACHE] compact skipped, empty delta | path={delta_path}", flush=True)
        return False
    merged_cache, delta_entries = load_query_cache_raw(cache_path)
    if delta_entries <= 0:
        print(f"[CACHE] compact skipped, no delta entries | path={delta_path}", flush=True)
        return False
    return compact_query_cache_from_memory(merged_cache, cache_path, delta_path, delta_entries)


def append_query_cache_delta(
    delta: Dict[str, Dict[str, Any]],
    cache_path: str = CACHE_PATH,
) -> None:
    """Append cache updates to the JSONL delta file."""
    if not CACHE_ENABLED or not delta:
        return
    delta_path = query_cache_delta_path(cache_path)
    t0 = time.time()
    written = 0
    try:
        cache_dir = os.path.dirname(os.path.abspath(delta_path))
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)
        with open(delta_path, "a", encoding="utf-8") as file_obj:
            for query, value in delta.items():
                if not query or not isinstance(value, dict):
                    continue
                file_obj.write(
                    json.dumps(
                        {"query": query, "value": value},
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                )
                file_obj.write("\n")
                written += 1
        delta_size = os.path.getsize(delta_path) if os.path.exists(delta_path) else 0
        _print_timing(
            "cache_delta_append",
            time.time() - t0,
            path=delta_path,
            entries=written,
            bytes=delta_size,
        )
        print(f"[CACHE] appended delta | path={delta_path} | entries={written}", flush=True)
    except Exception as exc:
        print(f"[CACHE_WARN] append delta failed | path={delta_path} | err={repr(exc)}", flush=True)


# Compatibility aliases for existing callers during the module split.
_normalize_cache_query = normalize_cache_query
_load_query_cache_raw = load_query_cache_raw
_load_query_cache = load_query_cache
_query_cache_delta_path = query_cache_delta_path
_save_query_cache = save_query_cache
_compact_query_cache_from_memory = compact_query_cache_from_memory
_append_query_cache_delta = append_query_cache_delta
