#!/usr/bin/env python3
"""把现有 query cache（base pkl + delta jsonl）一次性迁移到 SQLite。

用法:
    python migrate_cache_to_sqlite.py \
        --pkl  /ssd3/qianxiyu/project/intent_task/car_intent_query_cache.pkl \
        --db   /ssd3/qianxiyu/project/intent_task/car_intent_query_cache.db

说明:
    - 读 base pkl，再 replay delta jsonl（与服务加载逻辑一致，delta 覆盖 base）
    - 批量写入 SQLite（WAL 模式），query 为主键，value 存 JSON 字符串
    - 迁移是"只读源 + 新建 db"，不修改原 pkl / delta，可反复执行
"""
import argparse
import os
import time

from car_intent_cache import load_query_cache_raw, open_cache_db, sqlite_count, sqlite_upsert


def _load_pkl_plus_delta(pkl_path: str):
    cache, delta_n = load_query_cache_raw(
        pkl_path,
        delta_path=f"{pkl_path}.delta.jsonl",
        respect_enabled=False,
    )
    print(f"[MIGRATE] loaded merged entries={len(cache)} | delta_entries={delta_n}", flush=True)
    return cache


def migrate(pkl_path: str, db_path: str) -> int:
    t0 = time.time()
    cache = _load_pkl_plus_delta(pkl_path)
    total = len(cache)

    tmp_db = f"{db_path}.tmp"
    if os.path.exists(tmp_db):
        os.remove(tmp_db)
    conn = open_cache_db(tmp_db)
    sqlite_upsert(conn, cache.items())
    n_db = sqlite_count(conn)
    conn.close()

    os.replace(tmp_db, db_path)
    # WAL 附属文件若存在一并对齐
    for suffix in ("-wal", "-shm"):
        stray = tmp_db + suffix
        if os.path.exists(stray):
            os.replace(stray, db_path + suffix)

    size = os.path.getsize(db_path) if os.path.exists(db_path) else 0
    print(
        f"[MIGRATE] done | src_entries={total} | db_rows={n_db} | db={db_path} "
        f"| size={size/1e6:.0f}MB | elapsed={time.time()-t0:.1f}s",
        flush=True,
    )
    if n_db != total:
        print(f"[MIGRATE_WARN] db_rows({n_db}) != src_entries({total})", flush=True)
    return n_db


def main() -> int:
    default_pkl = os.path.join(os.path.dirname(os.path.abspath(__file__)), "car_intent_query_cache.pkl")
    parser = argparse.ArgumentParser(description="Migrate query cache pkl+delta to SQLite.")
    parser.add_argument("--pkl", default=default_pkl)
    parser.add_argument("--db", default=os.path.splitext(default_pkl)[0] + ".db")
    args = parser.parse_args()
    migrate(args.pkl, args.db)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
