#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把旧汽车 sqlite 缓存(car_intent_query_cache.db)按小批 INSERT OR IGNORE
灌进在线统一缓存(runtime_prod_gpu4/5/cache.db)。

设计目标：不长时间占写锁、不打断在线服务。
- 只读打开旧库(源，不修改)
- 目标库 busy_timeout=60s，按 rowid 分页，每批 BATCH 行，批间小睡
- 每 CHECKPOINT_EVERY 批做一次 PASSIVE wal_checkpoint，控制 WAL 体积
"""
import os
import sys
import time
import sqlite3

OLD_DB = "/ssd3/qianxiyu/project/intent_task/car_intent_query_cache.db"
BATCH = int(os.getenv("MERGE_BATCH", "20000"))
CHECKPOINT_EVERY = int(os.getenv("MERGE_CKPT_EVERY", "25"))  # 批
SLEEP = float(os.getenv("MERGE_SLEEP", "0.05"))              # 批间秒


def merge_into(target_db):
    src = sqlite3.connect("file:%s?mode=ro" % OLD_DB, uri=True)
    dst = sqlite3.connect(target_db, timeout=60.0)
    dst.execute("PRAGMA busy_timeout=60000")
    dst.execute("PRAGMA synchronous=NORMAL")
    before = dst.execute("SELECT COUNT(*) FROM query_cache").fetchone()[0]
    total_src = src.execute("SELECT COUNT(*) FROM query_cache").fetchone()[0]
    print("[%s] target=%s before=%d src=%d" % (
        time.strftime("%H:%M:%S"), os.path.basename(os.path.dirname(target_db)), before, total_src), flush=True)

    last_rowid = 0
    moved = 0
    batch_no = 0
    while True:
        rows = src.execute(
            "SELECT rowid, query, value, updated_at FROM query_cache "
            "WHERE rowid > ? ORDER BY rowid LIMIT ?", (last_rowid, BATCH)
        ).fetchall()
        if not rows:
            break
        last_rowid = rows[-1][0]
        payload = [(r[1], r[2], r[3]) for r in rows]
        with dst:
            dst.executemany(
                "INSERT OR IGNORE INTO query_cache(query, value, updated_at) VALUES(?,?,?)",
                payload,
            )
        moved += len(rows)
        batch_no += 1
        if batch_no % CHECKPOINT_EVERY == 0:
            dst.execute("PRAGMA wal_checkpoint(PASSIVE)")
            print("[%s]   ...scanned=%d/%d" % (time.strftime("%H:%M:%S"), moved, total_src), flush=True)
        time.sleep(SLEEP)

    dst.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    after = dst.execute("SELECT COUNT(*) FROM query_cache").fetchone()[0]
    print("[%s] DONE target=%s after=%d (net_added=%d)" % (
        time.strftime("%H:%M:%S"), os.path.basename(os.path.dirname(target_db)), after, after - before), flush=True)
    src.close()
    dst.close()


if __name__ == "__main__":
    targets = sys.argv[1:] or [
        "/ssd3/qianxiyu/project/intent_task/runtime_prod_gpu4/cache.db",
        "/ssd3/qianxiyu/project/intent_task/runtime_prod_gpu5/cache.db",
    ]
    for t in targets:
        merge_into(t)
    print("ALL DONE", flush=True)
