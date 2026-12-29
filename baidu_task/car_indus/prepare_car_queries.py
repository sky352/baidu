#!/usr/bin/env python3
"""Stream the nested automobile query JSON into a deduplicated CSV.

The source file is a multi-gigabyte top-level JSON array, so it must not be
loaded with json.load().  This script parses one user object at a time,
keeps only query records under query_level_1=交通出行, aggregates frequency in
SQLite, and exports the most frequent unique queries for clustering.
"""
from __future__ import annotations

import argparse
import codecs
import csv
import json
import pathlib
import sqlite3
import time
from collections import Counter


def iter_json_array(path: pathlib.Path, chunk_bytes: int = 8 * 1024 * 1024):
    """Yield objects from a top-level JSON array without loading the file."""
    decoder = json.JSONDecoder()
    utf8 = codecs.getincrementaldecoder("utf-8")()
    buffer = ""
    pos = 0
    started = False
    eof = False

    with path.open("rb") as handle:
        while True:
            if not eof:
                chunk = handle.read(chunk_bytes)
                if chunk:
                    buffer += utf8.decode(chunk)
                else:
                    buffer += utf8.decode(b"", final=True)
                    eof = True

            progressed = False
            while True:
                while pos < len(buffer) and buffer[pos].isspace():
                    pos += 1
                if not started:
                    if pos >= len(buffer):
                        break
                    if buffer[pos] != "[":
                        raise ValueError("Input is not a top-level JSON array")
                    pos += 1
                    started = True
                while pos < len(buffer) and (
                    buffer[pos].isspace() or buffer[pos] == ","
                ):
                    pos += 1
                if pos >= len(buffer):
                    break
                if buffer[pos] == "]":
                    return
                try:
                    item, end = decoder.raw_decode(buffer, pos)
                except json.JSONDecodeError:
                    if eof:
                        raise ValueError("Truncated or invalid JSON near end of file")
                    break
                yield item
                pos = end
                progressed = True

            # Keep the unparsed tail only; this bounds memory usage.
            if pos > 16 * 1024 * 1024:
                buffer = buffer[pos:]
                pos = 0
            if eof:
                if not progressed:
                    return
            else:
                continue


def export_queries(
    source: pathlib.Path,
    work_dir: pathlib.Path,
    max_export: int,
    flush_users: int,
) -> tuple[pathlib.Path, pathlib.Path]:
    work_dir.mkdir(parents=True, exist_ok=True)
    db_path = work_dir / "car_query_counts.sqlite"
    csv_path = work_dir / f"car_queries_top{max_export}.csv"
    stats_path = work_dir / "car_query_stats.json"

    if db_path.exists():
        db_path.unlink()
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA journal_mode=MEMORY")
    conn.execute("PRAGMA synchronous=OFF")
    conn.execute(
        """
        CREATE TABLE query_counts (
            query TEXT PRIMARY KEY,
            frequency INTEGER NOT NULL,
            query_level_1 TEXT,
            query_level_2 TEXT
        )
        """
    )

    pending: dict[str, list] = {}
    level2 = Counter()
    users = 0
    query_rows = 0
    kept_rows = 0
    started_at = time.time()

    def flush() -> None:
        if not pending:
            return
        rows = [
            (q, int(v[0]), v[1], v[2])
            for q, v in pending.items()
        ]
        conn.executemany(
            """
            INSERT INTO query_counts(query, frequency, query_level_1, query_level_2)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(query) DO UPDATE SET
                frequency = query_counts.frequency + excluded.frequency
            """,
            rows,
        )
        conn.commit()
        pending.clear()

    for user in iter_json_array(source):
        users += 1
        for record in user.get("query_info") or []:
            query_rows += 1
            query = str(record.get("query") or "").strip()
            if not query or record.get("query_level_1") != "交通出行":
                continue
            kept_rows += 1
            q2 = str(record.get("query_level_2") or "")
            level2[q2] += 1
            if query not in pending:
                pending[query] = [0, "交通出行", q2]
            pending[query][0] += 1
        if users % flush_users == 0:
            flush()
            elapsed = max(time.time() - started_at, 1e-6)
            print(
                f"[prepare] users={users:,} query_rows={query_rows:,} "
                f"kept={kept_rows:,} rate={users / elapsed:,.0f} users/s",
                flush=True,
            )
    flush()

    with csv_path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["query", "frequency", "query_level_1", "query_level_2"])
        cursor = conn.execute(
            """
            SELECT query, frequency, query_level_1, query_level_2
            FROM query_counts
            ORDER BY frequency DESC, query ASC
            LIMIT ?
            """,
            (max_export,),
        )
        exported = 0
        for row in cursor:
            writer.writerow(row)
            exported += 1

    distinct = conn.execute("SELECT COUNT(*) FROM query_counts").fetchone()[0]
    stats = {
        "source": str(source),
        "users": users,
        "query_rows": query_rows,
        "traffic_query_rows": kept_rows,
        "distinct_traffic_queries": distinct,
        "exported_queries": exported,
        "top_level2": level2.most_common(),
        "elapsed_seconds": round(time.time() - started_at, 2),
    }
    stats_path.write_text(
        json.dumps(stats, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    conn.close()
    print(f"[prepare] exported: {csv_path}")
    print(f"[prepare] stats:    {stats_path}")
    return csv_path, stats_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, type=pathlib.Path)
    parser.add_argument("--work-dir", required=True, type=pathlib.Path)
    parser.add_argument("--max-export", type=int, default=100_000)
    parser.add_argument("--flush-users", type=int, default=50_000)
    args = parser.parse_args()
    export_queries(args.source, args.work_dir, args.max_export, args.flush_users)


if __name__ == "__main__":
    main()
