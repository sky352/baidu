#!/usr/bin/env python3
"""低峰/手动/定时触发的 cache compact 脚本。

把 base pkl + delta jsonl 合并写回 base pkl，并清空 delta，避免 delta 无限增长。
不要在任务请求链路里调用；建议放在低峰期由 cron 或手动执行，例如：

    # 直接按当前配置 compact
    python compact_query_cache.py

    # 指定 cache 路径
    python compact_query_cache.py --cache-path /path/to/car_intent_query_cache.pkl

    # 只在 delta 超过阈值时才 compact（配合 cron 使用）
    python compact_query_cache.py --min-delta-entries 200000

注意：compact 会全量重写 base pkl。如果对应 resident 服务正在运行，
它内存里的 cache 不会因此变化；服务下次重启加载时会读到已合并的新 base。
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import car_intent_cache as cache


def main() -> int:
    parser = argparse.ArgumentParser(description="Compact car intent query cache (base pkl + delta jsonl).")
    parser.add_argument("--cache-path", default=cache.CACHE_PATH, help="base pkl 路径，默认取 CAR_INTENT_CACHE_PATH")
    parser.add_argument(
        "--min-delta-entries",
        type=int,
        default=0,
        help="delta 唯一条目达到该数量才 compact；0 表示只要 delta 非空就 compact",
    )
    args = parser.parse_args()

    cache_path = args.cache_path
    delta_path = cache.query_cache_delta_path(cache_path)

    if not os.path.exists(delta_path) or os.path.getsize(delta_path) == 0:
        print(f"[COMPACT] skip: empty or missing delta | path={delta_path}", flush=True)
        return 0

    if args.min_delta_entries > 0:
        merged_cache, delta_entries = cache.load_query_cache_raw(cache_path)
        if delta_entries < args.min_delta_entries:
            print(
                f"[COMPACT] skip: delta_entries={delta_entries} < min={args.min_delta_entries}",
                flush=True,
            )
            return 0
        ok = cache.compact_query_cache_from_memory(merged_cache, cache_path, delta_path, delta_entries)
    else:
        ok = cache.compact_query_cache(cache_path)

    print(f"[COMPACT] {'done' if ok else 'failed'} | base={cache_path} | delta={delta_path}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
