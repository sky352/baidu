#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import json
import csv
import argparse
import time
from typing import List, Dict, Any, Iterable
import requests
from tqdm import tqdm


# -------------------------
# 1) 本地输入读取
# -------------------------
def load_queries_from_txt(path: str, default_query_type: str = "UNKNOWN") -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8-sig") as f:
        for line in f:
            q = (line or "").strip()
            if not q:
                continue
            items.append({"query": q, "query_type": default_query_type})
    return items


def load_queries_from_csv(path: str) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            q = (row.get("query") or "").strip()
            if not q:
                continue
            qt = (row.get("query_type") or "").strip() or "UNKNOWN"
            items.append({"query": q, "query_type": qt})
    return items


def load_data_like_from_json(path: str) -> List[Dict[str, Any]]:
    # 直接读取服务端兼容的 list[dict] 结构
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    if not isinstance(obj, list):
        raise ValueError("json must be a list")
    return obj


# -------------------------
# 2) 打包/扁平化/分块
# -------------------------
def pack_as_service_data_like(query_items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    服务端 _flatten_and_dedup 支持：
    - user 粒度: {"query_info":[{"query","query_type"}...]}
    - 或 query 粒度: {"query":"", "query_type":""}
    这里统一打成 user 粒度，方便兼容。
    """
    return [{
        "query_info": [
            {"query": x["query"], "query_type": x.get("query_type", "UNKNOWN")}
            for x in query_items
        ]
    }]


def batch_iter(items: List[Any], batch_size: int) -> Iterable[List[Any]]:
    for i in range(0, len(items), batch_size):
        yield items[i:i + batch_size]


def flatten_queries_from_data_like(data_like: List[Dict[str, Any]], dedup: bool) -> List[Dict[str, Any]]:
    """
    把服务端 data_like（user 粒度 / query 粒度）扁平化为：
    [{"query":..., "query_type":...}, ...]
    这样就能在 client 端按 --client-batch 分块请求。
    """
    seen = set()
    out: List[Dict[str, Any]] = []

    for sample in data_like:
        if not isinstance(sample, dict):
            continue

        # user 粒度：{"query_info":[{"query","query_type"}...]}
        if "query_info" in sample and isinstance(sample.get("query_info"), list):
            for qi in sample.get("query_info", []):
                if not isinstance(qi, dict):
                    continue
                q = (qi.get("query") or "").strip()
                qt = (qi.get("query_type") or "").strip() or "UNKNOWN"
                if not q:
                    continue
                key = (qt, q)
                if dedup and key in seen:
                    continue
                seen.add(key)
                out.append({"query": q, "query_type": qt})

        # query 粒度：{"query": "...", "query_type": "..."}
        elif "query" in sample:
            q = (sample.get("query") or "").strip()
            qt = (sample.get("query_type") or "").strip() or "UNKNOWN"
            if not q:
                continue
            key = (qt, q)
            if dedup and key in seen:
                continue
            seen.add(key)
            out.append({"query": q, "query_type": qt})

    return out


def derive_output_path(input_path: str, out_dir: str = ".", out_format: str = "jsonl") -> str:
    """
    根据 input 文件名生成 output_ 前缀的输出路径，并避免 .json.jsonl 这种重复后缀。
    - out_format=jsonl: output_{stem}.jsonl
    - out_format=json : output_{stem}.json
    例：
      /a/b/input.txt   -> ./output_input.jsonl
      /a/b/data.csv    -> ./output_data.jsonl
      /a/b/x.json      -> ./output_x.json   (默认更符合直觉)
    """
    base = os.path.basename(input_path)
    stem, _ext = os.path.splitext(base)

    if out_format == "json":
        suffix = ".json"
    else:
        suffix = ".jsonl"

    return os.path.join(out_dir, f"output_{stem}{suffix}")



# -------------------------
# 3) HTTP 调用
# -------------------------
def call_health(base_url: str, api_key: str = "", timeout: int = 10) -> Dict[str, Any]:
    url = base_url.rstrip("/") + "/health"
    headers = {}
    if api_key:
        headers["X-API-Key"] = api_key

    t0 = time.time()
    r = requests.get(url, headers=headers, timeout=(5, timeout))
    dt = time.time() - t0

    if r.status_code != 200:
        raise RuntimeError(f"[health] HTTP {r.status_code}: {r.text[:1000]}")

    obj = r.json()
    print(f"[health] {url} cost={dt:.2f}s -> ok={obj.get('ok')} mode={obj.get('mode')} workers={obj.get('workers')}")
    return obj


def call_infer(
    base_url: str,
    data_like: List[Dict[str, Any]],
    use_query_type: bool,
    dedup: bool,
    max_seq_len: int,
    batch_size: int,
    api_key: str = "",
    timeout: int = 600,
) -> Dict[str, Any]:
    url = base_url.rstrip("/") + "/infer"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["X-API-Key"] = api_key

    payload = {
        "data": data_like,
        "use_query_type": use_query_type,
        "dedup": dedup,
        "max_seq_len": max_seq_len,
        "batch_size": batch_size,
    }

    # 连接超时固定 5 秒，读取超时用 --timeout
    r = requests.post(url, json=payload, headers=headers, timeout=(5, timeout))
    if r.status_code != 200:
        raise RuntimeError(f"[infer] HTTP {r.status_code}: {r.text[:1000]}")
    return r.json()


def infer_queries_in_chunks(args, query_items: List[Dict[str, Any]]):
    chunks = list(batch_iter(query_items, args.client_batch))
    all_results: List[Dict[str, Any]] = []

    t_start = time.time()   # ⏱️ 总开始时间

    pbar = tqdm(chunks, desc="infer requests")
    for chunk in pbar:
        data_like = pack_as_service_data_like(chunk)

        resp = call_infer(
            args.base_url,
            data_like=data_like,
            use_query_type=args.use_query_type,
            dedup=args.dedup,
            max_seq_len=args.max_seq_len,
            batch_size=args.server_batch,
            api_key=args.api_key,
            timeout=args.timeout,
        )

        rs = resp.get("results", [])
        all_results.extend(rs)

        pbar.set_postfix(
            total=len(all_results),
            sent=len(chunk),
            server_qps=f'{resp.get("qps", 0):.1f}',
        )

    elapsed = time.time() - t_start  # ⏱️ 总耗时
    return all_results, elapsed



# -------------------------
# 4) 落盘
# -------------------------
def save_jsonl(path: str, rows: List[Dict[str, Any]]):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for x in rows:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")


def save_json(path: str, obj: Any):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


# -------------------------
# 5) main
# -------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--input", required=True, help="local input file: .txt/.csv/.json")
    ap.add_argument("--output", default="", help="output path (optional)")
    ap.add_argument("--out-dir", default=".", help="auto output dir when --output not set")
    ap.add_argument("--out-format", choices=["jsonl", "json"], default="json")

    ap.add_argument("--api-key", default=os.environ.get("API_KEY", ""))
    ap.add_argument("--default-query-type", default="UNKNOWN")
    ap.add_argument("--use-query-type", action="store_true")
    ap.add_argument("--dedup", action="store_true")
    ap.add_argument("--max-seq-len", type=int, default=64)

    ap.add_argument("--client-batch", type=int, default=500, help="queries per request (client split)")
    ap.add_argument("--server-batch", type=int, default=1024, help="server batch_size field")
    ap.add_argument("--timeout", type=int, default=600, help="read timeout seconds per request")

    args = ap.parse_args()

    # 0) health check
    call_health(args.base_url, api_key=args.api_key, timeout=10)

    in_path = args.input
    lower = in_path.lower()

    all_results: List[Dict[str, Any]] = []

    # 1) 读本地输入 + 分块推理
    if lower.endswith(".txt"):
        query_items = load_queries_from_txt(in_path, default_query_type=args.default_query_type)
        all_results, elapsed = infer_queries_in_chunks(args, query_items)


    elif lower.endswith(".csv"):
        query_items = load_queries_from_csv(in_path)
        all_results, elapsed = infer_queries_in_chunks(args, query_items)


    elif lower.endswith(".json"):
        # ✅ 关键改动：json 也扁平化 -> 分块请求 /infer，避免一次性大请求卡死
        data_like = load_data_like_from_json(in_path)
        query_items = flatten_queries_from_data_like(data_like, dedup=args.dedup)
        all_results, elapsed = infer_queries_in_chunks(args, query_items)


    else:
        raise ValueError("input must be .txt/.csv/.json")

    # 2) 决定输出路径
        # 2) 决定输出路径
    if args.output:
        out_path = args.output
    else:
        # ✅ 更合理：如果输入是 .json 且你没显式指定 out-format，就默认输出 json（带 indent）
        inferred_format = args.out_format
        if inferred_format == "jsonl":
            # 若用户明确指定 jsonl，就保持 jsonl
            pass
        else:
            # inferred_format == "json"
            pass

        out_path = derive_output_path(input_path=in_path, out_dir=args.out_dir, out_format=inferred_format)


    # 3) 落盘
    if out_path.lower().endswith(".jsonl"):
        save_jsonl(out_path, all_results)
    else:
        save_json(out_path, all_results)

    print(f"[OK] saved {len(all_results)} results to {out_path}")
    total = len(all_results)
    avg_qps = total / elapsed if elapsed > 0 else 0.0

    print(
    f"[STATS] total={total} "
    f"elapsed={elapsed:.2f}s "
    f"avg_qps={avg_qps:.2f}"
 )


if __name__ == "__main__":
    main()
