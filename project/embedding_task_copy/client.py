#!/usr/bin/env python3
"""
Embedding 客户端 - 负责数据处理
- 读取输入 JSON 文件
- 展平 query 数据
- 发送 query 列表到服务端获取向量
- 保存结果为 parquet
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional
from urllib import error, request

import numpy as np
import pandas as pd


def load_input(path: Path) -> List[Dict[str, Any]]:
    """读取输入 JSON 文件"""
    print(f"  读取文件: {path}")
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("输入文件必须是 list 格式")
    print(f"  共 {len(data)} 条记录")
    return data


def flatten_queries(records: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """把每条 user 记录展开成 query 级别的数据"""
    rows: List[Dict[str, Any]] = []
    for record in records:
        user_info = record.get("user_info") or {}
        mobile_md5 = user_info.get("mobile_md5")

        query_info = record.get("query_info") or []
        if not isinstance(query_info, list):
            continue

        for q in query_info:
            if not isinstance(q, dict):
                continue
            query = q.get("query")
            query_type = q.get("query_type")
            if not query:
                continue
            rows.append({
                "query": query,
                "query_type": query_type,
                "mobile_md5": mobile_md5,
            })
    return rows


def make_output_path(input_path: Path) -> Path:
    """生成输出文件路径"""
    return input_path.with_name(f"output_{input_path.stem}.parquet")


def save_parquet(
    rows: List[Dict[str, Any]],
    vectors: List[List[float]],
    output_path: Path,
    compression: Optional[str] = "zstd",
    use_float16: bool = False,
) -> None:
    """将结果保存为 parquet 文件"""
    # 合并行数据和向量
    for row, vec in zip(rows, vectors):
        row["vector"] = vec

    df = pd.DataFrame(rows)

    # 向量类型转换
    if use_float16:
        df["vector"] = df["vector"].apply(
            lambda x: np.asarray(x, dtype=np.float16).tolist()
        )
    else:
        df["vector"] = df["vector"].apply(
            lambda x: np.asarray(x, dtype=np.float32).tolist()
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False, compression=compression)
    print(f"  保存完成: {output_path}")


def handle_stream_event(event: Dict[str, Any], progress_state: Dict[str, Any]) -> Optional[List[List[float]]]:
    """处理流式事件，返回向量结果（如果是最终结果）"""
    event_type = event.get("type")

    if event_type == "progress":
        processed = event.get("processed", 0)
        total = event.get("total", 0)
        percent = event.get("percent", 0)
        batch = event.get("batch", 0)
        total_batches = event.get("total_batches", 0)
        
        sys.stdout.write(
            f"\r  向量化进度: {processed}/{total} ({percent:.2f}%) "
            f"batch {batch}/{total_batches}"
        )
        sys.stdout.flush()
        progress_state["active"] = True
        return None

    if progress_state.get("active"):
        sys.stdout.write("\n")
        sys.stdout.flush()
        progress_state["active"] = False

    if event_type == "status":
        print(f"  {event.get('message', '')}")
        return None

    if event_type == "result":
        return event.get("vectors", [])

    if event_type == "error":
        raise RuntimeError(event.get("error", "服务端返回未知错误"))

    return None


def request_embeddings(
    queries: List[str],
    server_url: str,
    model: Optional[str] = None,
    batch_size: int = 64,
    device: str = "auto",
    stream: bool = True,
) -> List[List[float]]:
    """向服务端请求向量"""
    payload: Dict[str, Any] = {
        "queries": queries,
        "batch_size": batch_size,
        "device": device,
        "stream": stream,
    }

    if model:
        payload["model"] = model

    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")

    req = request.Request(
        url=server_url,
        data=body,
        headers={"Content-Type": "application/json; charset=utf-8"},
        method="POST",
    )

    try:
        with request.urlopen(req, timeout=3600) as resp:
            content_type = resp.headers.get("Content-Type", "")

            if not stream or "application/json" in content_type:
                # 非流式响应
                result = json.loads(resp.read().decode("utf-8"))
                if "error" in result:
                    raise RuntimeError(result["error"])
                return result.get("vectors", [])
            else:
                # 流式响应
                progress_state: Dict[str, Any] = {"active": False}
                vectors = None
                for raw_line in resp:
                    line = raw_line.decode("utf-8").strip()
                    if not line:
                        continue
                    event = json.loads(line)
                    result = handle_stream_event(event, progress_state)
                    if result is not None:
                        vectors = result

                if progress_state.get("active"):
                    sys.stdout.write("\n")
                    sys.stdout.flush()

                if vectors is None:
                    raise RuntimeError("服务端未返回向量结果")
                return vectors

    except error.HTTPError as err:
        detail = err.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {err.code}: {detail}") from err


def process_file(
    input_path: Path,
    output_path: Optional[Path],
    server_url: str,
    model: Optional[str] = None,
    batch_size: int = 64,
    device: str = "auto",
    compression: str = "zstd",
    use_float16: bool = False,
    stream: bool = True,
) -> int:
    """处理单个文件"""
    if output_path is None:
        output_path = make_output_path(input_path)

    # 1. 读取文件
    records = load_input(input_path)

    # 2. 展平 query
    rows = flatten_queries(records)
    print(f"  展平后共 {len(rows)} 条 query")

    if not rows:
        raise RuntimeError("没有可用于编码的 query")

    # 3. 提取 query 文本
    queries = [row["query"] for row in rows]

    # 4. 请求服务端获取向量
    print(f"  发送请求到服务端...")
    vectors = request_embeddings(
        queries=queries,
        server_url=server_url,
        model=model,
        batch_size=batch_size,
        device=device,
        stream=stream,
    )

    if len(vectors) != len(rows):
        raise RuntimeError(f"向量数量({len(vectors)})与 query 数量({len(rows)})不一致")

    # 5. 保存 parquet
    print(f"  保存 parquet...")
    comp = None if compression == "none" else compression
    save_parquet(rows, vectors, output_path, compression=comp, use_float16=use_float16)

    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Embedding 客户端 - 处理数据并调用服务端")

    parser.add_argument(
        "--server",
        default="http://127.0.0.1:8089/embed",
        help="服务端地址",
    )

    parser.add_argument(
        "--input",
        nargs="+",
        default=["/home/qianxiyu/project/embedding_task_copy/part_0.json"],
        help="输入 JSON 文件路径，支持多个：--input a.json b.json",
    )

    parser.add_argument(
        "--output",
        default=None,
        help="输出 parquet 文件路径（仅单文件时有效）",
    )

    parser.add_argument(
        "--model",
        default=None,
        help="模型路径或模型名",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="编码 batch size",
    )

    parser.add_argument(
        "--device",
        default="cuda",
        help="设备：auto/cpu/cuda",
    )

    parser.add_argument(
        "--compression",
        default="zstd",
        choices=["snappy", "gzip", "brotli", "lz4", "zstd", "none"],
        help="parquet 压缩方式",
    )

    parser.add_argument(
        "--float16",
        action="store_true",
        help="向量保存为 float16（更省空间）",
    )

    parser.add_argument(
        "--no-stream",
        action="store_true",
        help="关闭实时进度流式输出",
    )

    args = parser.parse_args()

    print("=" * 50)
    print("Embedding 客户端")
    print("=" * 50)
    print(f"服务端: {args.server}")
    print(f"输入文件数: {len(args.input)}")

    total_count = 0
    output_files = []

    for i, input_file in enumerate(args.input, start=1):
        input_path = Path(input_file).expanduser()
        output_path = Path(args.output) if args.output and len(args.input) == 1 else None

        print(f"\n[{i}/{len(args.input)}] 处理文件: {input_path}")

        if not input_path.exists():
            print(f"  [WARN] 文件不存在，跳过")
            continue

        try:
            count = process_file(
                input_path=input_path,
                output_path=output_path,
                server_url=args.server,
                model=args.model,
                batch_size=args.batch_size,
                device=args.device,
                compression=args.compression,
                use_float16=args.float16,
                stream=not args.no_stream,
            )
            total_count += count
            out_path = output_path or make_output_path(input_path)
            output_files.append(str(out_path))
        except Exception as err:
            print(f"  [ERROR] {err}")

    print("\n" + "=" * 50)
    print(f"完成！共处理 {total_count} 条 query")
    print("生成文件：")
    for f in output_files:
        print(f"  {f}")


if __name__ == "__main__":
    main()
