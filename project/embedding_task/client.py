#!/usr/bin/env python3
import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional
from urllib import error, request


def format_file_prefix(event: Dict[str, Any]) -> str:
    file_index = event.get("file_index")
    total_files = event.get("total_files")
    if file_index and total_files:
        return f"[{file_index}/{total_files}] "
    return ""


def finish_progress_line(state: Dict[str, bool]) -> None:
    if state["active"]:
        sys.stdout.write("\n")
        sys.stdout.flush()
        state["active"] = False


def handle_stream_event(
    event: Dict[str, Any],
    progress_state: Dict[str, bool],
) -> Optional[Dict[str, Any]]:
    event_type = event.get("type")
    prefix = format_file_prefix(event)

    if event_type == "progress" and event.get("stage") == "embedding":
        sys.stdout.write(
            "\r"
            f"{prefix}向量化进度 "
            f"{event.get('processed_rows', 0)}/{event.get('total_rows', 0)} "
            f"({event.get('percent', 0):.2f}%) "
            f"batch {event.get('current_batches', 0)}/{event.get('total_batches', 0)}"
        )
        sys.stdout.flush()
        progress_state["active"] = True
        return None

    finish_progress_line(progress_state)

    if event_type == "status":
        message = event.get("message", "收到状态更新")
        if event.get("stage") == "model_ready" and event.get("resolved_device"):
            print(f"{prefix}{message}，device={event['resolved_device']}", flush=True)
        elif event.get("stage") == "embedding_started":
            print(
                f"{prefix}{message}，共 {event.get('total_rows', 0)} 条 query，"
                f"{event.get('total_batches', 0)} 个 batch",
                flush=True,
            )
        elif event.get("stage") == "output_saved" and event.get("output_path"):
            print(f"{prefix}{message}: {event['output_path']}", flush=True)
        else:
            print(f"{prefix}{message}", flush=True)
        return None

    if event_type == "file_complete":
        print(
            f"{prefix}{event.get('message', '文件处理完成')}，"
            f"count={event.get('count', 0)}",
            flush=True,
        )
        return None

    if event_type == "result":
        result = dict(event)
        result.pop("type", None)
        print("[3/3] 服务端处理完成", flush=True)
        return result

    if event_type == "error":
        raise RuntimeError(event.get("error", "服务端返回未知错误"))

    print(json.dumps(event, ensure_ascii=False), flush=True)
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="调用 embedding 服务端")

    parser.add_argument(
        "--server",
        default="http://127.0.0.1:8080/embed",
        help="服务端地址",
    )

    parser.add_argument(
        "--input",
        nargs="+",
        default=["/home/qianxiyu/project/embedding_task/part_0.json"],
        help="输入 JSON 文件路径，支持多个：--input a.json b.json",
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
    )

    parser.add_argument(
        "--device",
        default="auto",
    )

    # 新增参数
    parser.add_argument(
        "--compression",
        default="zstd",
        help="parquet 压缩方式 (snappy/gzip/zstd)",
    )

    parser.add_argument(
        "--float16",
        action="store_true",
        help="向量保存为 float16（更省空间）",
    )

    parser.add_argument(
        "--no-stream",
        action="store_true",
        help="关闭实时进度流式输出，退回一次性响应",
    )

    args = parser.parse_args()

    print("===== Client Progress =====", flush=True)
    print(f"[1/3] 准备请求参数，输入文件数: {len(args.input)}", flush=True)
    for i, p in enumerate(args.input, start=1):
        exists = Path(p).expanduser().exists()
        mark = "OK" if exists else "WARN"
        print(f"  - [{i}/{len(args.input)}] {p} ({mark})", flush=True)

    payload = {
        "input": args.input,
        "batch_size": args.batch_size,
        "device": args.device,
        "compression": args.compression,
        "float16": args.float16,
        "stream": not args.no_stream,
    }

    if args.model:
        payload["model"] = args.model

    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")

    req = request.Request(
        url=args.server,
        data=body,
        headers={"Content-Type": "application/json; charset=utf-8"},
        method="POST",
    )

    print("[2/3] 已发送请求，等待服务端处理...", flush=True)

    try:
        with request.urlopen(req, timeout=3600) as resp:
            content_type = resp.headers.get("Content-Type", "")
            if args.no_stream or "application/json" in content_type:
                result = json.loads(resp.read().decode("utf-8"))
                print("[3/3] 服务端处理完成", flush=True)
            else:
                progress_state = {"active": False}
                result = None
                for raw_line in resp:
                    line = raw_line.decode("utf-8").strip()
                    if not line:
                        continue
                    event = json.loads(line)
                    maybe_result = handle_stream_event(event, progress_state)
                    if maybe_result is not None:
                        result = maybe_result
                finish_progress_line(progress_state)
                if result is None:
                    raise RuntimeError("服务端未返回最终结果")
    except error.HTTPError as err:
        detail = err.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {err.code}: {detail}") from err

    print("\n===== Server Response =====", flush=True)
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)

    if "results" in result:
        print("\n生成文件：", flush=True)
        for item in result["results"]:
            print(item["output_path"], flush=True)


if __name__ == "__main__":
    main()
