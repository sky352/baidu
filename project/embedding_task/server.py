#!/usr/bin/env python3
import json
import sys
import time
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from bge import DEFAULT_MODEL, make_output_path, process_file


# ===============================
# QPS 统计
# ===============================
_request_count = 0
_request_seq = 0
_start_time = time.time()
_qps_lock = threading.Lock()
_log_lock = threading.Lock()
_active_progress_lines: Dict[int, int] = {}


def calc_avg_qps() -> float:
    with _qps_lock:
        elapsed = time.time() - _start_time
        if elapsed <= 0:
            return 0.0
        return _request_count / elapsed


def next_request_id() -> int:
    global _request_seq
    with _qps_lock:
        _request_seq += 1
        return _request_seq


def parse_input_paths(data: Dict[str, Any]) -> List[Path]:
    raw_input = data.get("input")
    if raw_input is None:
        raw_input = data.get("input_path")

    if raw_input is None:
        raise KeyError("input")

    if isinstance(raw_input, str):
        return [Path(raw_input).expanduser()]

    if isinstance(raw_input, list):
        paths: List[Path] = []
        for item in raw_input:
            if not isinstance(item, str):
                raise ValueError("input 列表里的每个元素都必须是字符串路径")
            paths.append(Path(item).expanduser())
        if not paths:
            raise ValueError("input 列表不能为空")
        return paths

    raise ValueError("input 必须是字符串或字符串列表")


def parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    if isinstance(value, (int, float)):
        return bool(value)
    return False


def build_request_args(data: Dict[str, Any]) -> Dict[str, Any]:
    compression = data.get("compression", "zstd")
    if compression == "none":
        compression = None

    return {
        "input_paths": parse_input_paths(data),
        "model": data.get("model", DEFAULT_MODEL),
        "batch_size": int(data.get("batch_size", 64)),
        "device": data.get("device", "auto"),
        "compression": compression,
        "use_float16": parse_bool(data.get("float16", False)),
    }


def emit_event(
    progress_callback: Optional[Callable[[Dict[str, Any]], None]],
    event_type: str,
    **payload: Any,
) -> None:
    if progress_callback is not None:
        progress_callback({"type": event_type, **payload})


def log_server_event(request_id: int, event: Dict[str, Any]) -> None:
    prefix = f"[REQ {request_id}]"
    file_index = event.get("file_index")
    total_files = event.get("total_files")
    file_prefix = f" [{file_index}/{total_files}]" if file_index and total_files else ""
    event_type = event.get("type")
    stage = event.get("stage")

    def clear_progress_line() -> None:
        last_len = _active_progress_lines.pop(request_id, 0)
        if last_len:
            sys.stdout.write("\r" + (" " * last_len) + "\r")

    with _log_lock:
        if event_type == "progress" and stage == "embedding":
            message = (
                f"{prefix}{file_prefix} 向量化进度 "
                f"{event.get('processed_rows', 0)}/{event.get('total_rows', 0)} "
                f"({event.get('percent', 0):.2f}%) "
                f"batch {event.get('current_batches', 0)}/{event.get('total_batches', 0)}"
            )
            padded = message.ljust(_active_progress_lines.get(request_id, 0))
            _active_progress_lines[request_id] = len(padded)
            sys.stdout.write("\r" + padded)
            sys.stdout.flush()
            return

        if event_type not in {"file_started", "file_complete", "result", "error"}:
            return

        clear_progress_line()

        if event_type == "file_started":
            print(
                f"{prefix}{file_prefix} 开始处理文件: {event.get('input_path', '-')}",
                flush=True,
            )
            return

        if event_type == "file_complete":
            print(
                f"{prefix}{file_prefix} 文件处理完成 "
                f"count={event.get('count', 0)} output={event.get('output_path', '-')}",
                flush=True,
            )
            return

        if event_type == "error":
            print(f"{prefix} [ERROR] {event.get('error', 'unknown error')}", flush=True)
            return

        print(
            f"{prefix} 请求完成 total_files={event.get('total_input_files', 0)} "
            f"total_count={event.get('total_count', 0)} avg_qps={event.get('avg_qps', 0)}",
            flush=True,
        )


def make_progress_dispatcher(
    request_id: int,
    stream_writer: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Callable[[Dict[str, Any]], None]:
    def dispatch(event: Dict[str, Any]) -> None:
        log_server_event(request_id, event)
        if stream_writer is not None:
            stream_writer(event)

    return dispatch


def run_embedding_request(
    request_args: Dict[str, Any],
    progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    global _request_count

    input_paths: List[Path] = request_args["input_paths"]
    model: str = request_args["model"]
    batch_size: int = request_args["batch_size"]
    device: str = request_args["device"]
    compression = request_args["compression"]
    use_float16: bool = request_args["use_float16"]

    results = []
    total_count = 0
    total_files = len(input_paths)

    emit_event(
        progress_callback,
        "status",
        stage="request_started",
        message="任务已开始",
        total_files=total_files,
    )

    for file_index, input_path in enumerate(input_paths, start=1):
        output_path = make_output_path(input_path)
        file_meta = {
            "input_path": str(input_path),
            "file_index": file_index,
            "total_files": total_files,
        }

        emit_event(
            progress_callback,
            "status",
            stage="file_started",
            message="开始处理文件",
            **file_meta,
        )

        def file_progress(event: Dict[str, Any]) -> None:
            if progress_callback is None:
                return
            progress_callback({**file_meta, **event})

        final_output, count = process_file(
            input_path=input_path,
            output_path=output_path,
            model=model,
            batch_size=batch_size,
            device=device,
            compression=compression,
            use_float16=use_float16,
            progress_callback=file_progress,
        )
        results.append(
            {
                "input_path": str(input_path),
                "output_path": str(final_output),
                "count": count,
            }
        )
        total_count += count

        emit_event(
            progress_callback,
            "file_complete",
            message="文件处理完成",
            output_path=str(final_output),
            count=count,
            **file_meta,
        )

    with _qps_lock:
        _request_count += 1
    avg_qps = calc_avg_qps()

    print(
        f"[OK] files={len(results)} total_count={total_count} "
        f"avg_qps={avg_qps:.4f}"
    )

    response = {
        "message": "ok",
        "results": results,
        "total_input_files": len(results),
        "total_count": total_count,
        "output_format": "parquet",
        "compression": compression,
        "float16": use_float16,
        "avg_qps": round(avg_qps, 4),
    }
    emit_event(progress_callback, "result", **response)
    return response


class EmbeddingHandler(BaseHTTPRequestHandler):
    def _send_json(self, status_code: int, payload: Dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_stream_headers(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()

    def _write_stream_event(self, payload: Dict[str, Any]) -> None:
        body = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
        self.wfile.write(body)
        self.wfile.flush()

    def log_message(self, format: str, *args) -> None:
        # 可选：不打印默认 access log，终端更干净
        return

    def do_POST(self) -> None:
        if self.path != "/embed":
            self._send_json(404, {"error": "not found"})
            return

        try:
            request_id = next_request_id()
            content_length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(content_length)
            data = json.loads(raw_body.decode("utf-8"))
            request_args = build_request_args(data)
            stream = parse_bool(data.get("stream", False))

            if stream:
                self.close_connection = True
                self._send_stream_headers()
                try:
                    run_embedding_request(
                        request_args,
                        progress_callback=make_progress_dispatcher(
                            request_id,
                            stream_writer=self._write_stream_event,
                        ),
                    )
                except BrokenPipeError:
                    with _log_lock:
                        print(
                            f"[REQ {request_id}] [WARN] client disconnected during stream",
                            flush=True,
                        )
                except Exception as err:
                    try:
                        with _log_lock:
                            print(f"[REQ {request_id}] [ERROR] {err}", flush=True)
                        self._write_stream_event({"type": "error", "error": str(err)})
                    except BrokenPipeError:
                        with _log_lock:
                            print(
                                f"[REQ {request_id}] [WARN] client disconnected before error flush",
                                flush=True,
                            )
                return

            response = run_embedding_request(
                request_args,
                progress_callback=make_progress_dispatcher(request_id),
            )
            self._send_json(200, response)
        except json.JSONDecodeError:
            self._send_json(400, {"error": "请求体不是合法 JSON"})
        except KeyError as err:
            self._send_json(400, {"error": f"缺少必要字段: {err}"})
        except ValueError as err:
            self._send_json(400, {"error": str(err)})
        except Exception as err:
            self._send_json(500, {"error": str(err)})


def run_server(host: str, port: int) -> None:
    server = ThreadingHTTPServer((host, port), EmbeddingHandler)
    print(f"Embedding server listening on http://{host}:{port}")
    server.serve_forever()


if __name__ == "__main__":
    run_server(host="0.0.0.0", port=8080)
