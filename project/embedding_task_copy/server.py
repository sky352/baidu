#!/usr/bin/env python3
"""
Embedding 服务端 - 只负责处理 query 列表的向量抽取
客户端负责：文件读取、数据展平、保存 parquet
"""
import json
import time
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List

from bge import DEFAULT_MODEL, build_encoder


# ===============================
# 全局状态
# ===============================
_request_count = 0
_request_seq = 0
_start_time = time.time()
_lock = threading.Lock()

# 模型缓存（避免重复加载）
_encoder_cache: Dict[str, Any] = {}
_encoder_lock = threading.Lock()


def calc_avg_qps() -> float:
    with _lock:
        elapsed = time.time() - _start_time
        if elapsed <= 0:
            return 0.0
        return _request_count / elapsed


def next_request_id() -> int:
    global _request_seq
    with _lock:
        _request_seq += 1
        return _request_seq


def get_encoder(model: str, device: str):
    """获取或创建编码器（带缓存）"""
    cache_key = f"{model}:{device}"
    with _encoder_lock:
        if cache_key not in _encoder_cache:
            _encoder_cache[cache_key] = build_encoder(model, device)
        return _encoder_cache[cache_key]


def parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value) if isinstance(value, (int, float)) else False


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

    def _write_event(self, payload: Dict[str, Any]) -> None:
        body = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
        self.wfile.write(body)
        self.wfile.flush()

    def log_message(self, format: str, *args) -> None:
        return

    def do_POST(self) -> None:
        global _request_count

        if self.path != "/embed":
            self._send_json(404, {"error": "not found"})
            return

        try:
            request_id = next_request_id()
            content_length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(content_length)
            data = json.loads(raw_body.decode("utf-8"))

            # 解析参数
            queries: List[str] = data.get("queries", [])
            if not queries:
                self._send_json(400, {"error": "缺少 queries 字段或为空"})
                return

            model = data.get("model", DEFAULT_MODEL)
            batch_size = int(data.get("batch_size", 64))
            device = data.get("device", "auto")
            stream = parse_bool(data.get("stream", False))

            total_queries = len(queries)
            print(f"[REQ {request_id}] 收到 {total_queries} 条 query", flush=True)

            # 获取编码器
            encode_fn = get_encoder(model, device)

            if stream:
                # 流式输出进度
                self.close_connection = True
                self._send_stream_headers()

                try:
                    total_batches = max((total_queries + batch_size - 1) // batch_size, 1)

                    self._write_event({
                        "type": "status",
                        "message": "开始生成向量",
                        "total": total_queries,
                        "total_batches": total_batches,
                    })

                    all_vectors: List[List[float]] = []

                    for batch_idx, i in enumerate(range(0, total_queries, batch_size), start=1):
                        batch = queries[i : i + batch_size]
                        batch_vectors = encode_fn(batch, batch_size=len(batch), progress_callback=lambda x: None)
                        all_vectors.extend(batch_vectors)

                        processed = min(i + len(batch), total_queries)
                        percent = round(processed * 100 / total_queries, 2)

                        self._write_event({
                            "type": "progress",
                            "batch": batch_idx,
                            "total_batches": total_batches,
                            "processed": processed,
                            "total": total_queries,
                            "percent": percent,
                        })

                    with _lock:
                        _request_count += 1

                    self._write_event({
                        "type": "result",
                        "vectors": all_vectors,
                        "count": len(all_vectors),
                    })

                    print(f"[REQ {request_id}] 完成，返回 {len(all_vectors)} 个向量", flush=True)

                except BrokenPipeError:
                    print(f"[REQ {request_id}] 客户端断开连接", flush=True)
                except Exception as err:
                    try:
                        self._write_event({"type": "error", "error": str(err)})
                    except Exception:
                        pass
                    print(f"[REQ {request_id}] 错误: {err}", flush=True)

            else:
                # 非流式：批量处理后一次性返回
                all_vectors: List[List[float]] = []
                for i in range(0, total_queries, batch_size):
                    batch = queries[i : i + batch_size]
                    batch_vectors = encode_fn(batch, batch_size=len(batch), progress_callback=lambda x: None)
                    all_vectors.extend(batch_vectors)

                with _lock:
                    _request_count += 1

                print(f"[REQ {request_id}] 完成，返回 {len(all_vectors)} 个向量", flush=True)

                self._send_json(200, {
                    "message": "ok",
                    "vectors": all_vectors,
                    "count": len(all_vectors),
                })

        except KeyError as err:
            self._send_json(400, {"error": f"缺少必要字段: {err}"})
        except json.JSONDecodeError:
            self._send_json(400, {"error": "请求体不是合法 JSON"})
        except Exception as err:
            self._send_json(500, {"error": str(err)})


def run_server(host: str, port: int) -> None:
    server = ThreadingHTTPServer((host, port), EmbeddingHandler)
    print(f"Embedding server listening on http://{host}:{port}")
    print("API: POST /embed")
    print('  请求: {"queries": ["text1", "text2"], "batch_size": 64, "stream": true}')
    print('  响应: {"vectors": [[...], [...]], "count": 2}')
    server.serve_forever()


if __name__ == "__main__":
    run_server(host="0.0.0.0", port=8089)
