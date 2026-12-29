#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Resident single-GPU car intent service.

This service loads the vLLM model on startup and keeps it resident on one
fixed GPU. It exposes the same car backend endpoints used by
bos_gateway_single_gpu.py.
"""
import json
import logging
import os
import sys
import threading
import time
import uuid
from typing import Any, Callable, Dict, Iterator, List, Optional


SERVICE_GPU_ID = os.getenv("CAR_SERVICE_GPU_ID", "4").strip()
if SERVICE_GPU_ID and SERVICE_GPU_ID.lower() != "auto":
    os.environ["CUDA_VISIBLE_DEVICES"] = SERVICE_GPU_ID
os.environ.setdefault("PYTHONUNBUFFERED", "1")

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from car_intent_cache import (
    CACHE_DB_PATH,
    CACHE_ENABLED,
    normalize_cache_query,
    open_cache_db,
    sqlite_batch_get,
    sqlite_count,
    sqlite_upsert,
)
from car_intent_core import (
    ENFORCE_EAGER,
    _cache_prediction_from_parsed,
    _make_result_item,
    _parse_car_records_from_json,
    _prepare_batch_prompts,
    build_prompt,
    derive_output_path,
    load_records_from_car_csv,
    parse_model_json,
)


def _build_logger() -> logging.Logger:
    logger = logging.getLogger("car_resident_gpu_service")
    if logger.handlers:
        return logger

    level_name = os.getenv("CAR_SERVICE_LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    ))
    logger.setLevel(level)
    logger.addHandler(handler)
    logger.propagate = False
    return logger


logger = _build_logger()


def _emit_timing(stage: str, elapsed_sec: float, progress_cb: Optional[Callable[[str], None]] = None, **fields: Any) -> None:
    details = " ".join(f"{k}={v}" for k, v in fields.items() if v is not None)
    line = f"[TIMING] stage={stage} elapsed_sec={elapsed_sec:.3f}"
    if details:
        line = f"{line} {details}"
    logger.info(line)
    if progress_cb:
        progress_cb(line)


SERVICE_NAME = os.getenv("CAR_SERVICE_NAME", "car-resident-gpu4").strip()
SERVICE_PORT = os.getenv("CAR_SERVICE_PORT", "8090").strip()
DEFAULT_CAR_MODEL_PATH = os.getenv(
    "CAR_DEFAULT_MODEL_PATH",
    "/ssd3/qianxiyu/Qwen3-30B-A3B-Instruct-2507",
).strip()
RESIDENT_MAX_MODEL_LEN = int(os.getenv("CAR_RESIDENT_MAX_MODEL_LEN", "8192"))
RESIDENT_GPU_MEMORY_UTILIZATION = float(os.getenv("CAR_RESIDENT_GPU_MEMORY_UTILIZATION", "0.85"))
RESIDENT_DTYPE = os.getenv("CAR_RESIDENT_DTYPE", "bfloat16").strip()
SERVICE_TP_SIZE = 1

app = FastAPI(title="Car Intent Resident Single GPU Service", version="1.0.0")


class ModelParams(BaseModel):
    model: str = ""
    batch_size: int = 512
    max_seq_len: int = 8192
    tp_size: int = 1
    max_tokens: int = 128
    temperature: float = 0.0
    top_p: float = 1.0


class OutputConfig(BaseModel):
    user: str = "default"
    project: str = "default"


class ResidentCarInferReq(BaseModel):
    input_file: Optional[str] = None
    input_path: Optional[str] = None
    input_paths: Optional[List[str]] = None

    model_params: Optional[ModelParams] = None

    model_path: Optional[str] = None
    output_path: Optional[str] = None
    batch_size: int = 512
    max_seq_len: int = 8192
    tp_size: int = 1
    max_tokens: int = 128
    temperature: float = 0.0
    top_p: float = 1.0

    output_config: Optional[OutputConfig] = None
    task_id: Optional[str] = None

    def get_model_path(self) -> str:
        if self.model_params and self.model_params.model:
            return self.model_params.model
        if self.model_path:
            return self.model_path
        return DEFAULT_CAR_MODEL_PATH

    def get_batch_size(self) -> int:
        return self.model_params.batch_size if self.model_params else self.batch_size

    def get_max_seq_len(self) -> int:
        return self.model_params.max_seq_len if self.model_params else self.max_seq_len

    def get_tp_size(self) -> int:
        return self.model_params.tp_size if self.model_params else self.tp_size

    def get_max_tokens(self) -> int:
        return self.model_params.max_tokens if self.model_params else self.max_tokens

    def get_temperature(self) -> float:
        return self.model_params.temperature if self.model_params else self.temperature

    def get_top_p(self) -> float:
        return self.model_params.top_p if self.model_params else self.top_p


_model_lock = threading.Lock()
_service_lock = threading.Lock()
_task_state_lock = threading.Lock()
_current_task: Dict[str, Any] = {}
_llm: Any = None
_tokenizer: Any = None
_model_loaded_at: Optional[float] = None
_model_load_sec: Optional[float] = None
_query_cache_lock = threading.Lock()  # 保护 SQLite 连接与 pending 写缓冲
_cache_conn: Any = None
_cache_conn_ready = False
_pending_upserts: Dict[str, Dict[str, Any]] = {}  # 本任务累计待写入的 cache


def _normalize_model_id(model: str) -> str:
    model = (model or "").strip()
    if os.path.exists(model):
        return os.path.abspath(model)
    return model


def _validate_fixed_gpu() -> None:
    selector = (SERVICE_GPU_ID or "").strip().lower()
    if not selector or selector == "auto" or "," in selector:
        raise RuntimeError("resident service requires one fixed CAR_SERVICE_GPU_ID, not auto")


def _ensure_cache_db() -> None:
    """惰性打开共享 SQLite cache 连接（WAL，多后端并发安全）。"""
    global _cache_conn, _cache_conn_ready
    if not CACHE_ENABLED:
        return
    rows = None
    with _query_cache_lock:
        if _cache_conn_ready:
            return
        _cache_conn = open_cache_db(CACHE_DB_PATH)
        _cache_conn_ready = True
        rows = sqlite_count(_cache_conn)
    logger.info("cache sqlite opened | db=%s | rows=%s", CACHE_DB_PATH, rows)


def _batch_get_cached(queries) -> Dict[str, Dict[str, Any]]:
    """按 query 批量查库（实时读，能看到其他后端刚写入的 cache）。"""
    if not CACHE_ENABLED:
        return {}
    _ensure_cache_db()
    with _query_cache_lock:
        return sqlite_batch_get(_cache_conn, queries)


def _get_cached_prediction(query: str) -> Optional[Dict[str, Any]]:
    if not CACHE_ENABLED:
        return None
    cache_key = normalize_cache_query(query)
    if not cache_key:
        return None
    found = _batch_get_cached([cache_key])
    cached = found.get(cache_key)
    return cached if isinstance(cached, dict) else None


def _update_cached_prediction(query: str, parsed: Dict[str, Any]) -> None:
    """把 miss 结果累计到本任务的待写缓冲，任务结束时一次性批量 upsert。"""
    if not CACHE_ENABLED or not parsed.get("购买意向"):
        return
    cache_key = normalize_cache_query(query)
    if not cache_key:
        return
    value = _cache_prediction_from_parsed(parsed)
    with _query_cache_lock:
        _pending_upserts[cache_key] = value


def _flush_query_cache() -> None:
    """把本任务累计的 cache 批量 upsert 进 SQLite（一个事务，并发安全）。"""
    global _pending_upserts
    if not CACHE_ENABLED:
        return
    with _query_cache_lock:
        if not _pending_upserts:
            return
        items = list(_pending_upserts.items())
        _pending_upserts = {}
    _ensure_cache_db()
    t0 = time.time()
    with _query_cache_lock:
        n = sqlite_upsert(_cache_conn, items)
    logger.info("cache sqlite upsert | rows=%s | upsert_sec=%.3f", n, time.time() - t0)


def _query_cache_size() -> int:
    if not CACHE_ENABLED:
        return 0
    _ensure_cache_db()
    with _query_cache_lock:
        return sqlite_count(_cache_conn) if _cache_conn is not None else 0



def _load_model_once() -> None:
    global _llm, _tokenizer, _model_loaded_at, _model_load_sec

    with _model_lock:
        if _llm is not None:
            return

        _validate_fixed_gpu()
        os.environ["CUDA_VISIBLE_DEVICES"] = SERVICE_GPU_ID

        logger.info(
            "resident model loading start | service=%s | port=%s | gpu=%s | model=%s | max_model_len=%s",
            SERVICE_NAME,
            SERVICE_PORT,
            SERVICE_GPU_ID,
            DEFAULT_CAR_MODEL_PATH,
            RESIDENT_MAX_MODEL_LEN,
        )

        from transformers import AutoTokenizer
        from vllm import LLM

        t0 = time.time()
        try:
            _tokenizer = AutoTokenizer.from_pretrained(
                DEFAULT_CAR_MODEL_PATH,
                trust_remote_code=True,
                use_fast=True,
            )
        except Exception as exc:
            logger.warning("tokenizer loading failed, token stats disabled | err=%s", exc)
            _tokenizer = None

        _llm = LLM(
            model=DEFAULT_CAR_MODEL_PATH,
            trust_remote_code=True,
            dtype=RESIDENT_DTYPE,
            gpu_memory_utilization=RESIDENT_GPU_MEMORY_UTILIZATION,
            tensor_parallel_size=SERVICE_TP_SIZE,
            max_model_len=RESIDENT_MAX_MODEL_LEN,
            enforce_eager=ENFORCE_EAGER,
        )
        _model_load_sec = round(time.time() - t0, 3)
        _model_loaded_at = time.time()

        logger.info(
            "resident model loading done | service=%s | port=%s | gpu=%s | load_sec=%s",
            SERVICE_NAME,
            SERVICE_PORT,
            SERVICE_GPU_ID,
            _model_load_sec,
        )


def _normalize_inputs(req: ResidentCarInferReq) -> List[str]:
    if req.input_paths:
        inputs = [p for p in req.input_paths if p and str(p).strip()]
    elif req.input_path:
        inputs = [req.input_path]
    elif req.input_file:
        inputs = [req.input_file]
    else:
        raise HTTPException(status_code=400, detail="missing input_file/input_path/input_paths")

    abs_inputs: List[str] = []
    for path in inputs:
        abs_path = os.path.abspath(path)
        if not os.path.exists(abs_path):
            raise HTTPException(status_code=400, detail=f"input not found: {abs_path}")
        if not (abs_path.lower().endswith(".json") or abs_path.lower().endswith(".csv")):
            raise HTTPException(status_code=400, detail=f"car input only supports .json/.csv, got: {abs_path}")
        abs_inputs.append(abs_path)
    return abs_inputs


def _make_out_path(req: ResidentCarInferReq, inputs: List[str], in_path: str) -> str:
    cfg = req.output_config
    if cfg:
        base_dir = os.path.join("output", cfg.user, cfg.project, "result")
        os.makedirs(base_dir, exist_ok=True)
        stem, _ = os.path.splitext(os.path.basename(in_path))
        return os.path.join(base_dir, f"output_{stem}.json")

    if not req.output_path:
        return os.path.abspath(derive_output_path(in_path, prefix="output_"))

    out_path = os.path.abspath(req.output_path)
    if len(inputs) == 1:
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        return out_path

    os.makedirs(out_path, exist_ok=True)
    stem, _ = os.path.splitext(os.path.basename(in_path))
    return os.path.join(out_path, f"output_{stem}.json")


def _load_records(in_path: str) -> List[Dict[str, Any]]:
    lower = in_path.lower()
    if lower.endswith(".json"):
        return _parse_car_records_from_json(in_path)
    if lower.endswith(".csv"):
        return load_records_from_car_csv(in_path)
    raise ValueError(f"unsupported input suffix: {in_path}")


def _dedupe_records(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen = set()
    samples: List[Dict[str, Any]] = []
    for record in records:
        brand = (record.get("brand") or "").strip()
        query = (record.get("query") or "").strip()
        day = record.get("day")
        mobile_md5 = record.get("mobile_md5", "")
        mobile = str(record.get("mobile", "")).strip()

        if not brand or not query or day is None or day == "":
            continue

        key = (brand, day, query, mobile_md5, mobile)
        if key in seen:
            continue
        seen.add(key)
        samples.append(record)
    return samples


def _try_acquire_slot(task_id: str, mode: str, inputs: List[str]) -> None:
    acquired = _service_lock.acquire(blocking=False)
    if not acquired:
        with _task_state_lock:
            busy_task = dict(_current_task)
        raise HTTPException(
            status_code=503,
            detail={
                "message": "service busy",
                "current_task": busy_task or None,
                "service": SERVICE_NAME,
                "port": SERVICE_PORT,
                "gpu_id": SERVICE_GPU_ID,
            },
        )

    with _task_state_lock:
        _current_task.clear()
        _current_task.update({
            "task_id": task_id,
            "mode": mode,
            "inputs": inputs,
            "started_at": time.time(),
            "service": SERVICE_NAME,
            "port": SERVICE_PORT,
            "gpu_id": SERVICE_GPU_ID,
        })


def _release_slot() -> None:
    with _task_state_lock:
        _current_task.clear()
    if _service_lock.locked():
        _service_lock.release()


def _current_task_snapshot() -> Optional[Dict[str, Any]]:
    with _task_state_lock:
        if not _current_task:
            return None
        return dict(_current_task)


def _validate_request_params(req: ResidentCarInferReq) -> Dict[str, Any]:
    requested_model = req.get_model_path()
    if _normalize_model_id(requested_model) != _normalize_model_id(DEFAULT_CAR_MODEL_PATH):
        raise HTTPException(
            status_code=400,
            detail=(
                "resident service has one preloaded model; requested model does not match: "
                f"{requested_model}"
            ),
        )

    max_seq_len = req.get_max_seq_len()
    if max_seq_len > RESIDENT_MAX_MODEL_LEN:
        raise HTTPException(
            status_code=400,
            detail=f"max_seq_len={max_seq_len} exceeds resident max_model_len={RESIDENT_MAX_MODEL_LEN}",
        )

    return {
        "model_path": DEFAULT_CAR_MODEL_PATH,
        "batch_size": req.get_batch_size(),
        "max_seq_len": max_seq_len,
        "max_tokens": req.get_max_tokens(),
        "temperature": req.get_temperature(),
        "top_p": req.get_top_p(),
        "requested_tp_size": req.get_tp_size(),
    }


def _infer_records(
    records: List[Dict[str, Any]],
    batch_size: int,
    max_seq_len: int,
    max_tokens: int,
    temperature: float,
    top_p: float,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> List[Dict[str, Any]]:
    infer_wall_t0 = time.time()
    def emit(line: str) -> None:
        if progress_cb:
            progress_cb(line)

    dedupe_t0 = time.time()
    samples = _dedupe_records(records)
    dedupe_sec = time.time() - dedupe_t0
    num_samples = len(samples)
    _emit_timing("dedupe_records", dedupe_sec, progress_cb, input_records=len(records), samples=num_samples)

    emit(f"total_records={num_samples} batch={batch_size}")

    if num_samples == 0:
        return []

    cache_load_t0 = time.time()
    _ensure_cache_db()
    # 先算好每条样本的归一化 cache key，再一次性批量查库（实时读，能看到其他后端写的）
    for sample in samples:
        sample["_cache_key"] = normalize_cache_query(sample.get("query", ""))
    task_cache = _batch_get_cached([s["_cache_key"] for s in samples]) if CACHE_ENABLED else {}
    cache_load_sec = time.time() - cache_load_t0
    _emit_timing("cache_batch_get", cache_load_sec, progress_cb, unique_keys=len(task_cache), samples=num_samples)
    results: List[Optional[Dict[str, Any]]] = [None] * num_samples
    miss_samples: List[Dict[str, Any]] = []
    cache_hits = 0
    cache_scan_t0 = time.time()
    for index, sample in enumerate(samples):
        cache_key = sample.get("_cache_key")
        cached = task_cache.get(cache_key) if (CACHE_ENABLED and cache_key) else None
        if isinstance(cached, dict):
            results[index] = _make_result_item(sample, parsed=cached)
            cache_hits += 1
            continue
        sample["_result_index"] = index
        miss_samples.append(sample)
    cache_scan_sec = time.time() - cache_scan_t0
    _emit_timing("cache_scan_build_results", cache_scan_sec, progress_cb, hits=cache_hits, misses=len(miss_samples), samples=num_samples)

    emit(f"[CACHE] enabled={CACHE_ENABLED} hits={cache_hits} misses={len(miss_samples)} entries={_query_cache_size()}")
    emit(f"[TIMING] dedupe_sec={dedupe_sec:.3f} cache_load_sec={cache_load_sec:.3f} cache_scan_build_sec={cache_scan_sec:.3f}")
    if not miss_samples:
        emit("[CACHE] all records hit cache, skip model inference")
        return [item for item in results if item is not None]

    model_t0 = time.time()
    _load_model_once()
    _emit_timing("ensure_model_loaded", time.time() - model_t0, progress_cb, model_loaded=_llm is not None)

    from vllm import SamplingParams

    sampling_params = SamplingParams(
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
    )

    total_infer_time = 0.0
    total_in_tokens = 0
    total_out_tokens = 0

    num_miss_samples = len(miss_samples)
    cache_updates = 0
    for start_idx in range(0, num_miss_samples, batch_size):
        end_idx = min(start_idx + batch_size, num_miss_samples)
        batch = miss_samples[start_idx:end_idx]
        prompt_t0 = time.time()
        prompts, in_tok = _prepare_batch_prompts(batch, _tokenizer, max_seq_len)
        prompt_sec = time.time() - prompt_t0

        t0 = time.time()
        try:
            outputs = _llm.generate(prompts, sampling_params)
        except Exception as batch_exc:
            logger.warning(
                "resident batch inference failed; fallback to single rows | rows=%s-%s | error=%r",
                start_idx,
                end_idx - 1,
                batch_exc,
            )
            outputs = []
            for row_offset, prompt in enumerate(prompts):
                item = batch[row_offset]
                try:
                    single_outputs = _llm.generate([prompt], sampling_params)
                    outputs.append(single_outputs[0] if single_outputs else None)
                except Exception as row_exc:
                    logger.error(
                        "resident row inference failed; default result used | index=%s | error=%r | query=%s",
                        start_idx + row_offset,
                        row_exc,
                        (item.get("query", "") or "")[:300],
                    )
                    outputs.append(None)
        batch_time = time.time() - t0
        total_infer_time += batch_time
        total_in_tokens += in_tok

        parse_t0 = time.time()
        out_tok = 0
        for offset, item in enumerate(batch):
            output = outputs[offset] if offset < len(outputs) else None
            raw = output.outputs[0].text if output is not None and output.outputs else ""
            if _tokenizer is not None:
                out_tok += len(_tokenizer.encode(raw, add_special_tokens=False))

            parsed = parse_model_json(raw)
            if isinstance(parsed, list):
                parsed = parsed[0] if parsed and isinstance(parsed[0], dict) else {}

            result_index = int(item.get("_result_index", len(results)))
            if output is None:
                result_item = _make_result_item(
                    item,
                    row_error="single_row_inference_failed",
                    row_error_detail="resident row inference failed",
                )
            else:
                if not isinstance(parsed, dict):
                    parsed = {}
                result_item = _make_result_item(item, parsed=parsed)
                _update_cached_prediction(item.get("query", ""), parsed)
                if parsed.get("购买意向"):
                    cache_updates += 1
            results[result_index] = result_item

        parse_build_sec = time.time() - parse_t0
        total_out_tokens += out_tok
        batch_count = len(batch)
        qps = batch_count / batch_time if batch_time > 0 else 0.0
        _emit_timing(
            "batch_total",
            prompt_sec + batch_time + parse_build_sec,
            progress_cb,
            miss_done=end_idx,
            miss_total=num_miss_samples,
            batch=batch_count,
            prompt_sec=f"{prompt_sec:.3f}",
            model_sec=f"{batch_time:.3f}",
            parse_build_sec=f"{parse_build_sec:.3f}",
            qps=f"{qps:.2f}",
        )
        if _tokenizer is None:
            emit(f"[进度] miss={end_idx}/{num_miss_samples} | total={cache_hits + end_idx}/{num_samples} | batch={batch_count} | {batch_time:.2f}s | QPS={qps:.2f}")
        else:
            in_tps = in_tok / batch_time if batch_time > 0 else 0.0
            out_tps = out_tok / batch_time if batch_time > 0 else 0.0
            emit(
                f"[进度] miss={end_idx}/{num_miss_samples} | total={cache_hits + end_idx}/{num_samples} | batch={batch_count} | {batch_time:.2f}s | "
                f"QPS={qps:.2f} | in={in_tps:.0f} tok/s | out={out_tps:.0f} tok/s"
            )

    cache_flush_t0 = time.time()
    _flush_query_cache()
    cache_flush_sec = time.time() - cache_flush_t0
    _emit_timing("cache_flush", cache_flush_sec, progress_cb, updates=cache_updates)
    total_wall_sec = time.time() - infer_wall_t0
    emit(f"[CACHE] summary hits={cache_hits} misses={num_miss_samples} updates={cache_updates} entries={_query_cache_size()}")
    emit(f"[TIMING] infer_wall_sec={total_wall_sec:.3f} model_infer_sec={total_infer_time:.3f} cache_flush_sec={cache_flush_sec:.3f}")
    logger.info(
        "resident inference done | records=%s | cache_hits=%s | cache_misses=%s | cache_updates=%s | infer_sec=%.3f | in_tokens=%s | out_tokens=%s | dedupe_sec=%.3f | cache_load_sec=%.3f | cache_scan_build_sec=%.3f | cache_flush_sec=%.3f | wall_sec=%.3f",
        num_samples,
        cache_hits,
        num_miss_samples,
        cache_updates,
        total_infer_time,
        total_in_tokens,
        total_out_tokens,
        dedupe_sec,
        cache_load_sec,
        cache_scan_sec,
        cache_flush_sec,
        total_wall_sec,
    )
    return [item for item in results if item is not None]


def _run_file(
    req: ResidentCarInferReq,
    inputs: List[str],
    in_path: str,
    params: Dict[str, Any],
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    file_t0 = time.time()
    out_path = _make_out_path(req, inputs, in_path)

    load_t0 = time.time()
    records = _load_records(in_path)
    load_sec = time.time() - load_t0
    _emit_timing("load_records", load_sec, progress_cb, input=in_path, records=len(records))
    if progress_cb:
        progress_cb(f"[TIMING] load_records_sec={load_sec:.3f} records={len(records)}")

    infer_t0 = time.time()
    results = _infer_records(
        records=records,
        batch_size=params["batch_size"],
        max_seq_len=params["max_seq_len"],
        max_tokens=params["max_tokens"],
        temperature=params["temperature"],
        top_p=params["top_p"],
        progress_cb=progress_cb,
    )
    infer_wall_sec = time.time() - infer_t0
    _emit_timing("infer_records", infer_wall_sec, progress_cb, records=len(records), results=len(results))

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    dump_t0 = time.time()
    with open(out_path, "w", encoding="utf-8") as fp:
        json.dump(results, fp, ensure_ascii=False, indent=2)
    json_dump_sec = time.time() - dump_t0
    output_size = os.path.getsize(out_path) if os.path.exists(out_path) else 0
    _emit_timing("json_dump", json_dump_sec, progress_cb, output=out_path, results=len(results), bytes=output_size)
    file_wall_sec = time.time() - file_t0
    _emit_timing("file_total", file_wall_sec, progress_cb, input=in_path, output=out_path, records=len(records), results=len(results))

    if progress_cb:
        progress_cb(
            f"[TIMING] infer_wall_sec={infer_wall_sec:.3f} json_dump_sec={json_dump_sec:.3f} "
            f"file_wall_sec={file_wall_sec:.3f} output_bytes={output_size}"
        )
    logger.info(
        "resident file done | input=%s | output=%s | records=%s | results=%s | load_sec=%.3f | infer_wall_sec=%.3f | json_dump_sec=%.3f | file_wall_sec=%.3f | output_bytes=%s",
        in_path,
        out_path,
        len(records),
        len(results),
        load_sec,
        infer_wall_sec,
        json_dump_sec,
        file_wall_sec,
        output_size,
    )

    return {
        "input_file": in_path,
        "output_file": out_path,
        "num_records": len(records),
        "num_results": len(results),
    }


def _health_payload() -> Dict[str, Any]:
    return {
        "ok": True,
        "mode": "resident_single_gpu",
        "service": SERVICE_NAME,
        "port": SERVICE_PORT,
        "gpu_id": SERVICE_GPU_ID,
        "cuda_visible_devices": os.getenv("CUDA_VISIBLE_DEVICES", ""),
        "model_loaded": _llm is not None,
        "model": DEFAULT_CAR_MODEL_PATH,
        "model_loaded_at": _model_loaded_at,
        "model_load_sec": _model_load_sec,
        "max_model_len": RESIDENT_MAX_MODEL_LEN,
        "gpu_memory_utilization": RESIDENT_GPU_MEMORY_UTILIZATION,
        "busy": _service_lock.locked(),
        "current_task": _current_task_snapshot(),
        "tp_size": SERVICE_TP_SIZE,
        "cache_enabled": CACHE_ENABLED,
        "cache_path": CACHE_DB_PATH,
        "cache_entries": _query_cache_size(),
        "enforce_eager": ENFORCE_EAGER,
    }


@app.on_event("startup")
def _on_startup() -> None:
    _ensure_cache_db()
    _load_model_once()


@app.get("/health")
def health() -> Dict[str, Any]:
    return _health_payload()


@app.post("/car/infer_file")
def car_infer_file(req: ResidentCarInferReq) -> Dict[str, Any]:
    task_id = (req.task_id or uuid.uuid4().hex).strip()
    inputs = _normalize_inputs(req)
    params = _validate_request_params(req)

    _try_acquire_slot(task_id, mode="sync", inputs=inputs)
    started_at = time.time()
    output_files: List[str] = []
    file_results: List[Dict[str, Any]] = []
    try:
        for in_path in inputs:
            result = _run_file(req, inputs, in_path, params)
            output_files.append(result["output_file"])
            file_results.append(result)

        return {
            "ok": True,
            "mode": "resident_single_gpu",
            "task_id": task_id,
            "service": SERVICE_NAME,
            "service_port": SERVICE_PORT,
            "gpu_id": SERVICE_GPU_ID,
            "picked_gpus": SERVICE_GPU_ID,
            "model_params": {
                "model": DEFAULT_CAR_MODEL_PATH,
                "batch_size": params["batch_size"],
                "max_seq_len": params["max_seq_len"],
                "requested_tp_size": params["requested_tp_size"],
                "effective_tp_size": SERVICE_TP_SIZE,
                "max_tokens": params["max_tokens"],
                "temperature": params["temperature"],
                "top_p": params["top_p"],
            },
            "output_paths": output_files,
            "output_files": output_files,
            "files": file_results,
            "elapsed_sec": round(time.time() - started_at, 2),
        }
    finally:
        _release_slot()


@app.post("/car/infer_file_stream")
def car_infer_file_stream(req: ResidentCarInferReq) -> StreamingResponse:
    task_id = (req.task_id or uuid.uuid4().hex).strip()
    inputs = _normalize_inputs(req)
    params = _validate_request_params(req)

    _try_acquire_slot(task_id, mode="stream", inputs=inputs)
    started_at = time.time()

    def gen() -> Iterator[str]:
        output_files: List[str] = []
        try:
            yield (
                f"[TASK START] task_id={task_id} mode=resident_stream service={SERVICE_NAME} "
                f"port={SERVICE_PORT} gpu={SERVICE_GPU_ID} files={len(inputs)}\n"
            )
            yield f"[模型加载] 完成，常驻模型已加载：{DEFAULT_CAR_MODEL_PATH} | load_sec={_model_load_sec}\n"
            yield (
                f"[PARAMS] batch_size={params['batch_size']} requested_tp_size={params['requested_tp_size']} "
                f"effective_tp_size={SERVICE_TP_SIZE} max_seq_len={params['max_seq_len']} "
                f"max_tokens={params['max_tokens']} temperature={params['temperature']} top_p={params['top_p']}\n\n"
            )

            for index, in_path in enumerate(inputs, start=1):
                out_path = _make_out_path(req, inputs, in_path)
                yield f"[FILE {index}/{len(inputs)}] input={in_path}\n"
                yield f"[FILE {index}/{len(inputs)}] output={out_path}\n"

                def progress(line: str) -> None:
                    progress_buffer.append(line)

                progress_buffer: List[str] = []
                result = _run_file(req, inputs, in_path, params, progress_cb=progress)
                for line in progress_buffer:
                    yield line + "\n"

                output_files.append(result["output_file"])
                payload = {
                    "output_file": result["output_file"],
                    "index": index,
                    "total": len(inputs),
                    "num_results": result["num_results"],
                }
                yield "event: file_done\n"
                yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
                yield f"[FILE DONE] output_path={result['output_file']}\n\n"

            done_payload = {
                "ok": True,
                "task_id": task_id,
                "mode": "resident_single_gpu",
                "service": SERVICE_NAME,
                "service_port": SERVICE_PORT,
                "gpu_id": SERVICE_GPU_ID,
                "output_files": output_files,
                "output_paths": output_files,
                "elapsed_sec": round(time.time() - started_at, 2),
            }
            yield "event: done\n"
            yield f"data: {json.dumps(done_payload, ensure_ascii=False)}\n\n"
            yield (
                f"[TASK END] task_id={task_id} status=done elapsed_sec={round(time.time() - started_at, 2)} "
                f"service={SERVICE_NAME} port={SERVICE_PORT} gpu={SERVICE_GPU_ID}\n"
            )
            yield "[ALL DONE]\n"
        except Exception as exc:
            logger.exception("resident stream task failed | task_id=%s", task_id)
            yield f"[ERROR] {exc}\n"
        finally:
            _release_slot()

    return StreamingResponse(gen(), media_type="text/plain")
