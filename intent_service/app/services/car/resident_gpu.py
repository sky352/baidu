#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Resident single-GPU car intent backend service."""
import asyncio
import json
import logging
import os
import sys
import threading
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Callable, Dict, List, Optional

SERVICE_GPU_ID = os.getenv("CAR_SERVICE_GPU_ID", "4").strip()
if SERVICE_GPU_ID and SERVICE_GPU_ID.lower() != "auto":
    os.environ["CUDA_VISIBLE_DEVICES"] = SERVICE_GPU_ID
os.environ.setdefault("PYTHONUNBUFFERED", "1")

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from app.core.car.resident import (
    CACHE_ENABLED,
    CACHE_PATH,
    CACHE_SAVE_INTERVAL,
    ENFORCE_EAGER,
    _cache_prediction_from_parsed,
    _dedupe_records,
    _is_cacheable_prediction,
    _load_query_cache,
    _make_result_item,
    _normalize_cache_query,
    _output_token_count,
    _parse_car_records_from_json,
    _prepare_batch_prompts,
    _save_query_cache,
    load_records_from_car_csv,
    parse_model_json,
)
from app.services.car.common import (
    ModelParams,
    OutputConfig,
    make_out_path as _make_out_path,
    normalize_inputs as _normalize_inputs,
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

SERVICE_NAME = os.getenv("CAR_SERVICE_NAME", "car-resident-gpu4").strip()
SERVICE_PORT = os.getenv("CAR_SERVICE_PORT", "8090").strip()
DEFAULT_CAR_MODEL_PATH = os.getenv(
    "CAR_DEFAULT_MODEL_PATH",
    "",
).strip()
RESIDENT_MAX_MODEL_LEN = int(os.getenv("CAR_RESIDENT_MAX_MODEL_LEN", "8192"))
RESIDENT_GPU_MEMORY_UTILIZATION = float(os.getenv("CAR_RESIDENT_GPU_MEMORY_UTILIZATION", "0.85"))
RESIDENT_DTYPE = os.getenv("CAR_RESIDENT_DTYPE", "bfloat16").strip()
SERVICE_TP_SIZE = 1



class TaskCanceled(Exception):
    """客户端断开后，在两个批次之间中止推理。"""


@asynccontextmanager
async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """服务启动时加载缓存和常驻模型，退出时落盘未保存的缓存。"""
    _ensure_query_cache_loaded()
    _load_model_once()
    yield
    _flush_query_cache()


app = FastAPI(title="Car Intent Resident Single GPU Service", version="1.0.0", lifespan=_lifespan)


class ResidentCarInferReq(BaseModel):
    """常驻单卡推理请求。"""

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
        """获取请求使用的模型路径。"""
        if self.model_params and self.model_params.model:
            return self.model_params.model
        if self.model_path:
            return self.model_path
        return DEFAULT_CAR_MODEL_PATH

    def get_batch_size(self) -> int:
        """获取批处理大小。"""
        return self.model_params.batch_size if self.model_params else self.batch_size

    def get_max_seq_len(self) -> int:
        """获取最大序列长度。"""
        return self.model_params.max_seq_len if self.model_params else self.max_seq_len

    def get_tp_size(self) -> int:
        """获取张量并行大小。"""
        return self.model_params.tp_size if self.model_params else self.tp_size

    def get_max_tokens(self) -> int:
        """获取最大生成 token 数。"""
        return self.model_params.max_tokens if self.model_params else self.max_tokens

    def get_temperature(self) -> float:
        """获取采样温度。"""
        return self.model_params.temperature if self.model_params else self.temperature

    def get_top_p(self) -> float:
        """获取 top_p 采样参数。"""
        return self.model_params.top_p if self.model_params else self.top_p


_model_lock = threading.Lock()
_service_lock = threading.Lock()
_task_state_lock = threading.Lock()
_query_cache_lock = threading.Lock()
_current_task: Dict[str, Any] = {}
_llm: Any = None
_tokenizer: Any = None
_model_loaded_at: Optional[float] = None
_model_load_sec: Optional[float] = None
_query_cache: Dict[str, Dict[str, Any]] = {}
_query_cache_loaded = False
_query_cache_updates_since_save = 0


def _normalize_model_id(model: str) -> str:
    """标准化模型标识，便于比较本地路径和请求值。"""
    model = (model or "").strip()
    if os.path.exists(model):
        return os.path.abspath(model)
    return model


def _validate_fixed_gpu() -> None:
    """校验常驻服务只绑定一张固定 GPU。"""
    selector = (SERVICE_GPU_ID or "").strip().lower()
    if not selector or selector == "auto" or "," in selector:
        raise RuntimeError("resident service requires one fixed CAR_SERVICE_GPU_ID, not auto")


def _ensure_query_cache_loaded() -> None:
    """按需加载查询缓存。"""
    global _query_cache, _query_cache_loaded
    if not CACHE_ENABLED:
        return
    with _query_cache_lock:
        if _query_cache_loaded:
            return
        _query_cache = _load_query_cache(CACHE_PATH)
        _query_cache_loaded = True


def _get_cached_prediction(query: str) -> Optional[Dict[str, Any]]:
    """从查询缓存中读取推理结果。"""
    if not CACHE_ENABLED:
        return None
    _ensure_query_cache_loaded()
    cache_key = _normalize_cache_query(query)
    if not cache_key:
        return None
    with _query_cache_lock:
        cached = _query_cache.get(cache_key)
        return dict(cached) if isinstance(cached, dict) else None


def _update_cached_prediction(query: str, parsed: Dict[str, Any]) -> None:
    """更新查询缓存并按配置落盘。"""
    global _query_cache_updates_since_save
    if not CACHE_ENABLED or not _is_cacheable_prediction(parsed):
        return
    cache_key = _normalize_cache_query(query)
    if not cache_key:
        return

    should_save = False
    with _query_cache_lock:
        _query_cache[cache_key] = _cache_prediction_from_parsed(parsed)
        _query_cache_updates_since_save += 1
        should_save = CACHE_SAVE_INTERVAL > 0 and _query_cache_updates_since_save >= CACHE_SAVE_INTERVAL
        if should_save:
            _query_cache_updates_since_save = 0
            cache_snapshot = dict(_query_cache)
        else:
            cache_snapshot = None
    if should_save and cache_snapshot is not None:
        _save_query_cache(cache_snapshot, CACHE_PATH)


def _flush_query_cache() -> None:
    """将未保存的查询缓存写入文件。"""
    global _query_cache_updates_since_save
    if not CACHE_ENABLED:
        return
    with _query_cache_lock:
        if not _query_cache_loaded or _query_cache_updates_since_save <= 0:
            return
        cache_snapshot = dict(_query_cache)
        _query_cache_updates_since_save = 0
    _save_query_cache(cache_snapshot, CACHE_PATH)


def _query_cache_size() -> int:
    """获取当前查询缓存条目数。"""
    if not CACHE_ENABLED:
        return 0
    _ensure_query_cache_loaded()
    with _query_cache_lock:
        return len(_query_cache)


def _load_model_once() -> None:
    """启动时加载并常驻 vLLM 模型。"""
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


def _load_records(in_path: str) -> List[Dict[str, Any]]:
    """按文件后缀加载汽车意图输入记录。"""
    lower = in_path.lower()
    if lower.endswith(".json"):
        return _parse_car_records_from_json(in_path)
    if lower.endswith(".csv"):
        return load_records_from_car_csv(in_path)
    raise ValueError(f"unsupported input suffix: {in_path}")


def _try_acquire_slot(task_id: str, mode: str, inputs: List[str]) -> None:
    """获取常驻服务单任务执行锁。"""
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
    """释放常驻服务单任务执行锁。"""
    with _task_state_lock:
        _current_task.clear()
    if _service_lock.locked():
        _service_lock.release()


def _current_task_snapshot() -> Optional[Dict[str, Any]]:
    """获取当前任务状态快照。"""
    with _task_state_lock:
        return dict(_current_task) if _current_task else None


def _validate_request_params(req: ResidentCarInferReq) -> Dict[str, Any]:
    """校验常驻模型请求参数并返回生效参数。"""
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
    should_stop: Optional[Callable[[], bool]] = None,
) -> List[Dict[str, Any]]:
    """执行记录去重、缓存命中和常驻模型推理。"""
    samples = _dedupe_records(records)
    num_samples = len(samples)

    def emit(line: str) -> None:
        """输出推理进度。"""
        if progress_cb:
            progress_cb(line)

    emit(f"total_records={num_samples} batch={batch_size}")
    if num_samples == 0:
        return []

    _ensure_query_cache_loaded()
    results: List[Optional[Dict[str, Any]]] = [None] * num_samples
    miss_samples: List[Dict[str, Any]] = []
    cache_hits = 0
    for index, sample in enumerate(samples):
        cached = _get_cached_prediction(sample.get("query", ""))
        if cached:
            results[index] = _make_result_item(sample, parsed=cached)
            cache_hits += 1
            continue
        sample["_result_index"] = index
        miss_samples.append(sample)

    emit(
        f"[CACHE] enabled={CACHE_ENABLED} hits={cache_hits} "
        f"misses={len(miss_samples)} entries={_query_cache_size()}"
    )
    if not miss_samples:
        emit("[CACHE] all records hit cache, skip model inference")
        return [item for item in results if item is not None]

    _load_model_once()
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
        if should_stop is not None and should_stop():
            _flush_query_cache()
            raise TaskCanceled(f"stopped after {start_idx}/{num_miss_samples} inferred rows")
        end_idx = min(start_idx + batch_size, num_miss_samples)
        batch = miss_samples[start_idx:end_idx]
        prompts, in_tok = _prepare_batch_prompts(batch, _tokenizer, max_seq_len)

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

        out_tok = 0
        for offset, item in enumerate(batch):
            output = outputs[offset] if offset < len(outputs) else None
            raw = output.outputs[0].text if output is not None and output.outputs else ""
            out_tok += _output_token_count(output)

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
                if _is_cacheable_prediction(parsed):
                    cache_updates += 1
            results[result_index] = result_item

        total_out_tokens += out_tok
        batch_count = len(batch)
        qps = batch_count / batch_time if batch_time > 0 else 0.0
        if _tokenizer is None:
            emit(
                f"[进度] miss={end_idx}/{num_miss_samples} | "
                f"total={cache_hits + end_idx}/{num_samples} | "
                f"batch={batch_count} | {batch_time:.2f}s | QPS={qps:.2f}"
            )
        else:
            in_tps = in_tok / batch_time if batch_time > 0 else 0.0
            out_tps = out_tok / batch_time if batch_time > 0 else 0.0
            emit(
                f"[进度] miss={end_idx}/{num_miss_samples} | "
                f"total={cache_hits + end_idx}/{num_samples} | "
                f"batch={batch_count} | {batch_time:.2f}s | QPS={qps:.2f} | "
                f"in={in_tps:.0f} tok/s | out={out_tps:.0f} tok/s"
            )

    _flush_query_cache()
    emit(
        f"[CACHE] summary hits={cache_hits} misses={num_miss_samples} "
        f"updates={cache_updates} entries={_query_cache_size()}"
    )
    logger.info(
        "resident inference done | records=%s | cache_hits=%s | cache_misses=%s | "
        "cache_updates=%s | infer_sec=%.3f | in_tokens=%s | out_tokens=%s",
        num_samples,
        cache_hits,
        num_miss_samples,
        cache_updates,
        total_infer_time,
        total_in_tokens,
        total_out_tokens,
    )
    return [item for item in results if item is not None]


def _run_file(
    req: ResidentCarInferReq,
    inputs: List[str],
    in_path: str,
    params: Dict[str, Any],
    progress_cb: Optional[Callable[[str], None]] = None,
    should_stop: Optional[Callable[[], bool]] = None,
) -> Dict[str, Any]:
    """执行单个输入文件推理并写出结果文件。"""
    out_path = _make_out_path(req, inputs, in_path)
    records = _load_records(in_path)
    results = _infer_records(
        records=records,
        batch_size=params["batch_size"],
        max_seq_len=params["max_seq_len"],
        max_tokens=params["max_tokens"],
        temperature=params["temperature"],
        top_p=params["top_p"],
        progress_cb=progress_cb,
        should_stop=should_stop,
    )

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fp:
        json.dump(results, fp, ensure_ascii=False, indent=2)

    return {
        "input_file": in_path,
        "output_file": out_path,
        "num_records": len(records),
        "num_results": len(results),
    }


def _health_payload() -> Dict[str, Any]:
    """构造健康检查响应。"""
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
        "cache_path": CACHE_PATH,
        "cache_entries": _query_cache_size(),
        "enforce_eager": ENFORCE_EAGER,
    }


@app.get("/health")
def health() -> Dict[str, Any]:
    """返回常驻服务健康状态。"""
    return _health_payload()


@app.post("/car/infer_file")
def car_infer_file(req: ResidentCarInferReq) -> Dict[str, Any]:
    """同步执行汽车意图文件推理。"""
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
async def car_infer_file_stream(req: ResidentCarInferReq) -> StreamingResponse:
    """流式执行汽车意图文件推理；客户端断开后在当前批次结束时停止。"""
    task_id = (req.task_id or uuid.uuid4().hex).strip()
    inputs = _normalize_inputs(req)
    params = _validate_request_params(req)

    _try_acquire_slot(task_id, mode="stream", inputs=inputs)
    started_at = time.time()
    loop = asyncio.get_running_loop()
    events: "asyncio.Queue[Optional[str]]" = asyncio.Queue()
    stop_requested = threading.Event()

    def emit(line: Optional[str]) -> None:
        try:
            loop.call_soon_threadsafe(events.put_nowait, line)
        except RuntimeError:
            pass  # event loop already closed during shutdown

    def worker() -> None:
        """在后台线程执行推理，逐行推送进度；无论成功与否都释放服务锁。"""
        output_files: List[str] = []
        try:
            emit(
                f"[TASK START] task_id={task_id} mode=resident_stream service={SERVICE_NAME} "
                f"port={SERVICE_PORT} gpu={SERVICE_GPU_ID} files={len(inputs)}\n"
            )
            emit(f"[模型加载] 完成，常驻模型已加载：{DEFAULT_CAR_MODEL_PATH} | load_sec={_model_load_sec}\n")
            emit(
                f"[PARAMS] batch_size={params['batch_size']} requested_tp_size={params['requested_tp_size']} "
                f"effective_tp_size={SERVICE_TP_SIZE} max_seq_len={params['max_seq_len']} "
                f"max_tokens={params['max_tokens']} temperature={params['temperature']} top_p={params['top_p']}\n\n"
            )

            for index, in_path in enumerate(inputs, start=1):
                out_path = _make_out_path(req, inputs, in_path)
                emit(f"[FILE {index}/{len(inputs)}] input={in_path}\n")
                emit(f"[FILE {index}/{len(inputs)}] output={out_path}\n")

                result = _run_file(
                    req,
                    inputs,
                    in_path,
                    params,
                    progress_cb=lambda line: emit(line + "\n"),
                    should_stop=stop_requested.is_set,
                )

                output_files.append(result["output_file"])
                payload = {
                    "output_file": result["output_file"],
                    "index": index,
                    "total": len(inputs),
                    "num_results": result["num_results"],
                }
                emit("event: file_done\n")
                emit(f"data: {json.dumps(payload, ensure_ascii=False)}\n\n")
                emit(f"[FILE DONE] output_path={result['output_file']}\n\n")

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
            emit("event: done\n")
            emit(f"data: {json.dumps(done_payload, ensure_ascii=False)}\n\n")
            emit(
                f"[TASK END] task_id={task_id} status=done elapsed_sec={round(time.time() - started_at, 2)} "
                f"service={SERVICE_NAME} port={SERVICE_PORT} gpu={SERVICE_GPU_ID}\n"
            )
            emit("[ALL DONE]\n")
        except TaskCanceled as exc:
            logger.warning("resident stream task canceled | task_id=%s | %s", task_id, exc)
            emit(f"[CANCELED] {exc}\n")
        except Exception as exc:
            logger.exception("resident stream task failed | task_id=%s", task_id)
            emit(f"[ERROR] {exc}\n")
        finally:
            _release_slot()
            emit(None)

    try:
        threading.Thread(target=worker, name=f"car-stream-{task_id[:12]}", daemon=True).start()
    except Exception:
        _release_slot()
        raise

    async def gen() -> AsyncIterator[str]:
        try:
            while True:
                line = await events.get()
                if line is None:
                    return
                yield line
        finally:
            stop_requested.set()

    return StreamingResponse(gen(), media_type="text/plain")
