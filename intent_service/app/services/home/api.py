#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""FastAPI service for deploy home intent tasks.

This service is independent from the existing 8091 car service. It intentionally
keeps the same async shape:
    POST /async_submit -> task_id
    GET  /get/{task_id} -> status/result
"""
import asyncio
import logging
import os
import traceback
import time
import uuid
from typing import Any, Dict, Literal, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from app.core.home.inference import load_resident_model, resident_model_status, set_progress_callback
from app.pipelines.home import (
    is_car_prompt_id,
    resolve_prompt_id,
    resolve_scene,
    run_home_pipeline,
)

app = FastAPI(title="Home Intent Deploy Service", version="0.1.0")

TASK_STORE: Dict[str, Dict[str, Any]] = {}
TASK_RUNNERS: Dict[str, asyncio.Task] = {}
TASK_LOCK = asyncio.Lock()
LOG_FORMAT = "%(asctime)s %(levelname)s [%(process)d] %(name)s: %(message)s"
LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
LOGGER = logging.getLogger("uvicorn.error")


def _configure_logging():
    """配置服务日志。"""
    formatter = logging.Formatter(LOG_FORMAT, LOG_DATE_FORMAT)
    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT, datefmt=LOG_DATE_FORMAT)
    for logger_name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        logger = logging.getLogger(logger_name)
        logger.setLevel(logging.INFO)
        for handler in logger.handlers:
            handler.setFormatter(formatter)


_configure_logging()


def _service_context() -> Dict[str, Any]:
    """构造服务运行上下文。"""
    return {
        "service": "home-intent-deploy",
        "port": os.getenv("HOME_SERVICE_PORT"),
        "gpu": os.getenv("HOME_SERVICE_GPU_ID"),
        "runtime_root": os.getenv("HOME_RUNTIME_ROOT"),
        "model_path": os.getenv("HOME_MODEL_PATH"),
        "bos_host": os.getenv("HOME_BOS_HOST") or os.getenv("bosHost") or os.getenv("BOS_HOST"),
        "bos_bucket": os.getenv("HOME_BOS_BUCKET") or os.getenv("bosBucket") or os.getenv("BOS_BUCKET"),
        "bos_input": "%s/%s" % (
            os.getenv("HOME_BOS_INPUT_HOST") or os.getenv("HOME_BOS_HOST") or "bj.bcebos.com",
            os.getenv("HOME_BOS_INPUT_BUCKET") or os.getenv("HOME_BOS_BUCKET") or "<not-configured>",
        ),
        "bos_output": "%s/%s" % (
            os.getenv("HOME_BOS_OUTPUT_HOST") or os.getenv("HOME_BOS_HOST") or "bj.bcebos.com",
            os.getenv("HOME_BOS_OUTPUT_BUCKET") or os.getenv("BOS_OUT_BUCKET") or "<not-configured>",
        ),
    }


def _log_stage(stage: str, **kwargs):
    """记录流水线阶段日志。"""
    parts = [f"stage={stage}"]
    payload = dict(_service_context())
    payload.update(kwargs)
    for key, value in payload.items():
        if value is None:
            continue
        parts.append(f"{key}={value}")
    LOGGER.info(" | ".join(parts))


def _load_resident_model():
    """加载常驻模型。"""
    model_path = os.getenv("HOME_MODEL_PATH", "").strip()
    if not model_path:
        raise RuntimeError("HOME_MODEL_PATH must be configured")
    max_model_len = int(os.getenv("HOME_LLM_MAX_MODEL_LEN", "4096"))
    gpu_memory_utilization = float(os.getenv("HOME_LLM_GPU_MEMORY_UTILIZATION", "0.75"))
    max_num_seqs_raw = os.getenv("HOME_LLM_MAX_NUM_SEQS", "16")
    max_num_seqs = int(max_num_seqs_raw) if max_num_seqs_raw else None
    load_resident_model(
        model_path=model_path,
        tensor_parallel_size=int(os.getenv("HOME_LLM_TP_SIZE", "1")),
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_memory_utilization,
        max_num_seqs=max_num_seqs,
    )


class HomeTaskReq(BaseModel):
    """定义家庭意图任务请求模型。"""
    taskID: Optional[str] = None
    task_id: Optional[str] = None
    taskType: str = "se"
    inputObjectKey: Optional[str] = None
    outputObjectKey: Optional[str] = None
    version: Optional[Literal["a", "c"]] = None
    scene: Optional[str] = None
    promptID: Optional[str] = None
    prompt_id: Optional[str] = None
    industry: Optional[str] = None
    input_url: Optional[str] = None
    input_bos_config: Optional[Dict[str, Any]] = None
    input_local_path: Optional[str] = None
    prompt: Optional[str] = None
    promptTemplate: Optional[str] = None
    promptPath: Optional[str] = None
    prompt_path: Optional[str] = None
    promptRoot: Optional[str] = None
    prompt_root: Optional[str] = None

    # Optional runtime controls.
    runLLM: Optional[bool] = None
    maxQueries: Optional[int] = None
    keywordsPath: Optional[str] = None
    modelPath: Optional[str] = None
    llmBatchSize: Optional[int] = None
    maxTokens: Optional[int] = None
    temperature: Optional[float] = None
    topP: Optional[float] = None
    tpSize: Optional[int] = None
    runtimeRoot: Optional[str] = None

    # Optional BOS overrides. If omitted, the service uses env variables:
    # HOME_BOS_AK/HOME_BOS_SK/HOME_BOS_BUCKET/HOME_BOS_HOST or bosAK/bosSK.
    bosAK: Optional[str] = None
    bosSK: Optional[str] = None
    bosBucket: Optional[str] = None
    bosHost: Optional[str] = None
    output_bos_config: Optional[Dict[str, Any]] = None


@app.on_event("startup")
def _startup_log():
    """记录服务启动信息。"""
    _log_stage("resident_model_loading")
    _load_resident_model()
    _log_stage("service_startup", **resident_model_status())


@app.get("/health")
def health():
    """返回服务健康状态。"""
    active = len([item for item in TASK_STORE.values() if item.get("status") in ("pending", "processing")])
    return {
        "ok": True,
        "service": "home-intent-deploy",
        "active_tasks": active,
        "runtime_root": os.getenv("HOME_RUNTIME_ROOT"),
        "result_prefix_template": "kit/home/{taskID}/output/",
        "done_file_template": "kit/home/{taskID}/_SUCCESS",
        "bos_input": _service_context()["bos_input"],
        "bos_output": _service_context()["bos_output"],
        "resident_model": resident_model_status(),
    }


async def _run_task(task_id: str, payload: Dict[str, Any]):
    """异步执行家庭意图任务。"""
    started_at = time.time()
    async with TASK_LOCK:
        TASK_STORE[task_id].update({
            "status": "processing",
            "started_at": started_at,
            "progress": {"processed": 0, "total": None, "last_progress_at": started_at},
        })
    _log_stage(
        "task_processing", task_id=task_id, taskType=payload.get("taskType"), scene=payload.get("scene"),
        promptID=payload.get("promptID"), version=payload.get("version"),
        inputObjectKey=payload.get("inputObjectKey"), outputObjectKey=payload.get("outputObjectKey")
    )

    # 在推理线程里被调用；整体替换 dict 引用，读取方拿到的总是一致的快照
    def _on_progress(processed: int, total: int):
        """更新任务进度快照。"""
        TASK_STORE[task_id]["progress"] = {
            "processed": processed,
            "total": total,
            "last_progress_at": time.time(),
        }

    def _work():
        """在线程池中执行任务流水线。"""
        set_progress_callback(_on_progress)
        try:
            return run_home_pipeline(payload)
        finally:
            set_progress_callback(None)

    try:
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(None, _work)
        async with TASK_LOCK:
            TASK_STORE[task_id].update({
                "status": "done",
                "result": result,
                "output_bos_urls": result.get("output_bos_urls", []),
                "summary_bos_url": result.get("summary_bos_url"),
                "done_bos_url": result.get("done_bos_url"),
                "result_bos_prefix": result.get("result_bos_prefix"),
                "done_object_key": result.get("done_object_key"),
                "finished_at": time.time(),
                "time_cost_sec": round(time.time() - started_at, 2),
            })
        _log_stage(
            "task_done", task_id=task_id, taskType=payload.get("taskType"), version=payload.get("version"),
            result_bos_prefix=result.get("result_bos_prefix"), done_object_key=result.get("done_object_key"),
            summary_bos_url=result.get("summary_bos_url"), done_bos_url=result.get("done_bos_url"),
            output_bos_urls=result.get("output_bos_urls", []), time_cost_sec=round(time.time() - started_at, 2)
        )
    except Exception as exc:
        error_detail = traceback.format_exc()
        async with TASK_LOCK:
            TASK_STORE[task_id].update({
                "status": "failed",
                "error": repr(exc),
                "error_detail": error_detail,
                "finished_at": time.time(),
                "time_cost_sec": round(time.time() - started_at, 2),
            })
        _log_stage(
            "task_failed", task_id=task_id, taskType=payload.get("taskType"), version=payload.get("version"),
            error=repr(exc), time_cost_sec=round(time.time() - started_at, 2)
        )
    finally:
        async with TASK_LOCK:
            TASK_RUNNERS.pop(task_id, None)


@app.post("/async_submit")
async def async_submit(req: HomeTaskReq):
    """提交异步家庭意图任务。"""
    task_id = req.taskID or req.task_id or uuid.uuid4().hex
    payload = req.dict(exclude_none=True)
    payload["taskID"] = task_id
    payload["prompt_id"] = resolve_prompt_id(payload)
    payload["promptID"] = payload["prompt_id"]
    payload["scene"] = resolve_scene(payload)
    payload["industry"] = payload.get("industry") or payload["scene"]
    if not payload.get("outputObjectKey"):
        output_namespace = "car" if is_car_prompt_id(payload["prompt_id"]) else "home"
        payload["outputObjectKey"] = "kit/%s/%s/" % (output_namespace, task_id)
    if payload.get("prompt") is not None and (not isinstance(payload["prompt"], str) or not payload["prompt"].strip()):
        raise HTTPException(400, "prompt must be a non-empty string when provided")
    version = "c"
    payload["version"] = version

    async with TASK_LOCK:
        old = TASK_STORE.get(task_id)
        if old and old.get("status") in ("pending", "processing"):
            raise HTTPException(409, "task already running: %s" % task_id)
        output_prefix = "%s/output/" % payload.get("outputObjectKey", "").rstrip("/")
        done_object_key = "%s/_SUCCESS" % payload.get("outputObjectKey", "").rstrip("/")
        TASK_STORE[task_id] = {
            "task_id": task_id,
            "taskID": task_id,
            "taskType": payload.get("taskType"),
            "scene": payload.get("scene"),
            "promptID": payload.get("promptID"),
            "prompt_id": payload.get("prompt_id"),
            "industry": payload.get("industry"),
            "promptProvided": bool(payload.get("prompt") or payload.get("promptTemplate")),
            "version": version,
            "status": "pending",
            "created_at": time.time(),
            "inputObjectKey": payload.get("inputObjectKey"),
            "outputObjectKey": payload.get("outputObjectKey"),
            "result_bos_prefix": output_prefix,
            "done_object_key": done_object_key,
            "output_bos_urls": [],
            "summary_bos_url": None,
            "done_bos_url": None,
            "error": None,
            "error_detail": None,
        }
        _log_stage(
            "task_submitted", task_id=task_id, taskType=payload.get("taskType"), scene=payload.get("scene"),
            promptID=payload.get("promptID"), version=version, inputObjectKey=payload.get("inputObjectKey"),
            outputObjectKey=payload.get("outputObjectKey"), result_bos_prefix=output_prefix,
            done_object_key=done_object_key
        )
        runner = asyncio.create_task(_run_task(task_id, payload))
        TASK_RUNNERS[task_id] = runner

    return {
        "ok": True,
        "task_id": task_id,
        "taskID": task_id,
        "taskType": payload.get("taskType"),
        "scene": payload.get("scene"),
        "promptID": payload.get("promptID"),
        "prompt_id": payload.get("prompt_id"),
        "industry": payload.get("industry"),
        "version": version,
        "status": "pending",
        "result_bos_prefix": output_prefix,
        "done_object_key": done_object_key,
        "message": "task submitted; poll GET /get/{task_id}",
    }


@app.get("/get/{task_id}")
async def get_task(task_id: str):
    """查询任务状态。"""
    async with TASK_LOCK:
        task = TASK_STORE.get(task_id)
        if not task:
            raise HTTPException(404, "task not found: %s" % task_id)
        snapshot = dict(task)

    status = snapshot.get("status")
    base = {
        "task_id": task_id,
        "status": status,
        "time_cost_sec": snapshot.get("time_cost_sec"),
    }
    if status == "done":
        base.update({
            "output_bos_urls": snapshot.get("output_bos_urls", []),
            "summary_bos_url": snapshot.get("summary_bos_url"),
            "done_bos_url": snapshot.get("done_bos_url"),
            "message": "task done",
        })
    elif status == "failed":
        base.update({
            "error": snapshot.get("error"),
            "error_detail": snapshot.get("error_detail"),
            "message": "task failed",
        })
    else:
        base.update({"message": "task %s" % status})
        progress = snapshot.get("progress")
        if status == "processing" and progress:
            # 由服务端计算停滞时长，避免网关与后端时钟不一致
            base["progress"] = {
                "processed": progress.get("processed"),
                "total": progress.get("total"),
                "seconds_since_progress": round(time.time() - progress.get("last_progress_at", time.time()), 1),
            }
    return base


@app.post("/cancel/{task_id}")
async def cancel_task(task_id: str):
    """取消运行中的任务。"""
    async with TASK_LOCK:
        task = TASK_STORE.get(task_id)
        if not task:
            raise HTTPException(404, "task not found: %s" % task_id)
        runner = TASK_RUNNERS.get(task_id)
        if task.get("status") in ("done", "failed", "canceled"):
            return {"ok": True, "task_id": task_id, "status": task.get("status")}
        task["status"] = "canceled"
        task["finished_at"] = time.time()
    if runner and not runner.done():
        runner.cancel()
    return {"ok": True, "task_id": task_id, "status": "canceled"}
