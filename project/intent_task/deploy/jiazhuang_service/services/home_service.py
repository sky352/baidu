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

from llm_utils_keyword_home import load_resident_model, resident_model_status
from services.home_pipeline import resolve_prompt_id, resolve_scene, run_home_pipeline

app = FastAPI(title="Home Intent Deploy Service", version="0.1.0")

TASK_STORE: Dict[str, Dict[str, Any]] = {}
TASK_RUNNERS: Dict[str, asyncio.Task] = {}
TASK_LOCK = asyncio.Lock()
LOG_FORMAT = "%(asctime)s %(levelname)s [%(process)d] %(name)s: %(message)s"
LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
LOGGER = logging.getLogger("uvicorn.error")


def _configure_logging():
    formatter = logging.Formatter(LOG_FORMAT, LOG_DATE_FORMAT)
    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT, datefmt=LOG_DATE_FORMAT)
    for logger_name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        logger = logging.getLogger(logger_name)
        logger.setLevel(logging.INFO)
        for handler in logger.handlers:
            handler.setFormatter(formatter)


_configure_logging()


def _service_context() -> Dict[str, Any]:
    return {
        "service": "home-intent-deploy",
        "port": os.getenv("HOME_SERVICE_PORT"),
        "gpu": os.getenv("HOME_SERVICE_GPU_ID"),
        "runtime_root": os.getenv("HOME_RUNTIME_ROOT"),
        "model_path": os.getenv("HOME_MODEL_PATH"),
        "bos_host": os.getenv("HOME_BOS_HOST") or os.getenv("bosHost") or os.getenv("BOS_HOST"),
        "bos_bucket": os.getenv("HOME_BOS_BUCKET") or os.getenv("bosBucket") or os.getenv("BOS_BUCKET"),
    }


def _log_stage(stage: str, **kwargs):
    parts = [f"stage={stage}"]
    payload = dict(_service_context())
    payload.update(kwargs)
    for key, value in payload.items():
        if value is None:
            continue
        parts.append(f"{key}={value}")
    LOGGER.info(" | ".join(parts))


def _load_resident_model():
    model_path = os.getenv("HOME_MODEL_PATH", "/ssd3/qianxiyu/Qwen3-30B-A3B-Instruct-2507")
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
    taskID: Optional[str] = None
    taskType: str = "se"
    inputObjectKey: str
    outputObjectKey: str
    version: Optional[Literal["a", "c"]] = None
    scene: Optional[str] = None
    promptID: Optional[str] = None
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


@app.on_event("startup")
def _startup_log():
    _log_stage("resident_model_loading")
    _load_resident_model()
    _log_stage("service_startup", **resident_model_status())


@app.get("/health")
def health():
    active = len([item for item in TASK_STORE.values() if item.get("status") in ("pending", "processing")])
    return {
        "ok": True,
        "service": "home-intent-deploy",
        "active_tasks": active,
        "runtime_root": os.getenv("HOME_RUNTIME_ROOT"),
        "result_prefix_template": "kit/home/{taskID}/output/",
        "done_file_template": "kit/home/{taskID}/_SUCCESS",
        "resident_model": resident_model_status(),
    }


async def _run_task(task_id: str, payload: Dict[str, Any]):
    started_at = time.time()
    async with TASK_LOCK:
        TASK_STORE[task_id].update({"status": "processing", "started_at": started_at})
    _log_stage("task_processing", task_id=task_id, taskType=payload.get("taskType"), scene=payload.get("scene"), promptID=payload.get("promptID"), version=payload.get("version"), inputObjectKey=payload.get("inputObjectKey"), outputObjectKey=payload.get("outputObjectKey"))
    try:
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(None, lambda: run_home_pipeline(payload))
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
        _log_stage("task_done", task_id=task_id, taskType=payload.get("taskType"), version=payload.get("version"), result_bos_prefix=result.get("result_bos_prefix"), done_object_key=result.get("done_object_key"), summary_bos_url=result.get("summary_bos_url"), done_bos_url=result.get("done_bos_url"), output_bos_urls=result.get("output_bos_urls", []), time_cost_sec=round(time.time() - started_at, 2))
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
        _log_stage("task_failed", task_id=task_id, taskType=payload.get("taskType"), version=payload.get("version"), error=repr(exc), time_cost_sec=round(time.time() - started_at, 2))
    finally:
        async with TASK_LOCK:
            TASK_RUNNERS.pop(task_id, None)


@app.post("/async_submit")
async def async_submit(req: HomeTaskReq):
    task_id = req.taskID or uuid.uuid4().hex
    payload = req.dict()
    payload["taskID"] = task_id
    payload["scene"] = resolve_scene(payload)
    payload["promptID"] = (payload.get("promptID") or resolve_prompt_id(payload["scene"])).strip()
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
        _log_stage("task_submitted", task_id=task_id, taskType=payload.get("taskType"), scene=payload.get("scene"), promptID=payload.get("promptID"), version=version, inputObjectKey=payload.get("inputObjectKey"), outputObjectKey=payload.get("outputObjectKey"), result_bos_prefix=output_prefix, done_object_key=done_object_key)
        runner = asyncio.create_task(_run_task(task_id, payload))
        TASK_RUNNERS[task_id] = runner

    return {
        "ok": True,
        "task_id": task_id,
        "taskID": task_id,
        "taskType": payload.get("taskType"),
        "scene": payload.get("scene"),
        "promptID": payload.get("promptID"),
        "version": version,
        "status": "pending",
        "result_bos_prefix": output_prefix,
        "done_object_key": done_object_key,
        "message": "task submitted; poll GET /get/{task_id}",
    }


@app.get("/get/{task_id}")
async def get_task(task_id: str):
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
    return base


@app.post("/cancel/{task_id}")
async def cancel_task(task_id: str):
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
