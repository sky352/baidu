#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Gateway for home intent backend services.

The gateway keeps the external async API stable while routing tasks to one or
more backend home_service instances. Backends still own BOS I/O and pipeline
execution; the gateway owns admission control and client-facing task state.
"""
import asyncio
import logging
import os
import time
import traceback
import uuid
from typing import Any, Dict, List, Optional

import requests
from fastapi import Body, FastAPI, HTTPException

app = FastAPI(title="Home Intent Gateway", version="0.1.0")

LOG_FORMAT = "%(asctime)s %(levelname)s [%(process)d] %(name)s: %(message)s"
LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
LOGGER = logging.getLogger("uvicorn.error")
TASK_STORE: Dict[str, Dict[str, Any]] = {}
TASK_RUNNERS: Dict[str, asyncio.Task] = {}
TASK_LOCK = asyncio.Lock()
BACKEND_QUEUE: Optional[asyncio.Queue] = None
BACKENDS: List[str] = []


def _configure_logging():
    formatter = logging.Formatter(LOG_FORMAT, LOG_DATE_FORMAT)
    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT, datefmt=LOG_DATE_FORMAT)
    for logger_name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        logger = logging.getLogger(logger_name)
        logger.setLevel(logging.INFO)
        for handler in logger.handlers:
            handler.setFormatter(formatter)


_configure_logging()


def _parse_backends() -> List[str]:
    raw = os.getenv("HOME_BACKENDS") or os.getenv("HOME_BACKEND") or "http://127.0.0.1:8094"
    values = [item.strip().rstrip("/") for item in raw.split(",") if item.strip()]
    return values or ["http://127.0.0.1:8094"]


def _gateway_context() -> Dict[str, Any]:
    return {
        "service": "home-intent-gateway",
        "port": os.getenv("HOME_GATEWAY_PORT"),
        "backends": ",".join(BACKENDS),
    }


def _log_stage(stage: str, **kwargs):
    payload = dict(_gateway_context())
    payload.update(kwargs)
    parts = ["stage=%s" % stage]
    for key, value in payload.items():
        if value is None:
            continue
        parts.append("%s=%s" % (key, value))
    LOGGER.info(" | ".join(parts))


def _request_json(method: str, url: str, body: Optional[Dict[str, Any]] = None, timeout: int = 30) -> Dict[str, Any]:
    response = requests.request(method, url, json=body, timeout=timeout)
    try:
        data = response.json()
    except Exception:
        data = {"raw_text": response.text}
    if response.status_code >= 400:
        raise RuntimeError("%s %s failed status=%s body=%s" % (method, url, response.status_code, data))
    if not isinstance(data, dict):
        raise RuntimeError("%s %s returned non-dict body=%r" % (method, url, data))
    return data


async def _call_backend(method: str, backend: str, path: str, body: Optional[Dict[str, Any]] = None, timeout: int = 30) -> Dict[str, Any]:
    url = backend.rstrip("/") + path
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, lambda: _request_json(method, url, body=body, timeout=timeout))


async def _health_backend(backend: str) -> Dict[str, Any]:
    try:
        data = await _call_backend("GET", backend, "/health", timeout=5)
        return {"backend": backend, "ok": bool(data.get("ok", True)), "detail": data}
    except Exception as exc:
        return {"backend": backend, "ok": False, "error": repr(exc)}


@app.on_event("startup")
async def _startup():
    global BACKENDS, BACKEND_QUEUE
    BACKENDS = _parse_backends()
    BACKEND_QUEUE = asyncio.Queue(maxsize=max(len(BACKENDS), 1))
    for backend in BACKENDS:
        BACKEND_QUEUE.put_nowait(backend)
    _log_stage("gateway_startup")


@app.get("/health")
async def health():
    active = len([item for item in TASK_STORE.values() if item.get("status") in ("pending", "processing")])
    backend_health = await asyncio.gather(*[_health_backend(backend) for backend in BACKENDS]) if BACKENDS else []
    return {
        "ok": True,
        "service": "home-intent-gateway",
        "active_tasks": active,
        "backends": backend_health,
    }


async def _run_task(task_id: str, payload: Dict[str, Any]):
    started_at = time.time()
    backend = None
    backend_task_id = None
    try:
        async with TASK_LOCK:
            TASK_STORE[task_id].update({"status": "pending", "started_at": started_at})

        if BACKEND_QUEUE is None:
            raise RuntimeError("backend queue not initialized")
        backend = await BACKEND_QUEUE.get()
        async with TASK_LOCK:
            if TASK_STORE.get(task_id, {}).get("status") == "canceled":
                return
            TASK_STORE[task_id].update({"status": "processing", "backend": backend})
        _log_stage("task_backend_acquired", task_id=task_id, backend=backend)

        submit = await _call_backend("POST", backend, "/async_submit", body=payload, timeout=30)
        backend_task_id = submit.get("task_id") or submit.get("taskID") or task_id
        async with TASK_LOCK:
            TASK_STORE[task_id].update({
                "backend_task_id": backend_task_id,
                "backend_submit": submit,
                "backend": backend,
            })
        _log_stage("task_submitted_to_backend", task_id=task_id, backend=backend, backend_task_id=backend_task_id)

        poll_interval = float(os.getenv("HOME_GATEWAY_BACKEND_POLL_INTERVAL", "2"))
        while True:
            async with TASK_LOCK:
                if TASK_STORE.get(task_id, {}).get("status") == "canceled":
                    try:
                        await _call_backend("POST", backend, "/cancel/%s" % backend_task_id, timeout=10)
                    except Exception:
                        pass
                    return

            resp = await _call_backend("GET", backend, "/get/%s" % backend_task_id, timeout=30)
            status = resp.get("status")
            async with TASK_LOCK:
                current = TASK_STORE.get(task_id)
                if not current:
                    return
                current.update({
                    "backend_status": status,
                    "backend_response": resp,
                    "time_cost_sec": round(time.time() - started_at, 2),
                })
                if status in ("pending", "processing"):
                    current["status"] = status
                elif status == "done":
                    current.update({
                        "status": "done",
                        "output_bos_urls": resp.get("output_bos_urls", []),
                        "summary_bos_url": resp.get("summary_bos_url"),
                        "done_bos_url": resp.get("done_bos_url"),
                        "finished_at": time.time(),
                        "time_cost_sec": resp.get("time_cost_sec") or round(time.time() - started_at, 2),
                    })
                elif status in ("failed", "canceled"):
                    current.update({
                        "status": status,
                        "error": resp.get("error"),
                        "error_detail": resp.get("error_detail"),
                        "finished_at": time.time(),
                        "time_cost_sec": resp.get("time_cost_sec") or round(time.time() - started_at, 2),
                    })
                else:
                    current["status"] = "processing"

            if status in ("done", "failed", "canceled"):
                _log_stage("task_finished", task_id=task_id, backend=backend, backend_task_id=backend_task_id, status=status)
                return
            await asyncio.sleep(poll_interval)
    except asyncio.CancelledError:
        if backend and backend_task_id:
            try:
                await _call_backend("POST", backend, "/cancel/%s" % backend_task_id, timeout=10)
            except Exception:
                pass
        raise
    except Exception as exc:
        error_detail = traceback.format_exc()
        async with TASK_LOCK:
            if task_id in TASK_STORE:
                TASK_STORE[task_id].update({
                    "status": "failed",
                    "error": repr(exc),
                    "error_detail": error_detail,
                    "finished_at": time.time(),
                    "time_cost_sec": round(time.time() - started_at, 2),
                })
        _log_stage("task_failed", task_id=task_id, backend=backend, error=repr(exc))
    finally:
        if backend and BACKEND_QUEUE is not None:
            BACKEND_QUEUE.put_nowait(backend)
        async with TASK_LOCK:
            TASK_RUNNERS.pop(task_id, None)


@app.post("/async_submit")
async def async_submit(payload: Dict[str, Any] = Body(...)):
    if not isinstance(payload, dict):
        raise HTTPException(400, "request body must be a json object")
    task_id = payload.get("taskID") or payload.get("task_id") or uuid.uuid4().hex
    payload = dict(payload)
    payload["taskID"] = task_id
    prompt_id = str(payload.get("prompt_id") or payload.get("promptID") or "").strip() or "car_v1"
    payload["prompt_id"] = prompt_id
    payload["promptID"] = prompt_id
    payload["industry"] = payload.get("industry") or payload.get("scene") or "car"

    async with TASK_LOCK:
        old = TASK_STORE.get(task_id)
        if old and old.get("status") in ("pending", "processing"):
            raise HTTPException(409, "task already running: %s" % task_id)
        TASK_STORE[task_id] = {
            "task_id": task_id,
            "taskID": task_id,
            "taskType": payload.get("taskType"),
            "scene": payload.get("scene"),
            "prompt_id": payload.get("prompt_id"),
            "promptID": payload.get("promptID"),
            "industry": payload.get("industry"),
            "version": payload.get("version"),
            "status": "pending",
            "created_at": time.time(),
            "inputObjectKey": payload.get("inputObjectKey"),
            "outputObjectKey": payload.get("outputObjectKey"),
            "output_bos_urls": [],
            "summary_bos_url": None,
            "done_bos_url": None,
            "error": None,
            "error_detail": None,
        }
        runner = asyncio.create_task(_run_task(task_id, payload))
        TASK_RUNNERS[task_id] = runner
    _log_stage("task_submitted", task_id=task_id, taskType=payload.get("taskType"), scene=payload.get("scene"), version=payload.get("version"), inputObjectKey=payload.get("inputObjectKey"), outputObjectKey=payload.get("outputObjectKey"))
    return {
        "ok": True,
        "task_id": task_id,
        "taskID": task_id,
        "taskType": payload.get("taskType"),
        "scene": payload.get("scene"),
        "prompt_id": payload.get("prompt_id"),
        "promptID": payload.get("promptID"),
        "industry": payload.get("industry"),
        "version": payload.get("version"),
        "status": "pending",
        "message": "task submitted to gateway; poll GET /get/{task_id}",
    }


@app.get("/get/{task_id}")
async def get_task(task_id: str):
    async with TASK_LOCK:
        task = TASK_STORE.get(task_id)
        if not task:
            raise HTTPException(404, "task not found: %s" % task_id)
        snapshot = dict(task)

    status = snapshot.get("status")
    result = {
        "task_id": task_id,
        "status": status,
        "time_cost_sec": snapshot.get("time_cost_sec"),
    }
    if status == "done":
        result.update({
            "output_bos_urls": snapshot.get("output_bos_urls", []),
            "summary_bos_url": snapshot.get("summary_bos_url"),
            "done_bos_url": snapshot.get("done_bos_url"),
            "message": "task done",
        })
    elif status == "failed":
        result.update({
            "error": snapshot.get("error"),
            "error_detail": snapshot.get("error_detail"),
            "message": "task failed",
        })
    elif status == "canceled":
        result.update({"message": "task canceled"})
    else:
        result.update({"message": "task %s" % status})
    return result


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
        backend = task.get("backend")
        backend_task_id = task.get("backend_task_id")
    if backend and backend_task_id:
        try:
            await _call_backend("POST", backend, "/cancel/%s" % backend_task_id, timeout=10)
        except Exception:
            pass
    if runner and not runner.done():
        runner.cancel()
    _log_stage("task_canceled", task_id=task_id, backend=backend, backend_task_id=backend_task_id)
    return {"ok": True, "task_id": task_id, "status": "canceled"}
