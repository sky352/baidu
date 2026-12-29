#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""单卡自动选择汽车意图服务模块。"""
import asyncio
import concurrent.futures
import fcntl
import json
import logging
import os
import pty
import select
import signal
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, AsyncIterator, Dict, Iterator, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from app.common.paths import OUTPUT_DIR, TMP_DIR
from app.services.car.core import (
    derive_output_path,
    _parse_car_records_from_json,
    load_records_from_car_csv,
)


def _build_logger() -> logging.Logger:
    """执行 _build_logger 逻辑。"""
    logger = logging.getLogger("car_single_gpu_service")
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

SERVICE_NAME = os.getenv("CAR_SERVICE_NAME", "car-single-gpu").strip()
SERVICE_PORT = os.getenv("CAR_SERVICE_PORT", "8012").strip()
SERVICE_GPU_SELECTOR = os.getenv("CAR_SERVICE_GPU_ID", "auto").strip() or "auto"
GPU_FREE_MEM_MB = int(os.getenv("CAR_GPU_MEM_FREE_MB", "60000"))
GPU_UTIL_MAX = int(os.getenv("CAR_GPU_UTIL_MAX", "20"))
GPU_LEASE_FILE = os.getenv(
    "CAR_GPU_LEASE_FILE",
    str(TMP_DIR / "car_single_gpu_leases.json"),
).strip()
DEFAULT_CAR_MODEL_PATH = os.getenv(
    "CAR_DEFAULT_MODEL_PATH",
    "/ssd3/qianxiyu/Qwen3-30B-A3B-Instruct-2507",
).strip()
SERVICE_TP_SIZE = 1

app = FastAPI(title="Car Intent Single GPU Service", version="1.0.0")


class ModelParams(BaseModel):
    """ModelParams 数据结构或服务类。"""
    model: str = ""
    batch_size: int = 512
    max_seq_len: int = 8192
    tp_size: int = 1
    max_tokens: int = 128
    temperature: float = 0.0
    top_p: float = 1.0


class OutputConfig(BaseModel):
    """OutputConfig 数据结构或服务类。"""
    user: str = "default"
    project: str = "default"


class SingleGpuCarInferReq(BaseModel):
    """SingleGpuCarInferReq 数据结构或服务类。"""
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
        """执行 get_model_path 逻辑。"""
        if self.model_params and self.model_params.model:
            return self.model_params.model
        if self.model_path:
            return self.model_path
        return DEFAULT_CAR_MODEL_PATH

    def get_batch_size(self) -> int:
        """执行 get_batch_size 逻辑。"""
        return self.model_params.batch_size if self.model_params else self.batch_size

    def get_max_seq_len(self) -> int:
        """执行 get_max_seq_len 逻辑。"""
        return self.model_params.max_seq_len if self.model_params else self.max_seq_len

    def get_tp_size(self) -> int:
        """执行 get_tp_size 逻辑。"""
        if self.model_params:
            return self.model_params.tp_size
        return self.tp_size

    def get_max_tokens(self) -> int:
        """执行 get_max_tokens 逻辑。"""
        return self.model_params.max_tokens if self.model_params else self.max_tokens

    def get_temperature(self) -> float:
        """执行 get_temperature 逻辑。"""
        return self.model_params.temperature if self.model_params else self.temperature

    def get_top_p(self) -> float:
        """执行 get_top_p 逻辑。"""
        return self.model_params.top_p if self.model_params else self.top_p


_active_processes: Dict[int, subprocess.Popen] = {}
_processes_lock = threading.Lock()
_service_lock = threading.Lock()
_task_state_lock = threading.Lock()
_current_task: Dict[str, Any] = {}


def _register_process(process: subprocess.Popen) -> None:
    """执行 _register_process 逻辑。"""
    with _processes_lock:
        _active_processes[process.pid] = process


def _unregister_process(process: subprocess.Popen) -> None:
    """执行 _unregister_process 逻辑。"""
    with _processes_lock:
        _active_processes.pop(process.pid, None)


def _cleanup_stale_processes() -> None:
    """执行 _cleanup_stale_processes 逻辑。"""
    with _processes_lock:
        stale_pids = [pid for pid, process in _active_processes.items() if process.poll() is not None]
        for pid in stale_pids:
            _active_processes.pop(pid, None)


def _terminate_process_tree(process: subprocess.Popen, grace_seconds: float = 2.0) -> None:
    """执行 _terminate_process_tree 逻辑。"""
    if process.poll() is not None:
        return
    pid = process.pid
    try:
        try:
            pgid = os.getpgid(pid)
            os.killpg(pgid, signal.SIGTERM)
            time.sleep(grace_seconds)
            if process.poll() is None:
                os.killpg(pgid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            process.terminate()
            time.sleep(grace_seconds)
            if process.poll() is None:
                process.kill()
    except Exception:
        logger.exception("terminate process tree failed | pid=%s", pid)


def _kill_all_processes() -> None:
    """执行 _kill_all_processes 逻辑。"""
    with _processes_lock:
        for process in list(_active_processes.values()):
            try:
                if process.poll() is None:
                    _terminate_process_tree(process)
            except Exception:
                logger.exception("kill process failed | pid=%s", process.pid)
        _active_processes.clear()


def _task_log(task_id: str, stage: str, **kwargs: Any) -> None:
    """执行 _task_log 逻辑。"""
    parts = [
        f"stage={stage}",
        f"service={SERVICE_NAME}",
        f"port={SERVICE_PORT}",
        f"gpu_selector={SERVICE_GPU_SELECTOR}",
    ]
    for key, value in kwargs.items():
        parts.append(f"{key}={value}")
    logger.info("[%s] %s", task_id, " | ".join(parts))


def _safe_count_records(in_path: str) -> Optional[int]:
    """执行 _safe_count_records 逻辑。"""
    try:
        lower = in_path.lower()
        if lower.endswith(".json"):
            return len(_parse_car_records_from_json(in_path))
        if lower.endswith(".csv"):
            return len(load_records_from_car_csv(in_path))
    except Exception as exc:
        logger.warning("count records failed | input=%s | err=%s", in_path, exc)
    return None


def _normalize_inputs(req: SingleGpuCarInferReq) -> List[str]:
    """执行 _normalize_inputs 逻辑。"""
    inputs: List[str] = []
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


def _make_out_path(req: SingleGpuCarInferReq, inputs: List[str], in_path: str) -> str:
    """执行 _make_out_path 逻辑。"""
    cfg = req.output_config
    if cfg:
        base_dir = OUTPUT_DIR / cfg.user / cfg.project / "result"
        base_dir.mkdir(parents=True, exist_ok=True)
        stem, _ = os.path.splitext(os.path.basename(in_path))
        return str(base_dir / f"output_{stem}.json")

    if not req.output_path:
        return os.path.abspath(derive_output_path(in_path, prefix="output_"))

    out_path = os.path.abspath(req.output_path)
    if len(inputs) == 1:
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        return out_path

    os.makedirs(out_path, exist_ok=True)
    stem, _ = os.path.splitext(os.path.basename(in_path))
    return os.path.join(out_path, f"output_{stem}.json")


def _pick_single_free_gpu(mem_free_mb: int = GPU_FREE_MEM_MB, util_max: int = GPU_UTIL_MAX) -> str:
    """执行 _pick_single_free_gpu 逻辑。"""
    cmd = [
        "nvidia-smi",
        "--query-gpu=index,memory.free,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    try:
        out = subprocess.check_output(cmd, text=True).strip().splitlines()
    except Exception as exc:
        raise RuntimeError(f"nvidia-smi failed: {exc}")

    candidates = []
    for line in out:
        parts = [item.strip() for item in line.split(",")]
        if len(parts) != 3:
            continue
        idx = parts[0]
        mem_free = int(parts[1])
        util = int(parts[2])
        if mem_free >= mem_free_mb and util <= util_max:
            candidates.append((idx, mem_free, util))

    if not candidates:
        raise RuntimeError(
            f"no free gpu matched mem_free_mb>={mem_free_mb}, util_max<={util_max}"
        )

    candidates.sort(key=lambda item: (-item[1], item[2], int(item[0])))
    return candidates[0][0]


def _list_candidate_gpus(mem_free_mb: int = GPU_FREE_MEM_MB, util_max: int = GPU_UTIL_MAX) -> List[str]:
    """执行 _list_candidate_gpus 逻辑。"""
    cmd = [
        "nvidia-smi",
        "--query-gpu=index,memory.free,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    try:
        out = subprocess.check_output(cmd, text=True).strip().splitlines()
    except Exception as exc:
        raise RuntimeError(f"nvidia-smi failed: {exc}")

    candidates = []
    for line in out:
        parts = [item.strip() for item in line.split(",")]
        if len(parts) != 3:
            continue
        idx = parts[0]
        mem_free = int(parts[1])
        util = int(parts[2])
        if mem_free >= mem_free_mb and util <= util_max:
            candidates.append((idx, mem_free, util))

    candidates.sort(key=lambda item: (-item[1], item[2], int(item[0])))
    return [item[0] for item in candidates]


def _is_pid_alive(pid: int) -> bool:
    """执行 _is_pid_alive 逻辑。"""
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def _load_gpu_leases() -> Dict[str, Any]:
    """执行 _load_gpu_leases 逻辑。"""
    if not os.path.exists(GPU_LEASE_FILE):
        return {}
    try:
        with open(GPU_LEASE_FILE, "r", encoding="utf-8") as fp:
            return json.load(fp) or {}
    except Exception:
        return {}


def _save_gpu_leases(state: Dict[str, Any]) -> None:
    """执行 _save_gpu_leases 逻辑。"""
    os.makedirs(os.path.dirname(GPU_LEASE_FILE) or ".", exist_ok=True)
    tmp_path = f"{GPU_LEASE_FILE}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as fp:
        json.dump(state, fp, ensure_ascii=False, indent=2)
    os.replace(tmp_path, GPU_LEASE_FILE)


def _cleanup_stale_gpu_leases(state: Dict[str, Any]) -> Dict[str, Any]:
    """执行 _cleanup_stale_gpu_leases 逻辑。"""
    cleaned: Dict[str, Any] = {}
    for gpu_id, lease in (state or {}).items():
        if not isinstance(lease, dict):
            continue
        pid = int(lease.get("service_pid", 0) or 0)
        if _is_pid_alive(pid):
            cleaned[gpu_id] = lease
    return cleaned


def _acquire_gpu_lease(task_id: str) -> str:
    """执行 _acquire_gpu_lease 逻辑。"""
    os.makedirs(os.path.dirname(GPU_LEASE_FILE) or ".", exist_ok=True)
    with open(GPU_LEASE_FILE, "a+", encoding="utf-8") as lock_fp:
        fcntl.flock(lock_fp.fileno(), fcntl.LOCK_EX)
        state = _cleanup_stale_gpu_leases(_load_gpu_leases())
        selector = SERVICE_GPU_SELECTOR.lower()

        if selector == "auto":
            candidates = _list_candidate_gpus()
            for gpu_id in candidates:
                if gpu_id not in state:
                    state[gpu_id] = {
                        "task_id": task_id,
                        "service_pid": os.getpid(),
                        "service_name": SERVICE_NAME,
                        "service_port": SERVICE_PORT,
                        "leased_at": time.time(),
                    }
                    _save_gpu_leases(state)
                    return gpu_id
            raise RuntimeError("no free gpu lease available")

        if SERVICE_GPU_SELECTOR in state:
            lease = state[SERVICE_GPU_SELECTOR]
            raise RuntimeError(
                f"gpu {SERVICE_GPU_SELECTOR} already leased by "
                f"pid={lease.get('service_pid')} task={lease.get('task_id')}"
            )

        state[SERVICE_GPU_SELECTOR] = {
            "task_id": task_id,
            "service_pid": os.getpid(),
            "service_name": SERVICE_NAME,
            "service_port": SERVICE_PORT,
            "leased_at": time.time(),
        }
        _save_gpu_leases(state)
        return SERVICE_GPU_SELECTOR


def _release_gpu_lease(task_id: str, gpu_id: Optional[str]) -> None:
    """执行 _release_gpu_lease 逻辑。"""
    if not gpu_id:
        return

    if not os.path.exists(GPU_LEASE_FILE):
        return

    with open(GPU_LEASE_FILE, "a+", encoding="utf-8") as lock_fp:
        fcntl.flock(lock_fp.fileno(), fcntl.LOCK_EX)
        state = _cleanup_stale_gpu_leases(_load_gpu_leases())
        lease = state.get(str(gpu_id))
        if lease and (
            lease.get("task_id") == task_id or int(lease.get("service_pid", 0) or 0) == os.getpid()
        ):
            state.pop(str(gpu_id), None)
            _save_gpu_leases(state)


def _resolve_gpu_id(task_id: str) -> str:
    """执行 _resolve_gpu_id 逻辑。"""
    gpu_id = _acquire_gpu_lease(task_id)
    _task_log(
        task_id,
        "gpu_selected",
        selected_gpu=gpu_id,
        mode=SERVICE_GPU_SELECTOR.lower(),
        min_free_mb=GPU_FREE_MEM_MB,
        max_util=GPU_UTIL_MAX,
        lease_file=GPU_LEASE_FILE,
    )
    return gpu_id


def _update_current_task(**fields: Any) -> None:
    """执行 _update_current_task 逻辑。"""
    with _task_state_lock:
        if _current_task:
            _current_task.update(fields)


def _build_runtime_env(gpu_id: str) -> Dict[str, str]:
    """执行 _build_runtime_env 逻辑。"""
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env["PYTHONUNBUFFERED"] = "1"
    return env


def _car_core_path() -> str:
    """执行 _car_core_path 逻辑。"""
    path = Path(__file__).with_name("core.py")
    if not path.exists():
        raise HTTPException(status_code=500, detail=f"cannot find core.py at: {path}")
    return str(path)


def _build_cmd(
    in_path: str,
    out_path: str,
    model_path: str,
    batch_size: int,
    max_seq_len: int,
    max_tokens: int,
    temperature: float,
    top_p: float,
) -> List[str]:
    """执行 _build_cmd 逻辑。"""
    return [
        sys.executable,
        _car_core_path(),
        "--inputs",
        in_path,
        "--outputs",
        out_path,
        "--model-path",
        model_path,
        "--batch-size",
        str(batch_size),
        "--max-seq-len",
        str(max_seq_len),
        "--max-tokens",
        str(max_tokens),
        "--temperature",
        str(temperature),
        "--top-p",
        str(top_p),
        "--tp-size",
        str(SERVICE_TP_SIZE),
    ]


def _try_acquire_slot(task_id: str, mode: str, inputs: List[str]) -> None:
    """执行 _try_acquire_slot 逻辑。"""
    acquired = _service_lock.acquire(blocking=False)
    if not acquired:
        with _task_state_lock:
            busy_task = dict(_current_task)
        _task_log(
            task_id,
            "task_rejected_busy",
            mode=mode,
            files=len(inputs),
            busy_task=busy_task or None,
        )
        raise HTTPException(
            status_code=503,
            detail={
                "message": "service busy",
                "current_task": busy_task or None,
                "service": SERVICE_NAME,
                "port": SERVICE_PORT,
                "gpu_selector": SERVICE_GPU_SELECTOR,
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
            "gpu_selector": SERVICE_GPU_SELECTOR,
        })


def _release_slot() -> None:
    """执行 _release_slot 逻辑。"""
    task_id = None
    gpu_id = None
    with _task_state_lock:
        task_id = _current_task.get("task_id")
        gpu_id = _current_task.get("gpu_id")
        _current_task.clear()
    _release_gpu_lease(task_id or "", gpu_id)
    if _service_lock.locked():
        _service_lock.release()


def _current_task_snapshot() -> Optional[Dict[str, Any]]:
    """执行 _current_task_snapshot 逻辑。"""
    with _task_state_lock:
        if not _current_task:
            return None
        return dict(_current_task)


def _log_task_start(
    task_id: str,
    mode: str,
    inputs: List[str],
    model_path: str,
    batch_size: int,
    max_seq_len: int,
    max_tokens: int,
    temperature: float,
    top_p: float,
    requested_tp_size: int,
) -> None:
    """执行 _log_task_start 逻辑。"""
    _task_log(
        task_id,
        "task_start",
        mode=mode,
        files=len(inputs),
        model=model_path,
        batch_size=batch_size,
        max_seq_len=max_seq_len,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        requested_tp_size=requested_tp_size,
        effective_tp_size=SERVICE_TP_SIZE,
    )


def _health_payload() -> Dict[str, Any]:
    """执行 _health_payload 逻辑。"""
    _cleanup_stale_processes()
    with _processes_lock:
        active_pids = [pid for pid, process in _active_processes.items() if process.poll() is None]
    return {
        "ok": True,
        "service": SERVICE_NAME,
        "port": SERVICE_PORT,
        "gpu_selector": SERVICE_GPU_SELECTOR,
        "busy": _service_lock.locked(),
        "current_task": _current_task_snapshot(),
        "active_process_count": len(active_pids),
        "active_pids": active_pids,
        "tp_size": SERVICE_TP_SIZE,
    }


@app.on_event("startup")
def _on_startup() -> None:
    """执行 _on_startup 逻辑。"""
    logger.info(
        "service startup | service=%s | port=%s | gpu_selector=%s | "
        "default_model=%s | tp_size=%s | gpu_free_mem_mb=%s | gpu_util_max=%s",
        SERVICE_NAME,
        SERVICE_PORT,
        SERVICE_GPU_SELECTOR,
        DEFAULT_CAR_MODEL_PATH,
        SERVICE_TP_SIZE,
        GPU_FREE_MEM_MB,
        GPU_UTIL_MAX,
    )
    logger.info("gpu lease file | path=%s", GPU_LEASE_FILE)


@app.get("/health")
def health() -> Dict[str, Any]:
    """执行 health 逻辑。"""
    return _health_payload()


@app.get("/monitor/processes")
def monitor_processes() -> Dict[str, Any]:
    """执行 monitor_processes 逻辑。"""
    _cleanup_stale_processes()
    with _processes_lock:
        active_processes = []
        for pid, process in _active_processes.items():
            active_processes.append({
                "pid": pid,
                "alive": process.poll() is None,
                "returncode": process.poll(),
                "args": process.args if hasattr(process, "args") else "unknown",
            })

    return {
        "active_processes": active_processes,
        "total_count": len(active_processes),
        "alive_count": sum(1 for item in active_processes if item["alive"]),
        "service": SERVICE_NAME,
        "port": SERVICE_PORT,
        "gpu_selector": SERVICE_GPU_SELECTOR,
    }


@app.post("/monitor/cleanup")
def force_cleanup() -> Dict[str, Any]:
    """执行 force_cleanup 逻辑。"""
    logger.warning(
        "force cleanup requested | service=%s | port=%s | gpu_selector=%s",
        SERVICE_NAME,
        SERVICE_PORT,
        SERVICE_GPU_SELECTOR,
    )
    _cleanup_stale_processes()
    _kill_all_processes()
    _release_slot()
    return {
        "cleaned": True,
        "service": SERVICE_NAME,
        "port": SERVICE_PORT,
        "gpu_selector": SERVICE_GPU_SELECTOR,
    }


@app.post("/car/infer_file")
def car_infer_file(req: SingleGpuCarInferReq) -> Dict[str, Any]:
    """执行 car_infer_file 逻辑。"""
    task_id = (req.task_id or uuid.uuid4().hex).strip()
    inputs = _normalize_inputs(req)
    model_path = req.get_model_path()
    if not model_path:
        raise HTTPException(status_code=500, detail="missing model path (CAR_DEFAULT_MODEL_PATH is empty)")

    batch_size = req.get_batch_size()
    max_seq_len = req.get_max_seq_len()
    max_tokens = req.get_max_tokens()
    temperature = req.get_temperature()
    top_p = req.get_top_p()
    requested_tp_size = req.get_tp_size()

    _try_acquire_slot(task_id, mode="sync", inputs=inputs)
    started_at = time.time()
    gpu_id = _resolve_gpu_id(task_id)
    _update_current_task(gpu_id=gpu_id)
    env = _build_runtime_env(gpu_id)
    _log_task_start(
        task_id,
        mode="sync",
        inputs=inputs,
        model_path=model_path,
        batch_size=batch_size,
        max_seq_len=max_seq_len,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        requested_tp_size=requested_tp_size,
    )
    if requested_tp_size != SERVICE_TP_SIZE:
        _task_log(task_id, "tp_override", requested_tp_size=requested_tp_size, effective_tp_size=SERVICE_TP_SIZE)

    output_paths: List[str] = []
    try:
        for index, in_path in enumerate(inputs, start=1):
            out_path = _make_out_path(req, inputs, in_path)
            record_count = _safe_count_records(in_path)
            _task_log(
                task_id,
                "file_start",
                index=index,
                total=len(inputs),
                input=in_path,
                output=out_path,
                records=record_count,
            )
            cmd = _build_cmd(
                in_path=in_path,
                out_path=out_path,
                model_path=model_path,
                batch_size=batch_size,
                max_seq_len=max_seq_len,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
            )

            process = subprocess.Popen(cmd, env=env, start_new_session=True)
            _register_process(process)
            try:
                _task_log(task_id, "subprocess_start", pid=process.pid, cmd=" ".join(cmd))
                rc = process.wait()
                if rc != 0:
                    _task_log(task_id, "subprocess_error", pid=process.pid, returncode=rc)
                    raise HTTPException(status_code=500, detail=f"car_intent_core subprocess failed, code={rc}")
            finally:
                _unregister_process(process)

            output_paths.append(out_path)
            _task_log(
                task_id,
                "file_done",
                index=index,
                total=len(inputs),
                output=out_path,
            )

        _task_log(
            task_id,
            "task_done",
            files=len(output_paths),
            elapsed_sec=round(time.time() - started_at, 2),
        )
        return {
            "ok": True,
            "mode": "single_gpu_subprocess",
            "task_id": task_id,
            "gpu_selector": SERVICE_GPU_SELECTOR,
            "selected_gpu": gpu_id,
            "service_port": SERVICE_PORT,
            "picked_gpus": env["CUDA_VISIBLE_DEVICES"],
            "model_params": {
                "model": model_path,
                "batch_size": batch_size,
                "max_seq_len": max_seq_len,
                "requested_tp_size": requested_tp_size,
                "effective_tp_size": SERVICE_TP_SIZE,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "top_p": top_p,
            },
            "output_paths": output_paths,
        }
    except HTTPException:
        _task_log(task_id, "task_failed", elapsed_sec=round(time.time() - started_at, 2))
        raise
    except Exception as exc:
        _task_log(task_id, "task_failed", err=repr(exc), elapsed_sec=round(time.time() - started_at, 2))
        raise HTTPException(status_code=500, detail=str(exc))
    finally:
        _release_slot()


@app.post("/car/infer_file_stream")
def car_infer_file_stream(req: SingleGpuCarInferReq):
    """执行 car_infer_file_stream 逻辑。"""
    task_id = (req.task_id or uuid.uuid4().hex).strip()
    inputs = _normalize_inputs(req)
    model_path = req.get_model_path()
    if not model_path:
        raise HTTPException(status_code=500, detail="missing model path (CAR_DEFAULT_MODEL_PATH is empty)")

    batch_size = req.get_batch_size()
    max_seq_len = req.get_max_seq_len()
    max_tokens = req.get_max_tokens()
    temperature = req.get_temperature()
    top_p = req.get_top_p()
    requested_tp_size = req.get_tp_size()
    stop_event = threading.Event()

    _try_acquire_slot(task_id, mode="stream", inputs=inputs)
    started_at = time.time()
    gpu_id = _resolve_gpu_id(task_id)
    _update_current_task(gpu_id=gpu_id)
    env = _build_runtime_env(gpu_id)
    _log_task_start(
        task_id,
        mode="stream",
        inputs=inputs,
        model_path=model_path,
        batch_size=batch_size,
        max_seq_len=max_seq_len,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        requested_tp_size=requested_tp_size,
    )
    if requested_tp_size != SERVICE_TP_SIZE:
        _task_log(task_id, "tp_override", requested_tp_size=requested_tp_size, effective_tp_size=SERVICE_TP_SIZE)

    def gen() -> Iterator[str]:
        """执行 gen 逻辑。"""
        try:
            yield (
                f"[TASK START] task_id={task_id} mode=stream service={SERVICE_NAME} "
                f"port={SERVICE_PORT} gpu={gpu_id} files={len(inputs)}\n"
            )
            yield f"[MODEL] {model_path}\n"
            yield (
                f"[PARAMS] batch_size={batch_size} requested_tp_size={requested_tp_size} "
                f"effective_tp_size={SERVICE_TP_SIZE} max_seq_len={max_seq_len} max_tokens={max_tokens} "
                f"temperature={temperature} top_p={top_p}\n\n"
            )

            for index, in_path in enumerate(inputs, start=1):
                out_path = _make_out_path(req, inputs, in_path)
                record_count = _safe_count_records(in_path)
                _task_log(
                    task_id,
                    "file_start",
                    index=index,
                    total=len(inputs),
                    input=in_path,
                    output=out_path,
                    records=record_count,
                )

                cmd = _build_cmd(
                    in_path=in_path,
                    out_path=out_path,
                    model_path=model_path,
                    batch_size=batch_size,
                    max_seq_len=max_seq_len,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                )

                yield f"[FILE {index}/{len(inputs)}] input={in_path}\n"
                yield f"[FILE {index}/{len(inputs)}] output={out_path}\n"
                yield f"[FILE {index}/{len(inputs)}] records={record_count}\n"
                yield f"[CMD] {' '.join(cmd)}\n"
                yield f"[GPU] CUDA_VISIBLE_DEVICES={env['CUDA_VISIBLE_DEVICES']}\n\n"

                _cleanup_stale_processes()
                master_fd, slave_fd = pty.openpty()
                process = subprocess.Popen(
                    cmd,
                    stdout=slave_fd,
                    stderr=subprocess.STDOUT,
                    env=env,
                    start_new_session=True,
                )
                os.close(slave_fd)
                _register_process(process)
                _task_log(task_id, "subprocess_start", pid=process.pid, index=index, total=len(inputs))

                try:
                    yield f"[PROCESS] started pid={process.pid}\n\n"
                    buffer = ""
                    while True:
                        if stop_event.is_set():
                            if process.poll() is None:
                                _task_log(task_id, "stream_stop_requested", pid=process.pid)
                                _terminate_process_tree(process, grace_seconds=1.0)
                            break

                        ready, _, _ = select.select([master_fd], [], [], 0.1)
                        if ready:
                            try:
                                chunk = os.read(master_fd, 4096).decode("utf-8", errors="replace")
                                if not chunk:
                                    break
                                buffer += chunk
                                while "\n" in buffer:
                                    line, buffer = buffer.split("\n", 1)
                                    line = line.rstrip("\r")
                                    if line:
                                        logger.info("[%s] core | %s", task_id, line)
                                    yield line + "\n"
                            except OSError:
                                break

                        if process.poll() is not None:
                            try:
                                while True:
                                    chunk = os.read(master_fd, 4096).decode("utf-8", errors="replace")
                                    if not chunk:
                                        break
                                    buffer += chunk
                            except OSError:
                                pass

                            while "\n" in buffer:
                                line, buffer = buffer.split("\n", 1)
                                line = line.rstrip("\r")
                                if line:
                                    logger.info("[%s] core | %s", task_id, line)
                                yield line + "\n"
                            if buffer.strip():
                                logger.info("[%s] core | %s", task_id, buffer.strip())
                                yield buffer + "\n"
                            break

                    rc = process.wait(timeout=30)
                    if rc != 0:
                        _task_log(task_id, "subprocess_error", pid=process.pid, returncode=rc)
                        _task_log(
                            task_id,
                            "task_failed",
                            reason="subprocess_exit",
                            returncode=rc,
                            elapsed_sec=round(time.time() - started_at, 2),
                        )
                        yield f"\n[ERROR] subprocess exit code={rc} | input={in_path}\n"
                        return

                    yield f"event: file_done\ndata: {{\"output_file\": \"{out_path}\"}}\n\n"
                    yield f"[FILE DONE] output_path={out_path}\n\n"
                    _task_log(task_id, "file_done", index=index, total=len(inputs), output=out_path)
                except Exception as exc:
                    _task_log(task_id, "stream_interrupted", err=repr(exc))
                    _task_log(
                        task_id,
                        "task_failed",
                        reason="stream_interrupted",
                        err=repr(exc),
                        elapsed_sec=round(time.time() - started_at, 2),
                    )
                    yield f"[WARNING] stream interrupted: {exc}\n"
                    if process.poll() is None:
                        _terminate_process_tree(process)
                    return
                finally:
                    try:
                        os.close(master_fd)
                    except OSError:
                        pass
                    _unregister_process(process)

            _task_log(
                task_id,
                "task_done",
                files=len(inputs),
                elapsed_sec=round(time.time() - started_at, 2),
            )
            yield (
                f"[TASK END] task_id={task_id} status=done elapsed_sec={round(time.time() - started_at, 2)} "
                f"service={SERVICE_NAME} port={SERVICE_PORT} gpu={gpu_id}\n"
            )
            yield "[ALL DONE]\n"
        finally:
            _release_slot()

    async def streaming_wrapper() -> AsyncIterator[str]:
        """执行 streaming_wrapper 逻辑。"""
        async_q: asyncio.Queue = asyncio.Queue()
        done_sentinel = object()
        main_loop = asyncio.get_running_loop()

        def run_gen() -> None:
            """执行 run_gen 逻辑。"""
            try:
                for chunk in gen():
                    asyncio.run_coroutine_threadsafe(async_q.put(chunk), main_loop)
            except Exception as exc:
                asyncio.run_coroutine_threadsafe(async_q.put(exc), main_loop)
            finally:
                asyncio.run_coroutine_threadsafe(async_q.put(done_sentinel), main_loop)

        executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        future = main_loop.run_in_executor(executor, run_gen)

        try:
            while True:
                item = await async_q.get()
                if item is done_sentinel:
                    break
                if isinstance(item, Exception):
                    raise item
                yield item
        except BaseException:
            stop_event.set()
            _kill_all_processes()
            _task_log(task_id, "stream_aborted", elapsed_sec=round(time.time() - started_at, 2))
            _task_log(
                task_id,
                "task_failed",
                reason="stream_aborted",
                elapsed_sec=round(time.time() - started_at, 2),
            )
            raise
        finally:
            stop_event.set()
            executor.shutdown(wait=False)
            if not future.done():
                future.cancel()

    return StreamingResponse(
        streaming_wrapper(),
        media_type="text/plain",
        headers={
            "X-Accel-Buffering": "no",
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
        },
    )
