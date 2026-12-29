#!/usr/bin/env python
# -*- coding: utf-8 -*-
import os
import json
import sys
import subprocess
import signal
import threading
import time
import asyncio
import pty
import select
from typing import Optional, Dict, Any, List, Iterator, AsyncIterator

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# ✅ 全局存储活跃的子进程并进行清理
_active_processes: Dict[int, subprocess.Popen] = {}
_processes_lock = threading.Lock()

def _register_process(process: subprocess.Popen) -> None:
    """注册子进程用于后续清理"""
    with _processes_lock:
        _active_processes[process.pid] = process

def _unregister_process(process: subprocess.Popen) -> None:
    """注销已完成的子进程"""
    with _processes_lock:
        _active_processes.pop(process.pid, None)

def _cleanup_stale_processes() -> None:
    """清理僵死的子进程"""
    with _processes_lock:
        stale_pids = []
        for pid, process in _active_processes.items():
            if process.poll() is not None:  # 进程已结束
                stale_pids.append(pid)
        
        for pid in stale_pids:
            _active_processes.pop(pid, None)

def _terminate_process_tree(process: subprocess.Popen, grace_seconds: float = 2.0) -> None:
    """优先结束进程组，确保子进程树被清理"""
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
        pass

def _kill_all_processes() -> None:
    """强制杀死所有活跃子进程（用于紧急清理）"""
    with _processes_lock:
        for pid, process in _active_processes.items():
            try:
                if process.poll() is None:
                    _terminate_process_tree(process)
            except Exception:
                pass
        _active_processes.clear()
from fastapi.responses import StreamingResponse

from car_intent_core import (
    run_inference,
    derive_output_path,
    _parse_car_records_from_json,
    load_records_from_car_csv,
)

BIG_MODELS = [
    "qwen3-30b-a3b-instruct-2507",
    "qwen3-30b-a3b",
]

# 服务端默认模型路径：客户端不传 model 参数时使用
DEFAULT_CAR_MODEL_PATH = os.getenv(
    "CAR_DEFAULT_MODEL_PATH",
    "/ssd3/qianxiyu/Qwen3-30B-A3B-Instruct-2507",
).strip()


def _pick_free_gpus(tp_size: int, mem_free_mb: int = 30000, util_max: int = 10) -> List[int]:
    cmd = [
        "nvidia-smi",
        "--query-gpu=index,memory.free,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    try:
        out = subprocess.check_output(cmd, text=True).strip().splitlines()
    except Exception as e:
        raise RuntimeError(f"nvidia-smi failed: {e}")

    cand = []
    for line in out:
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 3:
            continue
        idx = int(parts[0])
        mem_free = int(parts[1])
        util = int(parts[2])
        if mem_free >= mem_free_mb and util <= util_max:
            cand.append((idx, mem_free))

    cand.sort(key=lambda x: x[1], reverse=True)
    gpus = [i for i, _ in cand[:tp_size]]
    if len(gpus) < tp_size:
        raise RuntimeError(f"Not enough free GPUs for tp_size={tp_size}. candidates={gpus}")
    return gpus


class ModelParams(BaseModel):
    """统一模型参数封装"""
    model: str = ""                   # 模型名称或路径
    batch_size: int = 512
    max_seq_len: int = 64
    tp_size: int = 2
    max_tokens: int = 128
    temperature: float = 0.0
    top_p: float = 1.0


class OutputConfig(BaseModel):
    """输出配置"""
    user: str = "default"
    project: str = "default"


class CarInferFileReq(BaseModel):
    # ===== 输入 =====
    input_file: Optional[str] = None       # 兼容旧字段
    input_path: Optional[str] = None       # 兼容 stock 命名
    input_paths: Optional[List[str]] = None

    # ===== 模型参数（统一封装）=====
    model_params: Optional[ModelParams] = None
    
    # ===== 兼容旧字段 =====
    model_path: Optional[str] = None
    output_path: Optional[str] = None
    batch_size: int = 512
    tp_size: int = 2
    max_tokens: int = 128
    temperature: float = 0.0
    top_p: float = 1.0

    # ===== 输出配置 =====
    output_config: Optional[OutputConfig] = None

    on_demand: bool = True
    gpu_mem_free_mb: int = 30000
    gpu_util_max: int = 10
    
    def get_model_path(self) -> str:
        if self.model_params and self.model_params.model:
            return self.model_params.model
        if self.model_path:
            return self.model_path
        return DEFAULT_CAR_MODEL_PATH
    
    def get_batch_size(self) -> int:
        return self.model_params.batch_size if self.model_params else self.batch_size
    
    def get_tp_size(self) -> int:
        return self.model_params.tp_size if self.model_params else self.tp_size
    
    def get_max_tokens(self) -> int:
        return self.model_params.max_tokens if self.model_params else self.max_tokens
    
    def get_temperature(self) -> float:
        return self.model_params.temperature if self.model_params else self.temperature
    
    def get_top_p(self) -> float:
        return self.model_params.top_p if self.model_params else self.top_p


app = FastAPI(title="Intent Service", version="0.1.0")


@app.get("/health")
def health():
    """基础健康检查"""
    return {"ok": True}

@app.get("/monitor/processes")
def monitor_processes():
    """监控当前活跃的子进程"""
    _cleanup_stale_processes()  # 先清理已结束的进程
    
    with _processes_lock:
        active_processes = []
        for pid, process in _active_processes.items():
            active_processes.append({
                "pid": pid,
                "alive": process.poll() is None,
                "returncode": process.poll(),
                "args": process.args if hasattr(process, 'args') else "unknown"
            })
    
    return {
        "active_processes": active_processes,
        "total_count": len(active_processes),
        "alive_count": sum(1 for p in active_processes if p["alive"])
    }

@app.post("/monitor/cleanup")
def force_cleanup():
    """强制清理所有子进程"""
    _cleanup_stale_processes()
    _kill_all_processes()
    
    with _processes_lock:
        remaining = len(_active_processes)
    
    return {
        "cleaned": True,
        "remaining_processes": remaining,
        "message": f"清理完成，剩余进程数: {remaining}"
    }


def _normalize_inputs(req: CarInferFileReq) -> List[str]:
    """统一解析输入：input_paths > input_path > input_file"""
    inputs: List[str] = []
    if req.input_paths:
        inputs = [p for p in req.input_paths if p and str(p).strip()]
    elif req.input_path:
        inputs = [req.input_path]
    elif req.input_file:
        inputs = [req.input_file]
    else:
        raise HTTPException(status_code=400, detail="missing input_file/input_path/input_paths")

    # 规范化为绝对路径 + 校验
    abs_inputs: List[str] = []
    for p in inputs:
        ap = os.path.abspath(p)
        if not os.path.exists(ap):
            raise HTTPException(status_code=400, detail=f"input not found: {ap}")
        if not (ap.lower().endswith(".json") or ap.lower().endswith(".csv")):
            raise HTTPException(status_code=400, detail=f"car input only supports .json/.csv, got: {ap}")
        abs_inputs.append(ap)

    return abs_inputs


def _load_records_by_suffix(in_path: str) -> List[Dict[str, Any]]:
    lower = in_path.lower()
    if lower.endswith(".json"):
        return _parse_car_records_from_json(in_path)
    if lower.endswith(".csv"):
        return load_records_from_car_csv(in_path)
    raise HTTPException(status_code=400, detail=f"unsupported input suffix: {in_path}")

@app.post("/car/infer_file")
def car_infer_file(req: CarInferFileReq) -> Dict[str, Any]:
    inputs = _normalize_inputs(req)
    
    # ✅ 使用统一的参数获取方法
    model_path = req.get_model_path()
    batch_size = req.get_batch_size()
    tp_size = req.get_tp_size()
    max_tokens = req.get_max_tokens()
    temperature = req.get_temperature()
    top_p = req.get_top_p()
    
    if not model_path:
        raise HTTPException(status_code=500, detail="missing model path (CAR_DEFAULT_MODEL_PATH is empty)")

    model_tag = model_path.lower()
    is_big_model = any(x in model_tag for x in BIG_MODELS)

    output_paths: List[str] = []

    def _make_out_path(in_path: str) -> str:
        # ✅ 精简输出路径：{user}/{project}/result/output_{stem}.json
        cfg = req.output_config
        if cfg:
            base_dir = os.path.join("output", cfg.user, cfg.project, "result")
            os.makedirs(base_dir, exist_ok=True)
            stem, _ = os.path.splitext(os.path.basename(in_path))
            return os.path.join(base_dir, f"output_{stem}.json")
        
        if not req.output_path:
            return os.path.abspath(derive_output_path(in_path, prefix="output_"))

        op = os.path.abspath(req.output_path)
        if len(inputs) == 1:
            return op

        os.makedirs(op, exist_ok=True)
        base = os.path.basename(in_path)
        stem, _ = os.path.splitext(base)
        return os.path.join(op, f"output_{stem}.json")

    # ---- 大模型：按需子进程 ----
    if is_big_model and req.on_demand:
        try:
            gpus = _pick_free_gpus(tp_size=tp_size, mem_free_mb=req.gpu_mem_free_mb, util_max=req.gpu_util_max)
        except Exception as e:
            raise HTTPException(status_code=503, detail=f"pick gpu failed: {e}")

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, gpus))

        car_core_path = os.path.join(os.path.dirname(__file__), "car_intent_core.py")
        if not os.path.exists(car_core_path):
            raise HTTPException(status_code=500, detail=f"cannot find car_intent_core.py at: {car_core_path}")

        for in_path in inputs:
            out_path = _make_out_path(in_path)
            cmd = [
                sys.executable, car_core_path,
                "--inputs", in_path,
                "--outputs", out_path,
                "--model-path", model_path,
                "--batch-size", str(batch_size),
                "--max-tokens", str(max_tokens),
                "--temperature", str(temperature),
                "--top-p", str(top_p),
                "--tp-size", str(tp_size),
            ]
            r = subprocess.run(cmd, env=env)
            if r.returncode != 0:
                raise HTTPException(status_code=500, detail=f"car_intent_core subprocess failed, code={r.returncode}")
            output_paths.append(out_path)

        return {
            "ok": True,
            "mode": "qwen3_on_demand_subprocess",
            "picked_gpus": env["CUDA_VISIBLE_DEVICES"],
            "model_params": {"model": model_path, "batch_size": batch_size, "tp_size": tp_size},
            "output_paths": output_paths,
        }

    # ---- 小模型：进程内推理 ----
    all_results: List[Dict[str, Any]] = []
    for in_path in inputs:
        records = _load_records_by_suffix(in_path)
        if not records:
            raise HTTPException(status_code=400, detail=f"parsed 0 records from input: {in_path}")

        results = run_inference(
            records=records,
            model_path=model_path,
            batch_size=batch_size,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            tensor_parallel_size=tp_size,
            enable_token_stats=True,
        )

        out_path = _make_out_path(in_path)
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)

        output_paths.append(out_path)
        all_results.extend(results)

    return {
        "ok": True,
        "mode": "inprocess",
        "inputs": inputs,
        "n_total": len(all_results),
        "model_params": {"model": model_path, "batch_size": batch_size},
        "output_paths": output_paths,
    }


@app.post("/car/infer_file_stream")
def car_infer_file_stream(req: CarInferFileReq):
    inputs = _normalize_inputs(req)
    
    # ✅ 使用统一的参数获取方法
    model_path = req.get_model_path()
    batch_size = req.get_batch_size()
    tp_size = req.get_tp_size()
    max_tokens = req.get_max_tokens()
    temperature = req.get_temperature()
    top_p = req.get_top_p()
    if not model_path:
        raise HTTPException(status_code=500, detail="missing model path (CAR_DEFAULT_MODEL_PATH is empty)")

    def _make_out_path(in_path: str) -> str:
        cfg = req.output_config
        if cfg:
            base_dir = os.path.join("output", cfg.user, cfg.project, "result")
            os.makedirs(base_dir, exist_ok=True)
            stem, _ = os.path.splitext(os.path.basename(in_path))
            return os.path.join(base_dir, f"output_{stem}.json")
        
        if not req.output_path:
            return os.path.abspath(derive_output_path(in_path, prefix="output_"))

        op = os.path.abspath(req.output_path)
        if len(inputs) == 1:
            return op

        os.makedirs(op, exist_ok=True)
        base = os.path.basename(in_path)
        stem, _ = os.path.splitext(base)
        return os.path.join(op, f"output_{stem}.json")

    stop_event = threading.Event()

    def gen() -> Iterator[str]:
        yield f"[START] inputs={len(inputs)}\n"
        for i, p in enumerate(inputs, start=1):
            yield f"  - [{i}] {p}\n"
        yield f"[MODEL] {model_path}\n"
        yield f"[PARAMS] tp_size={tp_size}, batch_size={batch_size}\n\n"

        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"

        model_tag = model_path.lower()
        is_big_model = any(x in model_tag for x in BIG_MODELS)

        if is_big_model and req.on_demand:
            try:
                gpus = _pick_free_gpus(
                    tp_size=tp_size,
                    mem_free_mb=req.gpu_mem_free_mb,
                    util_max=req.gpu_util_max,
                )
                env["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, gpus))
                yield f"[GPU] picked GPUs: {env['CUDA_VISIBLE_DEVICES']}\n\n"
            except Exception as e:
                yield f"[ERROR] pick gpu failed: {e}\n"
                return

        car_core_path = os.path.join(os.path.dirname(__file__), "car_intent_core.py")
        if not os.path.exists(car_core_path):
            yield f"[ERROR] cannot find car_intent_core.py at: {car_core_path}\n"
            return

        for idx, in_path in enumerate(inputs, start=1):
            out_path = _make_out_path(in_path)
            cmd = [
                sys.executable, car_core_path,
                "--inputs", in_path,
                "--outputs", out_path,
                "--model-path", model_path,
                "--batch-size", str(batch_size),
                "--max-tokens", str(max_tokens),
                "--temperature", str(temperature),
                "--top-p", str(top_p),
                "--tp-size", str(tp_size),
            ]

            yield f"[FILE {idx}/{len(inputs)}] input={in_path}\n"
            yield f"[FILE {idx}/{len(inputs)}] output={out_path}\n"
            yield f"[CMD] {' '.join(cmd)}\n\n"

            # ✅ 清理旧的僵死进程
            _cleanup_stale_processes()
            
            # ✅ 使用 pty（伪终端）解决管道缓冲问题
            # 子进程会认为它连接到终端，从而使用行缓冲而非块缓冲
            master_fd, slave_fd = pty.openpty()
            
            p = subprocess.Popen(
                cmd,
                stdout=slave_fd,
                stderr=subprocess.STDOUT,
                env=env,
                start_new_session=True,  # ✅ 创建新进程组，便于清理时杀死整个进程树
            )
            os.close(slave_fd)  # 父进程关闭 slave 端
            
            # ✅ 注册进程用于监控和清理
            _register_process(p)
            
            try:
                yield f"[PROCESS] started pid={p.pid}\n\n"
                
                # ✅ 使用 select 非阻塞读取 pty master
                buffer = ""
                while True:
                    if stop_event.is_set():
                        if p.poll() is None:
                            _terminate_process_tree(p, grace_seconds=1.0)
                        break

                    # 检查是否有数据可读（超时 0.1 秒）
                    ready, _, _ = select.select([master_fd], [], [], 0.1)
                    
                    if ready:
                        try:
                            chunk = os.read(master_fd, 4096).decode("utf-8", errors="replace")
                            if not chunk:
                                break  # EOF
                            buffer += chunk
                            
                            # 按行 yield
                            while "\n" in buffer:
                                line, buffer = buffer.split("\n", 1)
                                yield line + "\n"
                        except OSError:
                            break  # 读取错误（如进程已关闭）
                    
                    # 检查进程是否已结束
                    if p.poll() is not None:
                        # 进程结束，读取剩余数据
                        try:
                            while True:
                                chunk = os.read(master_fd, 4096).decode("utf-8", errors="replace")
                                if not chunk:
                                    break
                                buffer += chunk
                        except OSError:
                            pass
                        
                        # 输出剩余的行
                        while "\n" in buffer:
                            line, buffer = buffer.split("\n", 1)
                            yield line + "\n"
                        if buffer.strip():
                            yield buffer + "\n"
                        break
                
                os.close(master_fd)
                rc = p.wait(timeout=30)  # 等待进程结束，超时30秒
                if rc != 0:
                    yield f"\n[ERROR] subprocess exit code={rc} | input={in_path}\n"
                    return

                # ✅ 发送 SSE 格式的 file_done 事件，供 bos_gateway 识别输出文件
                yield f"event: file_done\ndata: {{\"output_file\": \"{out_path}\"}}\n\n"
                yield f"\n[DONE] output_path={out_path}\n\n"
                
            except Exception as e:
                # ✅ 客户端断开连接时清理进程
                yield f"[WARNING] stream interrupted: {e}\n"
                if p.poll() is None:  # 进程还在运行
                    _terminate_process_tree(p)
                return
            finally:
                # ✅ 注销进程
                _unregister_process(p)

        yield "[ALL DONE]\n"

    # ✅ 使用 asyncio.Queue 实现真正的非阻塞流式传输
    async def streaming_wrapper() -> AsyncIterator[str]:
        import concurrent.futures
        
        async_q: asyncio.Queue = asyncio.Queue()
        done_sentinel = object()
        
        # ✅ 在主线程中预先获取事件循环
        main_loop = asyncio.get_running_loop()
        
        def run_gen():
            """在线程中运行同步生成器，将数据推送到异步队列"""
            try:
                for chunk in gen():
                    # 线程安全地将数据放入异步队列（使用预先获取的主循环）
                    asyncio.run_coroutine_threadsafe(async_q.put(chunk), main_loop)
            except Exception as e:
                asyncio.run_coroutine_threadsafe(async_q.put(e), main_loop)
            finally:
                asyncio.run_coroutine_threadsafe(async_q.put(done_sentinel), main_loop)
        
        # 在线程池中启动生成器
        executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        future = main_loop.run_in_executor(executor, run_gen)
        
        try:
            while True:
                # 真正的非阻塞等待
                item = await async_q.get()
                
                if item is done_sentinel:
                    break
                if isinstance(item, Exception):
                    raise item
                yield item
        except BaseException:
            # ✅ 客户端断开时强制清理所有进程
            stop_event.set()
            _kill_all_processes()
            raise
        finally:
            stop_event.set()
            executor.shutdown(wait=False)

    # ✅ 添加禁用缓冲的 headers，确保数据实时推送到客户端
    return StreamingResponse(
        streaming_wrapper(),
        media_type="text/plain",
        headers={
            "X-Accel-Buffering": "no",      # 禁用 Nginx 缓冲
            "Cache-Control": "no-cache",    # 禁用缓存
            "Connection": "keep-alive",     # 保持连接
        }
    )
