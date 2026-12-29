#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
汽车购买意向分析 - BOS 客户端脚本

功能：
1. 传入 HTTP URL 或 BOS key
2. 请求服务进行推理
3. 返回结果 BOS 地址

输入格式：
[
    {
        "mobile": 17781831288,
        "query": "荣威官方网站",
        "day": 20260301
    },
    ...
]
输出格式：原始 item + result 字段
[
    {
        "mobile": 17781831288,
        "query": "荣威官方网站",
        "result": {"购买意向": "高购买意向", "判断理由": "..."}
    },
    brand: "xxx"
}
]

使用方法：
python car_intent_client.py \
    --input "https://example.com/input.json"
"""
import os
import json
import time
import argparse
import requests
from typing import Any, Dict, List, Optional


# =========================
# 配置
# =========================
GATEWAY_URL = os.getenv("GATEWAY_URL", "http://127.0.0.1:8002")


def _build_bos_config(
    ak: Optional[str],
    sk: Optional[str],
    host: str,
    bucket: Optional[str],
    prefix: str,
    role: str,
) -> Optional[Dict[str, str]]:
    # 仅在显式提供 bucket 时启用 BOS 配置
    if not bucket:
        return None

    fields = {"ak": ak, "sk": sk}
    missing = [k for k, v in fields.items() if not v]
    if missing:
        raise ValueError(f"{role} bos config 不完整，缺少: {', '.join(missing)}")

    return {
        "ak": ak,
        "sk": sk,
        "host": host,
        "bucket": bucket,
        "prefix": prefix or "",
    }


def _build_model_params(
    batch_size: Optional[int],
    tp_size: Optional[int],
    max_tokens: Optional[int],
    temperature: Optional[float],
    top_p: Optional[float],
) -> Optional[Dict[str, Any]]:
    params: Dict[str, Any] = {}
    if batch_size is not None:
        params["batch_size"] = batch_size
    if tp_size is not None:
        params["tp_size"] = tp_size
    if max_tokens is not None:
        params["max_tokens"] = max_tokens
    if temperature is not None:
        params["temperature"] = temperature
    if top_p is not None:
        params["top_p"] = top_p
    return params or None


def _build_output_config(user: Optional[str], project: Optional[str]) -> Optional[Dict[str, str]]:
    if user is None and project is None:
        return None
    return {
        "user": user or "default",
        "project": project or "default",
    }


def submit_task(
    industry: str = "car",
    inputs: Optional[List[str]] = None,
    input_local_paths: Optional[List[str]] = None,
    endpoint: Optional[str] = None,
    model_params: Optional[Dict[str, Any]] = None,
    output_config: Optional[Dict[str, str]] = None,
    input_bos_config: Optional[Dict[str, str]] = None,
    output_bos_config: Optional[Dict[str, str]] = None,
) -> dict:
    """
    提交任务到 gateway 服务
    """
    payload: Dict[str, Any] = {"industry": (industry or "car").strip()}
    if endpoint:
        payload["endpoint"] = endpoint
    if model_params:
        payload["model_params"] = model_params
    if output_config:
        payload["output_config"] = output_config

    if input_local_paths:
        local_paths = [os.path.abspath(str(x).strip()) for x in input_local_paths if str(x).strip()]
        if not local_paths:
            raise ValueError("本地路径输入不能为空")
        payload["input_local_path"] = ",".join(local_paths)
        if input_bos_config:
            payload["input_bos_config"] = input_bos_config
        if output_bos_config:
            payload["output_bos_config"] = output_bos_config
        return payload

    inputs = inputs or []
    http_inputs = [x for x in inputs if str(x).strip().startswith(("http://", "https://"))]
    if http_inputs:
        if len(inputs) != 1:
            raise ValueError("HTTP URL 输入仅支持单个，且不能与 BOS 输入混用")
        payload["input_url"] = http_inputs[0].strip()
        if input_bos_config:
            payload["input_bos_config"] = input_bos_config
    else:
        bos_inputs = [str(x).strip() for x in inputs if str(x).strip()]
        if not bos_inputs:
            raise ValueError("BOS 输入不能为空")
        payload["input_bos_keys"] = bos_inputs
        if input_bos_config:
            payload["input_bos_config"] = input_bos_config

    if output_bos_config:
        payload["output_bos_config"] = output_bos_config
    
    return payload


def async_submit(payload: dict) -> str:
    """异步提交任务，返回 task_id"""
    url = f"{GATEWAY_URL}/async_submit"
    resp = requests.post(url, json=payload, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    
    if not data.get("ok"):
        raise RuntimeError(f"提交失败: {data}")
    
    return data["task_id"]


def cancel_task(task_id: str) -> dict:
    """取消异步任务"""
    url = f"{GATEWAY_URL}/cancel/{task_id}"
    resp = requests.post(url, timeout=10)
    resp.raise_for_status()
    return resp.json()


def poll_task(task_id: str, interval: float = 2.0) -> dict:
    """轮询任务状态直到完成"""
    url = f"{GATEWAY_URL}/get/{task_id}"
    
    while True:
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        
        status = data.get("status")
        
        if status == "done":
            print(f"\n✅ 任务完成!")
            return data
        
        elif status == "failed":
            print(f"\n❌ 任务失败: {data.get('error')}")
            return data
        
        elif status == "processing":
            progress = data.get("progress") or {}
            event = progress.get("event", "") if progress else ""
            
            if event == "batch_progress":
                processed = progress.get("processed", 0)
                total = progress.get("total", 1)
                percent = progress.get("percent", 0)
                qps = progress.get("qps")
                qps_str = f" | QPS={qps:.2f}" if qps else ""
                print(f"\r[进度] {processed}/{total} ({percent}%){qps_str}", end="", flush=True)
            elif event == "model_loading":
                print(f"\r[模型] {progress.get('status', '')}...", end="", flush=True)
            elif event == "file_done":
                print(f"\n[完成] {progress.get('output_file', '')}")
        
        else:
            queue_pos = data.get("queue_position", 0)
            print(f"\r[排队] 当前位置: {queue_pos}", end="", flush=True)
        
        time.sleep(interval)


def stream_task(task_id: str) -> dict:
    """
    订阅任务进度流（SSE 实时模式）
    比轮询模式更实时，进度变化会立即推送
    """
    url = f"{GATEWAY_URL}/stream/{task_id}"
    
    print(f"[SSE] 订阅进度流: {url}")
    
    result = {}
    current_event = None
    
    resp = requests.get(url, stream=True, timeout=None)
    try:
        resp.raise_for_status()

        for line in resp.iter_lines(decode_unicode=True):
            if not line:
                continue

            # 解析 SSE 格式: "event: xxx" 或 "data: {...}"
            if line.startswith("event:"):
                current_event = line[6:].strip()
            elif line.startswith("data:"):
                try:
                    data = json.loads(line[5:].strip())
                except json.JSONDecodeError:
                    continue

                # 根据事件类型处理
                if current_event == "status":
                    status = data.get("status", "")
                    print(f"\n[状态] {status}")

                elif current_event == "progress":
                    event_type = data.get("event", "")

                    if event_type == "batch_progress":
                        processed = data.get("processed", 0)
                        total = data.get("total", 1)
                        percent = data.get("percent", 0)
                        qps = data.get("qps")
                        qps_str = f" | QPS={qps:.2f}" if qps else ""
                        print(f"\r[进度] {processed}/{total} ({percent}%){qps_str}", end="", flush=True)

                    elif event_type == "model_loading":
                        status = data.get("status", "")
                        status_map = {"started": "加载中", "done": "加载完成"}
                        status_zh = status_map.get(status, status)
                        print(f"\r[模型] {status_zh}...", end="", flush=True)

                    elif event_type == "file_processing":
                        file_idx = data.get("file_index", 0)
                        total_files = data.get("total_files", 1)
                        print(f"\n[文件] 处理 {file_idx}/{total_files}")

                    elif event_type == "file_done":
                        output_file = data.get("output_file", "")
                        print(f"\n[完成] {output_file}")

                    elif event_type == "batch_done":
                        batch_idx = data.get("batch_index", 0)
                        total_batches = data.get("total_batches", 1)
                        cum_qps = data.get("cum_qps")
                        qps_str = f" | QPS={cum_qps:.2f}" if cum_qps else ""
                        print(f"\r[批次] {batch_idx}/{total_batches}{qps_str}", end="", flush=True)

                elif current_event == "done":
                    print(f"\n✅ 任务完成!")
                    result = {
                        "status": "done",
                        "output_bos_urls": data.get("output_bos_urls", []),
                        "meta_bos_url": data.get("meta_bos_url"),
                        "time_cost_sec": data.get("time_cost_sec"),
                    }
                    return result

                elif current_event == "error":
                    error_msg = data.get("error", str(data))
                    print(f"\n❌ 任务失败: {error_msg}")
                    result = {
                        "status": "failed",
                        "error": error_msg,
                        "time_cost_sec": data.get("time_cost_sec"),
                    }
                    return result

                elif current_event == "canceled":
                    print(f"\n🛑 任务已取消")
                    result = {
                        "status": "canceled",
                        "error": data.get("error"),
                        "time_cost_sec": data.get("time_cost_sec"),
                    }
                    return result
    finally:
        try:
            resp.close()
        except Exception:
            pass
    
    return result


def sync_submit(payload: dict) -> dict:
    """同步提交任务，等待完成"""
    url = f"{GATEWAY_URL}/proxy"
    
    print(f"[请求] {url}")
    print(f"[输入URL] {payload.get('input_url')}")
    print(f"[输入BOS keys] {payload.get('input_bos_keys')}")
    
    resp = requests.post(url, json=payload, timeout=3600)
    resp.raise_for_status()
    return resp.json()


def main():
    global GATEWAY_URL
    
    parser = argparse.ArgumentParser(description="汽车购买意向分析 - BOS 客户端")
    parser.add_argument("--industry", default="car", help="行业名（默认 car）")
    parser.add_argument("--input", required=False, nargs='+', help="输入：单个 HTTP URL 或一个/多个 BOS key")
    parser.add_argument("--input-local-path", required=False, nargs='+', help="输入本地文件路径（单个或多个）")
    parser.add_argument("--endpoint", default=None, help="高级参数：指定后端端点")
    parser.add_argument("--user", default=None, help="高级参数：输出 user（不传则服务端默认）")
    parser.add_argument("--project", default=None, help="高级参数：输出 project（不传则服务端默认）")
    parser.add_argument("--batch-size", type=int, default=None, help="高级参数：批处理大小")
    parser.add_argument("--tp-size", type=int, default=None, help="高级参数：Tensor parallel size")
    parser.add_argument("--max-tokens", type=int, default=None, help="高级参数：max_tokens")
    parser.add_argument("--temperature", type=float, default=None, help="高级参数：temperature")
    parser.add_argument("--top-p", type=float, default=None, help="高级参数：top_p")
    parser.add_argument("--no-async", dest="async_mode", action="store_false",
                    default=True, help="关闭异步模式")
    parser.add_argument("--no-stream", dest="stream", action="store_false",
                    default=True, help="关闭 SSE 流")
    parser.add_argument("--gateway", default=None, help="Gateway 服务地址")
    parser.add_argument("--input-bos-ak", default=os.getenv("INPUT_BOS_AK"), help="输入 BOS AK（可选）")
    parser.add_argument("--input-bos-sk", default=os.getenv("INPUT_BOS_SK"), help="输入 BOS SK（可选）")
    parser.add_argument("--input-bos-host", default="bj.bcebos.com", help="输入 BOS Host")
    parser.add_argument("--input-bos-bucket", default=None, help="输入 BOS Bucket（可选）")
    parser.add_argument("--input-bos-prefix", default="", help="输入 BOS Prefix（可选）")
    parser.add_argument("--output-bos-ak", default=os.getenv("OUTPUT_BOS_AK"), help="输出 BOS AK（可选）")
    parser.add_argument("--output-bos-sk", default=os.getenv("OUTPUT_BOS_SK"), help="输出 BOS SK（可选）")
    parser.add_argument("--output-bos-host", default="bj.bcebos.com", help="输出 BOS Host")
    parser.add_argument("--output-bos-bucket", default=None, help="输出 BOS Bucket（可选）")
    parser.add_argument("--output-bos-prefix", default="", help="输出 BOS Prefix（可选）")
    args = parser.parse_args()

    if not args.input and not args.input_local_path:
        parser.error("必须提供 --input 或 --input-local-path")
    if args.input and args.input_local_path:
        parser.error("--input 和 --input-local-path 不能同时使用")
    
    if args.gateway:
        GATEWAY_URL = args.gateway
    
    print("=" * 80)
    print(f"Gateway: {GATEWAY_URL}")
    print(f"行业: {args.industry}")
    if args.input_local_path:
        input_mode = "LOCAL PATH"
        input_items = args.input_local_path
    else:
        input_mode = "HTTP URL" if len(args.input) == 1 and args.input[0].startswith(("http://", "https://")) else "BOS keys"
        input_items = args.input

    print(f"输入数: {len(input_items)}")
    print(f"输入模式: {input_mode}")
    for i, item in enumerate(input_items, 1):
        print(f"  [{i}] {item}")
    mode_str = "异步+SSE实时" if (args.async_mode and args.stream) else ("异步+轮询" if args.async_mode else "同步")
    print(f"模式: {mode_str}")
    print("=" * 80)

    input_bos_config = _build_bos_config(
        ak=args.input_bos_ak,
        sk=args.input_bos_sk,
        host=args.input_bos_host,
        bucket=args.input_bos_bucket,
        prefix=args.input_bos_prefix,
        role="input",
    )
    if args.input_local_path and input_bos_config:
        raise ValueError("使用 --input-local-path 时不需要 input BOS 配置，请移除 --input-bos-* 参数")
    output_bos_config = _build_bos_config(
        ak=args.output_bos_ak,
        sk=args.output_bos_sk,
        host=args.output_bos_host,
        bucket=args.output_bos_bucket,
        prefix=args.output_bos_prefix,
        role="output",
    )

    endpoint = args.endpoint
    if endpoint is None and not args.stream and args.industry == "car":
        # 仅在用户明确关闭 stream 时，客户端补一个非流式端点
        endpoint = "/car/infer_file"

    model_params = _build_model_params(
        batch_size=args.batch_size,
        tp_size=args.tp_size,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
    )
    output_config = _build_output_config(args.user, args.project)
    
    # 构建请求
    payload = submit_task(
        industry=args.industry,
        inputs=args.input,
        input_local_paths=args.input_local_path,
        endpoint=endpoint,
        model_params=model_params,
        output_config=output_config,
        input_bos_config=input_bos_config,
        output_bos_config=output_bos_config,
    )
    
    start_time = time.time()
    
    task_id = None
    try:
        if args.async_mode:
            # 异步模式：提交任务
            print("\n[提交] 异步任务...")
            task_id = async_submit(payload)
            print(f"[任务ID] {task_id}")
            
            if args.stream:
                # SSE 实时流模式（推荐，更实时）
                print("\n[SSE] 订阅实时进度流...")
                result = stream_task(task_id)
            else:
                # 轮询模式
                print("\n[轮询] 等待完成...")
                result = poll_task(task_id)
        else:
            # 同步模式：直接等待
            print("\n[执行] 同步请求（可能需要较长时间）...")
            result = sync_submit(payload)
    except KeyboardInterrupt:
        print("\n🛑 检测到客户端中断")
        if task_id:
            try:
                cancel_resp = cancel_task(task_id)
                print(f"[取消] {cancel_resp.get('message', cancel_resp)}")
            except Exception as e:
                print(f"[取消失败] {e}")
        return {"status": "canceled", "task_id": task_id}
    
    elapsed = time.time() - start_time
    
    print("\n" + "=" * 80)
    print(f"耗时: {elapsed:.2f}s")
    
    if result.get("status") == "done" or result.get("ok"):
        output_urls = result.get("output_bos_urls", [])
        print(f"✅ 成功! 输出文件:")
        for url in output_urls:
            print(f"  - {url}")
    else:
        print(f"❌ 失败: {result.get('error', result)}")
    
    print("=" * 80)
    return result


if __name__ == "__main__":
    main()
