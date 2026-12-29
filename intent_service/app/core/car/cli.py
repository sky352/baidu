#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""汽车购买意向推理核心逻辑。"""
import json
import argparse
import time
import signal
import sys
import gc
import atexit
from typing import List, Dict, Any, Optional
import os
from transformers import AutoTokenizer
import numpy as np

if __package__ in (None, ""):
    # The on-demand service launches this file by path; make the project package importable.
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))

from app.core.car.resident import (  # noqa: E402  (must precede this module's signal registration)
    _dedupe_records,
    _output_token_count,
    _parse_car_records_from_json,
    build_prompt,
    derive_output_path,
    load_data,
    load_data_from_csv,
    load_data_from_txt,
    load_grouped_brand_json,
    load_records_from_car_csv,
    main as _resident_main,
    parse_args,
    parse_model_json,
)


# =========================
# GPU 资源清理
# =========================
_global_llm = None  # 全局引用，用于清理


def _cleanup_gpu_resources():
    """清理 GPU 资源，释放显存"""
    global _global_llm
    
    if _global_llm is not None:
        print("[清理] 正在释放模型资源...", flush=True)
        try:
            del _global_llm
            _global_llm = None
        except Exception as e:
            print(f"[清理] 删除模型对象失败: {e}", flush=True)
    
    # 强制垃圾回收
    gc.collect()
    
    # 清理 CUDA 缓存
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            print("[清理] CUDA 缓存已清理", flush=True)
    except Exception as e:
        print(f"[清理] CUDA 清理失败: {e}", flush=True)


def _signal_handler(signum, frame):
    """信号处理器：收到终止信号时清理资源"""
    sig_name = signal.Signals(signum).name if hasattr(signal, 'Signals') else str(signum)
    print(f"\n[信号] 收到 {sig_name}，正在清理资源...", flush=True)
    _cleanup_gpu_resources()
    sys.exit(128 + signum)


# 注册信号处理器
signal.signal(signal.SIGTERM, _signal_handler)
signal.signal(signal.SIGINT, _signal_handler)

# 注册退出时清理
atexit.register(_cleanup_gpu_resources)


def predict_texts(
    texts: List[str],
    model_path: str,
    batch_size: int = 16,
    max_seq_len: int = 8192,
    max_tokens: int = 128,
    temperature: float = 0.0,
    top_p: float = 1.0,
    tensor_parallel_size: int = 1,
    gpu_memory_utilization: float = 0.85,
    enable_token_stats: bool = False,
) -> Dict[str, Any]:
    """
    输入 texts(list[str])，直接返回推理结果（不依赖 brand/day/mobile）
    供 intent_cli.py 调用。
    """
    # ✅ lazy import：避免 stock 模式也要求 vllm 环境
    from vllm import LLM, SamplingParams

    if not texts:
        return {"results": [], "stats": {"n": 0}}

    prompts = [build_prompt(t) for t in texts]

    tokenizer = None
    if enable_token_stats:
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, use_fast=True)
        except Exception:
            tokenizer = None

    t_load0 = time.time()
    llm = LLM(
        model=model_path,
        trust_remote_code=True,
        dtype="bfloat16",
        gpu_memory_utilization=gpu_memory_utilization,
        tensor_parallel_size=tensor_parallel_size,
        max_model_len=max_seq_len,
    )
    t_load1 = time.time()

    sp = SamplingParams(
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
    )

    results: List[Dict[str, Any]] = []
    total_infer_time = 0.0

    for i in range(0, len(prompts), batch_size):
        batch_prompts = prompts[i:i + batch_size]
        t0 = time.time()
        outs = llm.generate(batch_prompts, sp)
        t1 = time.time()
        total_infer_time += (t1 - t0)

        for j, o in enumerate(outs):
            raw = o.outputs[0].text if o.outputs else ""
            parsed = parse_model_json(raw)
            results.append({
                "query": texts[i + j],
                "新车购买意向": parsed.get("购买意向", ""),
                "判断理由": parsed.get("判断理由", ""),
            })

    return {
        "results": results,
        "stats": {
            "n": len(texts),
            "model_load_sec": round(t_load1 - t_load0, 3),
            "infer_sec": round(total_infer_time, 3),
        }
    }


# ===========================
# 4. 按 records 粒度预测：返回一个 list（你原来的逻辑保留）
# ===========================


def run_inference(
    records: List[Dict[str, Any]],
    model_path: str,
    batch_size: int = 16,
    max_seq_len: int = 8192,
    max_tokens: int = 128,
    temperature: float = 0.0,
    top_p: float = 1.0,
    tensor_parallel_size: int = 1,
    enable_token_stats: bool = True,
) -> List[Dict[str, Any]]:
    """执行汽车购买意向批量推理。"""
    global _global_llm  # ✅ 保存引用以便清理
    
    # ✅ lazy import：避免被别的脚本 import 时立刻要求 vllm
    from vllm import LLM, SamplingParams

    samples = _dedupe_records(records)
    num_samples = len(samples)
    print(f"共 {num_samples} 条记录，batch={batch_size}", flush=True)
    print(f"[模型加载] 开始加载模型：{model_path} | max_seq_len={max_seq_len}", flush=True)

    # tokenizer（仅用于统计 tokens，不影响推理）
    tokenizer = None
    if enable_token_stats:
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, use_fast=True)
        except Exception as e:
            print(f"[WARN] tokenizer 加载失败，将跳过 token 统计: {e}")
            tokenizer = None

    # 模型加载计时
    t_load0 = time.time()
    llm = LLM(
        model=model_path,
        trust_remote_code=True,
        dtype="bfloat16",
        gpu_memory_utilization=0.85,
        tensor_parallel_size=tensor_parallel_size,
        max_model_len=max_seq_len,
    )
    _global_llm = llm  # ✅ 保存全局引用，用于信号处理时清理
    t_load1 = time.time()
    print(f"[模型加载] 完成，耗时：{t_load1 - t_load0:.2f}s", flush=True)

    sampling_params = SamplingParams(
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p
    )

    results: List[Dict[str, Any]] = []

    # 统计：只算推理阶段（不含加载）
    total_infer_time = 0.0
    total_infer_reqs = 0
    total_in_tokens = 0
    total_out_tokens = 0

    batch_qps_list = []

    for start_idx in range(0, num_samples, batch_size):
        end_idx = min(start_idx + batch_size, num_samples)
        batch = samples[start_idx:end_idx]
        prompts = [build_prompt(x["query"]) for x in batch]

        # 统计输入 token
        in_tok = 0
        if tokenizer is not None:
            enc = tokenizer(prompts, add_special_tokens=True, padding=False, truncation=False)
            in_tok = sum(len(ids) for ids in enc["input_ids"])

        t0 = time.time()
        outputs = llm.generate(prompts, sampling_params)
        t1 = time.time()

        batch_time = t1 - t0
        bs = len(batch)
        qps = bs / batch_time if batch_time > 0 else 0.0

        total_infer_time += batch_time
        total_infer_reqs += bs
        batch_qps_list.append(qps)
        total_in_tokens += in_tok

        out_tok = 0
        for i, output in enumerate(outputs):
            raw = output.outputs[0].text if output.outputs else ""
            out_tok += _output_token_count(output)

            parsed = parse_model_json(raw)
            if isinstance(parsed, list):
                parsed = parsed[0] if parsed and isinstance(parsed[0], dict) else {}

            x = batch[i]
            # ✅ 新输出格式：保留原始字段 + 添加 result 字段
            result_item = {
                "mobile": x.get("mobile", ""),
                "query": x.get("query", ""),
                "result": {
                    "购买意向": parsed.get("购买意向", ""),
                    "判断理由": parsed.get("判断理由", ""),
                }
            }
            # 可选字段：如果原数据有则保留
            if x.get("brand"):
                result_item["brand"] = x.get("brand", "")
            # day 字段不再输出
            if x.get("mobile_md5"):
                result_item["mobile_md5"] = x.get("mobile_md5", "")
            
            results.append(result_item)

        total_out_tokens += out_tok

        if bs > 0:
            if tokenizer is None:
                print(f"[进度] {end_idx}/{num_samples} | batch={bs} | {batch_time:.2f}s | {qps:.2f} req/s", flush=True)
            else:
                in_tps = in_tok / batch_time if batch_time > 0 else 0.0
                out_tps = out_tok / batch_time if batch_time > 0 else 0.0
                print(f"[进度] {end_idx}/{num_samples} | batch={bs} | {batch_time:.2f}s | "
                      f"QPS={qps:.2f} | in={in_tps:.0f} tok/s | out={out_tps:.0f} tok/s", flush=True)

    print("\n========== 推理性能汇总（不含模型加载） ==========")
    if total_infer_reqs > 0 and total_infer_time > 0:
        avg_qps = total_infer_reqs / total_infer_time
        avg_sec_per_req = total_infer_time / total_infer_reqs
        print(f"推理总请求数      : {total_infer_reqs}")
        print(f"推理总耗时        : {total_infer_time:.2f}s")
        print(f"平均 QPS          : {avg_qps:.2f} req/s")
        print(f"平均耗时(秒/条)   : {avg_sec_per_req:.6f}s")
        if tokenizer is not None:
            print(f"总输入 tokens      : {total_in_tokens}")
            print(f"总输出 tokens      : {total_out_tokens}")
            print(f"平均输入 tok/s     : {total_in_tokens / total_infer_time:.0f}")
            print(f"平均输出 tok/s     : {total_out_tokens / total_infer_time:.0f}")

        arr = np.array(batch_qps_list, dtype=np.float64)
        print("\n========== Batch QPS 抖动 ==========")
        print(f"batch 数          : {len(batch_qps_list)}")
        qps_p50 = np.percentile(arr, 50)
        qps_p90 = np.percentile(arr, 90)
        qps_p99 = np.percentile(arr, 99)
        print(f"QPS p50/p90/p99   : {qps_p50:.2f} / {qps_p90:.2f} / {qps_p99:.2f}")
        print(f"QPS min/max       : {arr.min():.2f} / {arr.max():.2f}")
    else:
        print("[WARN] 无推理数据或耗时为 0，无法统计。")

    return results


# ===========================
# 5. CLI：读 JSON/CSV → 跑预测 → 输出 JSON（list）
# ===========================


def main():
    """CLI 入口：解析参数并逐文件推理。"""
    _resident_main(infer_fn=run_inference)


if __name__ == "__main__":
    main()
