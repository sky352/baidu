#!/usr/bin/env python
"""Measure vLLM continuous-batching throughput for the car-intent workload.

This starts an isolated AsyncLLMEngine on a specified free GPU.  Each logical
request contains one production-format prompt, so vLLM can schedule prompts
from separate requests together.  It intentionally bypasses HTTP, BOS, cache,
and result parsing: the reported figure is model query throughput only.
"""
import argparse
import asyncio
import json
import os
import statistics
import time
import uuid
from pathlib import Path
from typing import Dict, List


DEFAULT_MODEL = "/ssd3/qianxiyu/Qwen3-30B-A3B-Instruct-2507"
DEFAULT_QUERIES = [
    "比亚迪宋PLUS落地价多少",
    "问界M7和理想L6哪个好",
    "特斯拉Model Y续航真实表现",
    "小鹏G6充电速度怎么样",
    "我的蔚来ES6怎么开启哨兵模式",
    "零跑B10配置和价格",
    "汽车行业最新销量排行",
    "宝马3系保养一次多少钱",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", default="6", help="physical GPU id; must be idle")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--concurrencies", default="16,64,128,256,512")
    parser.add_argument("--requests", type=int, default=2048,
                        help="measured requests per concurrency level")
    parser.add_argument("--warmup", type=int, default=128)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--output", default="")
    return parser.parse_args()


async def one_request(engine, prompt: str, sampling_params) -> float:
    started = time.perf_counter()
    request_id = uuid.uuid4().hex
    async for _ in engine.generate(prompt, sampling_params, request_id):
        pass
    return time.perf_counter() - started


async def run_level(engine, prompts: List[str], sampling_params, total: int,
                    concurrency: int) -> Dict[str, float]:
    next_index = 0
    latencies: List[float] = []

    async def worker() -> None:
        nonlocal next_index
        while True:
            if next_index >= total:
                return
            index = next_index
            next_index += 1
            latency = await one_request(engine, prompts[index], sampling_params)
            latencies.append(latency)

    started = time.perf_counter()
    await asyncio.gather(*(worker() for _ in range(concurrency)))
    elapsed = time.perf_counter() - started
    sorted_latencies = sorted(latencies)

    def percentile(ratio: float) -> float:
        index = min(len(sorted_latencies) - 1, int(len(sorted_latencies) * ratio))
        return sorted_latencies[index]

    return {
        "concurrency": concurrency,
        "requests": total,
        "elapsed_sec": round(elapsed, 3),
        "qps": round(total / elapsed, 2),
        "latency_avg_sec": round(statistics.mean(latencies), 3),
        "latency_p50_sec": round(percentile(0.50), 3),
        "latency_p95_sec": round(percentile(0.95), 3),
    }


async def main() -> None:
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    # The deployed service uses V1 and eager mode; retain both for comparison.
    os.environ.setdefault("VLLM_USE_V1", "1")

    from vllm import AsyncEngineArgs, AsyncLLMEngine, SamplingParams
    from car_intent_core import build_prompt

    def unique_prompts(count: int, stage: str) -> List[str]:
        # Keep the production instruction prefix shared, but make every user
        # query distinct. This prevents a benchmark from reporting full-prompt
        # cache hits that ordinary batch files will not have.
        return [
            build_prompt(
                f"压测编号{stage}-{index}：{DEFAULT_QUERIES[index % len(DEFAULT_QUERIES)]}"
            )
            for index in range(count)
        ]
    engine_args = AsyncEngineArgs(
        model=args.model,
        trust_remote_code=True,
        dtype="bfloat16",
        gpu_memory_utilization=args.gpu_memory_utilization,
        tensor_parallel_size=1,
        max_model_len=args.max_model_len,
        enforce_eager=True,
        enable_prefix_caching=True,
        disable_log_requests=True,
    )
    engine = AsyncLLMEngine.from_engine_args(engine_args)
    sampling_params = SamplingParams(
        max_tokens=args.max_tokens,
        temperature=0.0,
        top_p=1.0,
    )
    print(json.dumps({
        "event": "engine_ready",
        "gpu": args.gpu,
        "model": args.model,
        "warmup": args.warmup,
        "measured_requests": args.requests,
    }, ensure_ascii=False), flush=True)
    await run_level(engine, unique_prompts(args.warmup, "warmup"), sampling_params, args.warmup,
                    min(args.warmup, 64))
    results = []
    for concurrency in [int(x) for x in args.concurrencies.split(",") if x.strip()]:
        result = await run_level(engine, unique_prompts(args.requests, str(concurrency)), sampling_params,
                                 args.requests, concurrency)
        results.append(result)
        print(json.dumps(result, ensure_ascii=False), flush=True)

    payload = {
        "workload": "production car-intent prompt; model-only, no HTTP/BOS/cache/parser",
        "model": args.model,
        "gpu": args.gpu,
        "max_tokens": args.max_tokens,
        "results": results,
    }
    output = Path(args.output) if args.output else Path(
        f"continuous_batching_benchmark_gpu{args.gpu}.json"
    )
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {output.resolve()}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
