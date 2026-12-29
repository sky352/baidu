#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import json
import argparse
import subprocess
import sys

from stock_client import stock_infer, stock_infer_file
from car_intent_core import run_inference, derive_output_path, _parse_car_records_from_json


# 你指定的大模型（命中这些关键词就走 on-demand 子进程）
BIG_MODELS = [
    "qwen3-30b-a3b-instruct-2507",
    "qwen3-30b-a3b",  # 兼容：路径里只有这段也算大模型
]


def _pick_free_gpus(tp_size: int, mem_free_mb: int = 30000, util_max: int = 10):
    """
    从 nvidia-smi 选择空闲 GPU：
    - free_mem >= mem_free_mb
    - util <= util_max
    返回 gpu id list，长度=tp_size
    """
    cmd = [
        "nvidia-smi",
        "--query-gpu=index,memory.free,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    out = subprocess.check_output(cmd, text=True).strip().splitlines()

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--industry", required=True, choices=["car", "stock"])

    # text mode（stock 用；car 这里保持为文件跑批）
    ap.add_argument("--text", nargs="+", help="一个或多个 query（stock 会走 /infer）")

    # file mode
    ap.add_argument("--input-file", help="(car/stock) 输入文件路径（car: JSON；stock: infer_file）")
    ap.add_argument("--input-path-in-container", help="(stock) 容器内输入路径，比如 /paddle/input/xx.json（优先级高于 --input-file）")

    # car model
    ap.add_argument("--model-path", help="(car) 模型路径（industry=car 必填）")

    # stock service
    ap.add_argument("--stock-url", default=os.environ.get("STOCK_URL", "http://127.0.0.1:6883"))
    ap.add_argument("--stock-api-key", default=os.environ.get("STOCK_API_KEY", ""))

    # decode options
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=1.0)

    # batch / tp
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--tp-size", type=int, default=1)

    # stock infer options
    ap.add_argument("--use-query-type", action="store_true")
    ap.add_argument("--dedup", action="store_true")
    ap.add_argument("--max-seq-len", type=int, default=64)
    ap.add_argument("--default-query-type-for-txt", default="UNKNOWN")

    # output
    ap.add_argument("--output-path", help="(car/stock) 输出路径（car: 写结果json；stock: infer_file 输出路径）")

    # on-demand（大模型用）
    ap.add_argument("--qwen3-on-demand", action="store_true",
                    help="命中 Qwen3-30B-A3B(-Instruct-2507) 时：按需选空闲卡 + 子进程推理 + 退出释放显存")
    ap.add_argument("--gpu-mem-free-mb", type=int, default=30000, help="选空闲 GPU 的 free mem 阈值(MB)")
    ap.add_argument("--gpu-util-max", type=int, default=10, help="选空闲 GPU 的 util 阈值(%)")

    args = ap.parse_args()

    # ========== CAR ==========
    if args.industry == "car":
        if not args.model_path:
            raise SystemExit("--model-path is required when --industry=car")
        if not args.input_file:
            raise SystemExit("--input-file is required when --industry=car")

        in_path = os.path.abspath(args.input_file)
        if not in_path.lower().endswith(".json"):
            raise SystemExit("car --input-file 目前只支持 .json")

        # 输出路径（没传就自动 derive_output_path）
        if args.output_path:
            out_path = os.path.abspath(args.output_path)
        else:
            out_path = derive_output_path(in_path, prefix="output_")

        model_tag = (args.model_path or "").lower()
        is_big_model = any(x in model_tag for x in BIG_MODELS)

        # ---- 大模型：按需子进程（显存可彻底释放）----
        if is_big_model and args.qwen3_on_demand:
            # 选空闲 GPU（按 tp-size 选够卡）
            try:
                gpus = _pick_free_gpus(
                    tp_size=args.tp_size,
                    mem_free_mb=args.gpu_mem_free_mb,
                    util_max=args.gpu_util_max
                )
            except Exception as e:
                raise SystemExit(f"[Qwen3 on-demand] pick gpu failed: {e}")

            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, gpus))

            # car_intent_core.py 路径：默认同目录
            car_core_path = os.path.join(os.path.dirname(__file__), "car_intent_core.py")
            if not os.path.exists(car_core_path):
                raise SystemExit(f"cannot find car_intent_core.py at: {car_core_path}")

            cmd = [
                sys.executable, car_core_path,
                "--inputs", in_path,
                "--outputs", out_path,
                "--model-path", args.model_path,
                "--batch-size", str(args.batch_size),
                "--max-tokens", str(args.max_tokens),
                "--temperature", str(args.temperature),
                "--top-p", str(args.top_p),
                "--tp-size", str(args.tp_size),
            ]

            # 先打印一次 summary（含 picked_gpus）
            print(json.dumps({
                "ok": True,
                "industry": "car",
                "mode": "qwen3_on_demand_subprocess",
                "model": args.model_path,
                "picked_gpus": env["CUDA_VISIBLE_DEVICES"],
                "input": in_path,
                "output_path": out_path,
            }, ensure_ascii=False, indent=2))

            r = subprocess.run(cmd, env=env)
            if r.returncode != 0:
                raise SystemExit(r.returncode)

            print(json.dumps(
                {"ok": True, "industry": "car", "mode": "qwen3_on_demand_subprocess", "output_path": out_path},
                ensure_ascii=False, indent=2
            ))
            return

        # ---- 小模型：进程内推理（更快，但会常驻占卡）----
        records = _parse_car_records_from_json(in_path)
        if not records:
            raise SystemExit("car input-file 解析到 0 条 records，请检查 JSON 结构/字段")

        results = run_inference(
            records=records,
            model_path=args.model_path,
            batch_size=args.batch_size,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            tensor_parallel_size=args.tp_size,
            enable_token_stats=True,
        )

        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)

        print(json.dumps(
            {"ok": True, "industry": "car", "mode": "inprocess", "n": len(results), "output_path": out_path},
            ensure_ascii=False, indent=2
        ))
        return

    # ========== STOCK ==========
    if args.industry == "stock":
        if args.input_path_in_container:
            in_path = args.input_path_in_container
            result = stock_infer_file(
                base_url=args.stock_url,
                input_path_in_container=in_path,
                output_path_in_container=args.output_path,
                use_query_type=args.use_query_type,
                dedup=args.dedup,
                max_seq_len=args.max_seq_len,
                batch_size=args.batch_size,
                default_query_type_for_txt=args.default_query_type_for_txt,
                api_key=args.stock_api_key,
            )
            print(json.dumps(
                {"ok": True, "industry": "stock", "mode": "infer_file", "raw": result},
                ensure_ascii=False, indent=2
            ))
            return

        if args.input_file:
            in_path = os.path.abspath(args.input_file)
            result = stock_infer_file(
                base_url=args.stock_url,
                input_path_in_container=in_path,
                output_path_in_container=args.output_path,
                use_query_type=args.use_query_type,
                dedup=args.dedup,
                max_seq_len=args.max_seq_len,
                batch_size=args.batch_size,
                default_query_type_for_txt=args.default_query_type_for_txt,
                api_key=args.stock_api_key,
            )
            print(json.dumps(
                {"ok": True, "industry": "stock", "mode": "infer_file", "raw": result},
                ensure_ascii=False, indent=2
            ))
            return

        if args.text:
            raw = stock_infer(
                base_url=args.stock_url,
                queries=args.text,
                use_query_type=args.use_query_type,
                dedup=args.dedup,
                max_seq_len=args.max_seq_len,
                batch_size=min(args.batch_size, 4096),
                api_key=args.stock_api_key,
            )
            print(json.dumps(
                {"ok": True, "industry": "stock", "mode": "infer", "raw": raw},
                ensure_ascii=False, indent=2
            ))
            return

        raise SystemExit("--text or --input-file or --input-path-in-container is required when --industry=stock")


if __name__ == "__main__":
    main()
