#!/usr/bin/env python
"""Validate vLLM JSON Schema decoding on de-duplicated local car queries."""
import argparse
import hashlib
import json
import os
import random
import time
from pathlib import Path


MODEL = "/ssd3/qianxiyu/Qwen3-30B-A3B-Instruct-2507"
SCHEMA = {
    "type": "object",
    "properties": {
        "购买意向": {
            "type": "string",
            "enum": ["已购车", "高购买意向", "低购买意向"],
        },
        "判断理由": {"type": "string"},
    },
    "required": ["购买意向", "判断理由"],
    "additionalProperties": False,
}
VALID_INTENTS = set(SCHEMA["properties"]["购买意向"]["enum"])


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", default="6")
    parser.add_argument("--queries", required=True, help="JSON array with a query field")
    parser.add_argument("--batch-size", type=int, default=9000)
    parser.add_argument("--warmup", type=int, default=64)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def load_unique_queries(path: Path, count: int):
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError("query source must be a JSON array")
    seen = set()
    unique = []
    for row in rows:
        query = str(row.get("query", "")).strip() if isinstance(row, dict) else ""
        if query and query not in seen:
            seen.add(query)
            unique.append(query)
    if len(unique) < count:
        raise ValueError(f"only {len(unique)} unique nonempty queries available")
    return random.Random(20260815).sample(unique, count), len(unique)


def main():
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    os.environ.setdefault("VLLM_USE_V1", "1")

    from vllm import LLM, SamplingParams
    from vllm.sampling_params import GuidedDecodingParams
    from car_intent_core import build_prompt

    source_path = Path(args.queries)
    queries, source_unique = load_unique_queries(source_path, args.batch_size)
    prompts = [build_prompt(query) for query in queries]
    llm = LLM(
        model=MODEL,
        trust_remote_code=True,
        dtype="bfloat16",
        gpu_memory_utilization=0.85,
        tensor_parallel_size=1,
        max_model_len=8192,
        enforce_eager=True,
    )
    params = SamplingParams(
        max_tokens=args.max_tokens,
        temperature=0.0,
        top_p=1.0,
        # vLLM V1 is initialized with guided_decoding_backend=auto; request-level
        # backend selection is rejected by this version.
        guided_decoding=GuidedDecodingParams(json=SCHEMA),
    )
    llm.generate(prompts[:args.warmup], params)

    started = time.perf_counter()
    outputs = llm.generate(prompts, params)
    elapsed = time.perf_counter() - started

    empty = 0
    strict_invalid = 0
    contract_invalid = 0
    fenced = 0
    replacement = 0
    invalid_samples = []
    for index, output in enumerate(outputs):
        raw = output.outputs[0].text if output.outputs else ""
        if not raw.strip():
            empty += 1
        if raw.lstrip().startswith("```"):
            fenced += 1
        if "\ufffd" in raw:
            replacement += 1
        try:
            parsed = json.loads(raw)
        except (TypeError, json.JSONDecodeError):
            strict_invalid += 1
            parsed = None
        valid = (
            isinstance(parsed, dict)
            and set(parsed) == {"购买意向", "判断理由"}
            and parsed.get("购买意向") in VALID_INTENTS
            and isinstance(parsed.get("判断理由"), str)
            and bool(parsed["判断理由"].strip())
        )
        if not valid:
            contract_invalid += 1
            if len(invalid_samples) < 20:
                invalid_samples.append({
                    "index": index,
                    "query_sha256_prefix": hashlib.sha256(
                        queries[index].encode("utf-8")
                    ).hexdigest()[:12],
                    "raw_chars": len(raw),
                })

    result = {
        "workload": "real local car queries; model-only; no HTTP/BOS/cache/parser",
        "guided_decoding": {"backend": "auto", "schema": SCHEMA},
        "query_source": {
            "source_file": source_path.name,
            "source_unique_queries": source_unique,
            "selected_unique_queries": len(queries),
        },
        "batch_size": args.batch_size,
        "completed": len(outputs),
        "elapsed_sec": round(elapsed, 3),
        "qps": round(len(outputs) / elapsed, 2),
        "output_check": {
            "empty_outputs": empty,
            "strict_json_invalid_outputs": strict_invalid,
            "invalid_contract_outputs": contract_invalid,
            "markdown_fence_outputs": fenced,
            "replacement_char_outputs": replacement,
            "invalid_samples": invalid_samples,
        },
    }
    Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
