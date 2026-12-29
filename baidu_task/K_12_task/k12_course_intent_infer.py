#!/usr/bin/env python
# -*- coding: utf-8 -*-
import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any, Dict, List

from vllm import LLM, SamplingParams

# 定义输出JSON的schema，用于强制JSON格式输出
JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "细分类": {
            "type": "string",
            "enum": ["小学全科", "初中全科", "高中全科", "写作提分", "学段未明", "复读相关", "非K12"]
        },
        "报课意图": {
            "type": "string",
            "enum": ["高", "中", "低"]
        },
        "理由": {"type": "string"}
    },
    "required": ["细分类", "报课意图", "理由"]
}



PROMPT_FILE = Path(__file__).resolve().parent / "k12_course_intent_prompt.md"


def load_prompt_template() -> str:
    rules_text = PROMPT_FILE.read_text(encoding="utf-8").strip()
    return f"""{rules_text}

-----------------------------

## 当前 Query
query: __QUERY__

-----------------------------

请只输出一个 JSON 对象。"""


def load_query_data_from_txt(input_path: str) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    with open(input_path, "r", encoding="utf-8") as f:
        for line in f:
            query = line.strip()
            if not query:
                continue
            items.append({"query": query})
    return items


def load_query_data_from_csv(input_path: str) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    with open(input_path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            query = (row.get("query") or "").strip()
            if not query:
                continue
            items.append(
                {
                    "query": query,
                    "query_type": (row.get("query_type") or "").strip(),
                }
            )
    return items


def load_query_data(input_path: str) -> List[Dict[str, Any]]:
    path = Path(input_path)
    suffix = path.suffix.lower()
    if suffix == ".txt":
        return load_query_data_from_txt(input_path)
    if suffix == ".csv":
        return load_query_data_from_csv(input_path)

    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    items: List[Dict[str, Any]] = []
    if not isinstance(data, list):
        return items

    for x in data:
        if not isinstance(x, dict):
            continue
        query = (x.get("query") or "").strip()
        if not query:
            continue
        items.append(
            {
                "query": query,
                "query_type": (x.get("query_type") or "").strip(),
            }
        )
    return items


def safe_generate_batch(
    llm,
    prompts: List[str],
    init_max_tokens: int = 192,
    min_tokens: int = 16,
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_limit: int = 1024,
) -> List[str]:
    remaining_indices = list(range(len(prompts)))
    results = [""] * len(prompts)
    max_tokens = init_max_tokens
    current_prompts = prompts[:]

    while remaining_indices:
        print(f"[safe_generate_batch] 本轮推理 {len(current_prompts)} 条 | max_tokens={max_tokens}")

        sampling_params = SamplingParams(
            max_tokens=max_tokens,
            min_tokens=min_tokens,
            temperature=temperature,
            top_p=top_p,
            skip_special_tokens=True,
        )
        outputs = llm.generate(current_prompts, sampling_params)

        next_round_prompts = []
        next_round_indices = []
        for i, output in enumerate(outputs):
            global_idx = remaining_indices[i]
            text = output.outputs[0].text if output.outputs else ""
            finish_reason = output.outputs[0].finish_reason if output.outputs else None

            if finish_reason == "length" and max_tokens < max_limit:
                print(f"[警告] prompt[{global_idx}] 输出截断，将提升 max_tokens 重跑")
                next_round_prompts.append(prompts[global_idx])
                next_round_indices.append(global_idx)
            else:
                results[global_idx] = text

        if not next_round_prompts:
            break

        remaining_indices = next_round_indices
        current_prompts = next_round_prompts
        max_tokens *= 2
        if max_tokens > max_limit:
            print(f"[终止] 已达到最大 max_tokens={max_limit}。")
            break

    return results


def build_prompt_for_query(sample: Dict[str, Any], prompt_template: str) -> str:
    query = (sample.get("query") or "").strip()
    return prompt_template.replace("__QUERY__", query)


def build_model_input_for_query(sample: Dict[str, Any], prompt_template: str, tokenizer) -> str:
    query = (sample.get("query") or "").strip()
    # 构建更简洁、更强调格式的提示词
    user_prompt = f"""分析以下K12教育Query，判断其细分类和报课意图。

Query: {query}

要求：
- 只输出一个JSON对象，不要输出任何其他内容
- JSON必须包含三个字段：细分类、报课意图、理由
- 细分类必须是以下之一：小学全科、初中全科、高中全科、写作提分、学段未明、复读相关、非K12
- 报课意图必须是以下之一：高、中、低

输出格式（严格按照此格式，不要添加任何前缀或后缀）：
{{
  "细分类": "判断类别",
  "报课意图": "高/中/低",
  "理由": "简短理由"
}}"""

    if tokenizer is None or not hasattr(tokenizer, "apply_chat_template"):
        return user_prompt

    messages = [
        {
            "role": "system",
            "content": "你是一个K12教育报课意图识别助手。你必须只输出一个JSON对象，格式为：{\"细分类\":\"...\",\"报课意图\":\"...\",\"理由\":\"...\"}。不要输出任何解释、思考过程或其他内容。",
        },
        {
            "role": "user",
            "content": user_prompt,
        },
    ]

    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )


def parse_model_json(text: str) -> dict:
    if not text:
        return {}

    cleaned = text.strip()
    if cleaned.startswith("```"):
        first_newline = cleaned.find("\n")
        last_ticks = cleaned.rfind("```")
        if first_newline != -1 and last_ticks != -1 and last_ticks > first_newline:
            cleaned = cleaned[first_newline + 1:last_ticks].strip()

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        cleaned = cleaned[start : end + 1]

    try:
        return json.loads(cleaned)
    except Exception:
        pass

    candidates = []
    depth = 0
    start_idx = None
    for i, ch in enumerate(cleaned):
        if ch == "{":
            if depth == 0:
                start_idx = i
            depth += 1
        elif ch == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and start_idx is not None:
                    candidates.append(cleaned[start_idx : i + 1])
                    start_idx = None

    last_valid = None
    for cand in candidates:
        try:
            last_valid = json.loads(cand)
        except Exception:
            continue
    return last_valid or {}


def normalize_prediction(parsed: Dict[str, Any]) -> Dict[str, str]:
    return {
        "细分类": str(parsed.get("细分类", "")).strip(),
        "报课意图": str(parsed.get("报课意图", "")).strip(),
        "理由": str(parsed.get("理由", "")).strip(),
    }


def run_inference(
    data: List[Dict[str, Any]],
    model_path: str,
    batch_size: int = 64,
    max_tokens: int = 192,
    temperature: float = 0.0,
    top_p: float = 1.0,
    tensor_parallel_size: int = 1,
    max_model_len: int = 8192,
    gpu_memory_utilization: float = 0.92,
    enforce_eager: bool = False,
) -> List[Dict[str, Any]]:
    total = len(data)
    print(f"共 {total} 条 query，batch_size={batch_size}")
    print(f"加载模型：{model_path}")

    t_global0 = time.time()
    prompt_template = load_prompt_template()

    llm = LLM(
        model=model_path,
        trust_remote_code=True,
        dtype="bfloat16",
        gpu_memory_utilization=gpu_memory_utilization,
        tensor_parallel_size=tensor_parallel_size,
        enable_prefix_caching=True,
        max_model_len=max_model_len,
        enforce_eager=enforce_eager,
    )
    tokenizer = llm.get_tokenizer()

    results: List[Dict[str, Any]] = []
    empty_output_count = 0
    parse_fail_count = 0
    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)
        batch = data[start:end]
        prompts = [build_model_input_for_query(x, prompt_template, tokenizer) for x in batch]

        t0 = time.time()
        texts = safe_generate_batch(
            llm,
            prompts,
            init_max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            max_limit=1024,
        )
        t1 = time.time()

        for i, raw in enumerate(texts):
            parsed = parse_model_json(raw)
            normalized = normalize_prediction(parsed)
            sample = batch[i]
            if not raw.strip():
                empty_output_count += 1
            elif not parsed:
                parse_fail_count += 1
            results.append(
                {
                    "query": sample.get("query", ""),
                    "query_type": sample.get("query_type", ""),
                    "prediction": normalized,
                    "model_json": parsed,
                    "raw_output": raw.split("\n"),
                }
            )

        print(f"[进度] {end}/{total} | batch={len(batch)} | 耗时 {t1 - t0:.2f}s | 单条 {(t1 - t0) / len(batch):.4f}s")

    print(f"总耗时（含加载）：{time.time() - t_global0:.2f}s")
    print(f"空输出条数：{empty_output_count}")
    print(f"解析失败条数：{parse_fail_count}")
    return results


def print_summary(results: List[Dict[str, Any]]) -> None:
    fine_keys = [
        "初中全科",
        "高中全科",
        "小学全科",
        "写作提分",
        "学段未明",
        "复读相关",
        "非K12",
    ]
    intent_keys = ["高", "中", "低"]

    fine_count = {key: 0 for key in fine_keys}
    intent_count = {key: 0 for key in intent_keys}
    empty_pred = 0

    for row in results:
        pred = row.get("prediction", {}) or {}
        fine = str(pred.get("细分类", "")).strip()
        intent = str(pred.get("报课意图", "")).strip()
        if not fine and not intent:
            empty_pred += 1

        if fine:
            fine_count[fine] = fine_count.get(fine, 0) + 1
        if intent:
            intent_count[intent] = intent_count.get(intent, 0) + 1

    total = len(results)

    def pct(x: int) -> float:
        return round((x * 100.0 / total), 4) if total else 0.0

    print("\n========== K12 报课意图分布 ==========")
    print(f"总 query 数        : {total}")
    for key in intent_keys:
        print(f"{key}意图 query 数   : {intent_count[key]} | 占比 {pct(intent_count[key])}%")
    extra_intents = [key for key in intent_count if key not in intent_keys]
    for key in sorted(extra_intents):
        print(f"{key}意图 query 数   : {intent_count[key]} | 占比 {pct(intent_count[key])}%")
    print(f"空预测 query 数    : {empty_pred} | 占比 {pct(empty_pred)}%")
    print("")
    print("========== 细分类分布 ==========")
    for key in fine_keys:
        print(f"{key:<8} : {fine_count[key]:>8} | 占比 {pct(fine_count[key])}%")
    extra_fines = [key for key in fine_count if key not in fine_keys]
    for key in sorted(extra_fines):
        print(f"{key:<8} : {fine_count[key]:>8} | 占比 {pct(fine_count[key])}%")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="输入 txt/csv/json 文件")
    parser.add_argument("--output", required=True, help="输出 JSON 文件")
    parser.add_argument("--model-path", required=True, help="vLLM 模型路径")
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--max-tokens", type=int, default=192)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--tp-size", type=int, default=1)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.92)
    parser.add_argument("--enforce-eager", action="store_true", help="禁用 torch compile，绕过 triton 编译问题")
    return parser.parse_args()


def main():
    args = parse_args()
    data = load_query_data(args.input)
    print(f"读取 {len(data)} 条 query")

    results = run_inference(
        data=data,
        model_path=args.model_path,
        batch_size=args.batch_size,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        tensor_parallel_size=args.tp_size,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enforce_eager=args.enforce_eager,
    )

    print_summary(results)

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n预测结果已写入：{args.output}")


if __name__ == "__main__":
    main()
