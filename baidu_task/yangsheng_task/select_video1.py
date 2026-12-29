#!/usr/bin/env python
# -*- coding: utf-8 -*-

import argparse
import json
import os
import time
from typing import Any, Dict, List, Optional, Tuple, TYPE_CHECKING

if TYPE_CHECKING:
    from vllm import LLM


DEFAULT_TESTSET_PATH = "/ssd3/qianxiyu/task/yangsheng_task/mtk_yangsheng_intention_dataset.json"

PROMPT_TEMPLATE = r"""
你是中医养生意图分类器。
把 query 分成：养生 / 泛健康非养生 / 非养生。
只输出：
{{"label":"养生"}} 或 {{"label":"泛健康非养生"}} 或 {{"label":"非养生"}}
规则：
1. 先看是否有明确中医/养生信号：
中医/中药/中成药/方剂/药材/食疗/针灸/经络/穴位/
阴虚阳虚/气血/痰湿/血瘀/肝火/脾肾/国医堂/中医馆/中医院。
无明确中医或养生信号，且只是普通食物/烹饪/营养/职业学业/采购招标/无关话题，判【非养生】。

2. 有中医信号默认【养生】：
功效作用、体质适配、症状分析、调理方法、
方剂配伍、药膳、针灸调理、舌象图、
美容祛斑祛疤抗衰生发、
中成药/方剂的区别、哪个好、能否一起吃、怎么治，通常都算【养生】。

3. 以下判【泛健康非养生】：
医院/医生/门诊/官网/研究所/国医馆/挂号/推荐/排名/附近/看什么科；
价格/费用/购买/品牌；
注射/医美/升白针/减肥药/保健品；
症状 + 是否治疗/用药/副作用；
涉及药物联用、搭配、是否同服的咨询；
仅列出药材名且无调理、功效、体质适配等语义的药方列表；
仅涉及中医辨证归类、证型判断的问题；
医美/注射后饮食建议；
中成药联用、搭配、是否同服的咨询，即使无明确治疗意图也判【泛健康非养生】；
涉及中医辨证归类但无调理建议的咨询，判【泛健康非养生】。

4. 冲突时：
不确定时，不轻易判【非养生】；
中医调理/辨证/方剂/功效类优先【养生】；
只有就医、购买、注射医美、明确治疗决策时，才判【泛健康非养生】。

用户查询：{query}
""".strip()

VALID_LABELS = {"养生", "泛健康非养生", "非养生"}


def load_data(input_path: str) -> List[Dict[str, Any]]:
    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"{input_path} 内容不是 list")
    return data


def build_prompt(query: str) -> str:
    return PROMPT_TEMPLATE.format(query=(query or "").strip())


def derive_output_path(input_path: str, prefix: str = "output_") -> str:
    dir_name = os.path.dirname(input_path)
    base_name = os.path.basename(input_path)
    stem, _ = os.path.splitext(base_name)
    out_name = prefix + stem + ".json"
    return os.path.join(dir_name, out_name)


def parse_model_json(text: str) -> Dict[str, Any]:
    if not text:
        return {}

    cleaned = text.strip()

    if cleaned.startswith("```"):
        first_newline = cleaned.find("\n")
        last_ticks = cleaned.rfind("```")
        if first_newline != -1 and last_ticks != -1 and last_ticks > first_newline:
            cleaned = cleaned[first_newline + 1:last_ticks].strip()

    try:
        return json.loads(cleaned)
    except Exception:
        pass

    candidates: List[str] = []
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
                    candidates.append(cleaned[start_idx:i + 1])
                    start_idx = None

    for cand in reversed(candidates):
        try:
            return json.loads(cand)
        except Exception:
            continue

    return {}


def normalize_label(label: str) -> str:
    value = (label or "").strip()
    if value in VALID_LABELS:
        return value

    value = value.replace(" ", "")
    aliases = {
        "泛健康": "泛健康非养生",
        "泛健康非养生类": "泛健康非养生",
        "非养生类": "非养生",
    }
    return aliases.get(value, "")


def safe_generate_batch(
    llm: "LLM",
    prompts: List[str],
    init_max_tokens: int,
    temperature: float,
    top_p: float,
    max_limit: int = 512,
    stop: Optional[List[str]] = None,
    lora_request=None,
) -> List[str]:
    from vllm import SamplingParams

    remaining_indices = list(range(len(prompts)))
    results = [""] * len(prompts)
    max_tokens = init_max_tokens
    current_prompts = prompts[:]

    while remaining_indices:
        sampling_params = SamplingParams(
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stop=stop,
        )

        outputs = llm.generate(
          current_prompts,
          sampling_params,
          lora_request=lora_request,
        )

        next_prompts: List[str] = []
        next_indices: List[int] = []

        for i, output in enumerate(outputs):
            global_idx = remaining_indices[i]
            raw = output.outputs[0].text if output.outputs else ""
            finish_reason = output.outputs[0].finish_reason if output.outputs else None

            if finish_reason == "length" and max_tokens < max_limit:
                next_prompts.append(prompts[global_idx])
                next_indices.append(global_idx)
            else:
                results[global_idx] = raw

        if not next_prompts:
            break

        current_prompts = next_prompts
        remaining_indices = next_indices
        max_tokens = min(max_tokens * 2, max_limit)

    return results


def count_output_tokens(tokenizer, texts: List[str]) -> int:
    total = 0
    for text in texts:
        if not text:
            continue
        try:
            total += len(tokenizer.encode(text, add_special_tokens=False))
        except Exception:
            pass
    return total


def evaluate(results: List[Dict[str, Any]]) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    tp = fp = fn = tn = 0
    exact_match = 0
    total = 0
    errors: List[Dict[str, Any]] = []

    pred_dist = {"养生": 0, "泛健康非养生": 0, "非养生": 0, "其他": 0}
    gt_dist = {"养生": 0, "泛健康非养生": 0, "非养生": 0, "其他": 0}

    for r in results:
        gt = (r.get("人工确认") or "").strip()
        pred = (r.get("prediction") or "").strip()

        if not gt:
            continue

        total += 1

        if gt in gt_dist:
            gt_dist[gt] += 1
        else:
            gt_dist["其他"] += 1

        if pred in pred_dist:
            pred_dist[pred] += 1
        else:
            pred_dist["其他"] += 1

        if gt == pred:
            exact_match += 1
        else:
            errors.append(
                {
                    "query": r.get("query", ""),
                    "gt": gt,
                    "pred": pred,
                    "raw_output": r.get("raw_output", ""),
                }
            )

        gt_positive = gt in ("养生", "泛健康非养生")
        pred_positive = pred in ("养生", "泛健康非养生")

        if gt_positive and pred_positive:
            tp += 1
        elif gt_positive and not pred_positive:
            fn += 1
        elif not gt_positive and pred_positive:
            fp += 1
        else:
            tn += 1

    accuracy_binary = (tp + tn) / total if total else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    accuracy_3cls = exact_match / total if total else 0.0

    metrics = {
        "total_labeled": total,
        "binary_accuracy": round(accuracy_binary, 4),
        "binary_precision": round(precision, 4),
        "binary_recall": round(recall, 4),
        "binary_f1": round(f1, 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "three_class_accuracy": round(accuracy_3cls, 4),
        "exact_match": exact_match,
        "gt_distribution": gt_dist,
        "pred_distribution": pred_dist,
    }
    return metrics, errors


def run_inference_qps_eval(
    data: List[Dict[str, Any]],
    base_model_path: str,
    lora_path: str = "",
    lora_name: str = "yangsheng_lora",
    lora_id: int = 1,
    batch_size: int = 16,
    max_tokens: int = 64,
    temperature: float = 0.0,
    top_p: float = 1.0,
    tensor_parallel_size: int = 1,
) -> Dict[str, Any]:
    from vllm import LLM

    
    from vllm.lora.request import LoRARequest

    num_samples = len(data)
    print(f"共 {num_samples} 条 query，batch_size={batch_size}")
    print(f"加载底座模型：{base_model_path}")
    if lora_path:
      print(f"加载 LoRA adapter：{lora_path}")

    llm = LLM(
     model=base_model_path,
     trust_remote_code=True,
     dtype="bfloat16",
     gpu_memory_utilization=0.85,
     tensor_parallel_size=tensor_parallel_size,
     enable_lora=bool(lora_path),   # 关键
    )

    tokenizer = llm.get_tokenizer()
    lora_request = None
    if lora_path:
        lora_request = LoRARequest(lora_name, lora_id, lora_path)
    all_results: List[Dict[str, Any]] = []
    total_output_tokens = 0

    infer_start_time = time.time()

    for start_idx in range(0, num_samples, batch_size):
        end_idx = min(start_idx + batch_size, num_samples)
        batch = data[start_idx:end_idx]

        prompts: List[str] = []
        for item in batch:
            query = item.get("query", "")
            messages = [{"role": "user", "content": build_prompt(query)}]
            prompt_text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            prompts.append(prompt_text)

        batch_start_time = time.time()

        texts = safe_generate_batch(
        llm=llm,
        prompts=prompts,
        init_max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        max_limit=512,
        stop=["}"],
        lora_request=lora_request,
        )

        batch_elapsed = time.time() - batch_start_time
        batch_output_tokens = count_output_tokens(tokenizer, texts)
        total_output_tokens += batch_output_tokens

        for item, raw in zip(batch, texts):
            fixed_raw = (raw or "").strip()
            if fixed_raw.count("{") > fixed_raw.count("}"):
                fixed_raw += "}"

            parsed = parse_model_json(fixed_raw)
            pred_label = normalize_label(str(parsed.get("label", "")))

            all_results.append(
                {
                    "query": item.get("query", ""),
                    "人工确认": item.get("人工确认", ""),
                    "prediction": pred_label,
                    "raw_output": fixed_raw,
                }
            )

        batch_qps = len(batch) / batch_elapsed if batch_elapsed > 0 else 0.0
        batch_tps = batch_output_tokens / batch_elapsed if batch_elapsed > 0 else 0.0

        print(
            f"[进度] {end_idx}/{num_samples} | "
            f"batch耗时 {batch_elapsed:.3f}s | "
            f"batch QPS {batch_qps:.3f} | "
            f"batch output_tokens/s {batch_tps:.3f}"
        )

    infer_elapsed = time.time() - infer_start_time
    overall_qps = num_samples / infer_elapsed if infer_elapsed > 0 else 0.0
    overall_tps = total_output_tokens / infer_elapsed if infer_elapsed > 0 else 0.0

    labeled_count = sum(1 for x in all_results if (x.get("人工确认") or "").strip())
    performance = {
        "total_queries": num_samples,
        "labeled_queries": labeled_count,
        "elapsed_sec": round(infer_elapsed, 4),
        "qps": round(overall_qps, 4),
        "total_output_tokens": total_output_tokens,
        "output_tokens_per_sec": round(overall_tps, 4),
        "batch_size": batch_size,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "tensor_parallel_size": tensor_parallel_size,
        "base_model_path": base_model_path,
        "lora_path": lora_path,
    }

    if labeled_count > 0:
        eval_metrics, errors = evaluate(all_results)
    else:
        eval_metrics, errors = {}, []

    return {
        "performance": performance,
        "evaluation": eval_metrics,
        "errors": errors[:100],
        "results": all_results,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="中医养生意图识别：QPS + Accuracy/F1 评估")
    parser.add_argument("--input", default=DEFAULT_TESTSET_PATH, help="输入 JSON 文件路径")
    parser.add_argument("--output", required=False, help="输出 JSON 文件路径")

    # 改这里
    parser.add_argument("--base-model-path", required=True, help="底座模型路径")
    parser.add_argument("--lora-path", default="/ssd3/qianxiyu/task/yangsheng_task/qwen3_yangsheng_lora", help="LoRA adapter 路径，可选；不填则走底座模型")
    parser.add_argument("--lora-name", default="qwen3_yangsheng_lora", help="LoRA 名称")
    parser.add_argument("--lora-id", type=int, default=1, help="LoRA 整数ID")

    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--max-tokens", type=int, default=20)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--tp-size", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    data = load_data(args.input)
    out_path = args.output or derive_output_path(args.input)

    print(f"加载数据：{len(data)} 条")
    labeled_count = sum(1 for x in data if (x.get("人工确认") or "").strip())
    print(f"人工标注样本：{labeled_count} 条")

    total_start_time = time.time()

    output_data = run_inference_qps_eval(
    data=data,
    base_model_path=args.base_model_path,
    lora_path=args.lora_path,
    lora_name=args.lora_name,
    lora_id=args.lora_id,
    batch_size=args.batch_size,
    max_tokens=args.max_tokens,
    temperature=args.temperature,
    top_p=args.top_p,
    tensor_parallel_size=args.tp_size,
    )

    total_elapsed = time.time() - total_start_time

    perf = output_data["performance"]
    eval_metrics = output_data["evaluation"]

    print("\n===== 性能指标 =====")
    print(f"总耗时: {total_elapsed:.3f}s")
    print(f"总 query 数: {perf['total_queries']}")
    print(f"标注 query 数: {perf['labeled_queries']}")
    print(f"推理耗时: {perf['elapsed_sec']}s")
    print(f"QPS: {perf['qps']} queries/s")
    print(f"总输出 tokens: {perf['total_output_tokens']}")
    print(f"输出 token 吞吐: {perf['output_tokens_per_sec']} tokens/s")

    if eval_metrics:
        print("\n===== 效果指标 =====")
        print(f"评估样本数: {eval_metrics['total_labeled']}")
        print("\n--- 二分类（正类=养生+泛健康非养生，负类=非养生）---")
        print(f"Accuracy :  {eval_metrics['binary_accuracy']}")
        print(f"Precision:  {eval_metrics['binary_precision']}")
        print(f"Recall   :  {eval_metrics['binary_recall']}")
        print(f"F1       :  {eval_metrics['binary_f1']}")
        print(
            f"TP={eval_metrics['tp']}  "
            f"FP={eval_metrics['fp']}  "
            f"FN={eval_metrics['fn']}  "
            f"TN={eval_metrics['tn']}"
        )

        print("\n--- 三分类 ---")
        print(
            f"三分类精确匹配准确率: "
            f"{eval_metrics['three_class_accuracy']} "
            f"({eval_metrics['exact_match']}/{eval_metrics['total_labeled']})"
        )

        print("\n--- 标签分布 ---")
        print(f"GT分布:   {eval_metrics['gt_distribution']}")
        print(f"预测分布: {eval_metrics['pred_distribution']}")
    else:
        print("\n未发现人工标注字段，跳过 Accuracy / Recall / F1 评估。")

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)

    print(f"\n结果已保存至：{out_path}")


if __name__ == "__main__":
    main()