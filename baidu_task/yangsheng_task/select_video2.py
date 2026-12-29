#!/usr/bin/env python
# -*- coding: utf-8 -*-

import argparse
import json
import os
import time
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple, TYPE_CHECKING

if TYPE_CHECKING:
    from vllm import LLM


DEFAULT_TESTSET_PATH = "/ssd3/qianxiyu/task/yangsheng_task/中医养生_多标签_intention_dataset.json"

PROMPT_TEMPLATE = r"""
你是中医养生意图分类器。只输出1个JSON，不要解释。标签必须逐字使用标准名。
一级只能是：养生 / 泛健康 / 非养生。
一级=养生时，二级只能是：中医体质调理 / 药食同源/食疗 / 中成药/方剂咨询 / 经络穴位/典籍 / 养生动作/方法 / 四季时令养生 / 品牌评价。
一级=泛健康时，二级只能是：医疗机构/商业信息 / 医美/注射类 / 抗衰保健品(非传统) / 疾病管理/治疗 / 药品相关 / 医疗检查/手术相关。
只有一级=非养生时，二级可为 ""。

一级规则：
有中药、方剂、药材、食疗、针灸、经络、穴位、阴虚阳虚、气血、肝火脾肾等中医语义 => 养生。
医院医生挂号科室地址费用、疾病治疗、西药、检查手术、医美注射、现代抗衰 => 泛健康。
其余 => 非养生。

二级关键规则：
1. 中医体质调理：问阴虚阳虚、气血、湿热、肝火、某体质吃什么、什么中药、怎么调理；已知方剂问适合什么体质也算。
   “中医叫什么病名”“舌头图/舌苔看什么虚火”“针灸哪里”这类辨证归因，也归此类。
2. 中成药/方剂咨询：只有明确在问已命名方剂/中成药/中医语义成品名本身，或明确求中药方子、配方大全、中成药有哪些、最好的中成药，才归此类。
   问某个丸/散/汤/胶囊/片本身的功效、性质、寒热、湿热寒湿、补阴补阳、有没有用、哪个好，归此类；问“适合什么体质/什么人能吃”优先归中医体质调理。
   机构名、名医经验、疾病治疗方案，不归此类。
3. 药食同源/食疗：问药材食材功效、搭配、泡水、煲汤、食补、配伍；长药材列表、克数、主治、能一起配伍吗，只要无稳定方剂名，都归此类。
   即使出现“方子/配方”字样，只要主体是长药材清单、配伍、剂量、主治，不归中成药/方剂咨询。
4. 养生动作/方法：问针灸、艾灸、泡脚等方法本身、步骤、效果、适合性、做完怎么办；“针灸中医”“中医针灸”“艾灸哪个部位”归此类。
5. 经络穴位/典籍：只有明确问穴位、穴位名、针灸哪个部位、经络、位置、图解、哪条经、典籍出处时才归此类。
   明确穴位名如足三里、血海、肾俞、膻中，也归此类；“腰疼针灸哪个部位最快”归此类。
   舌头图、舌苔、某症状属于什么病名、辨证名、针灸哪里、艾灸哪里，都不归此类。
   只出现“经络/穴位”字样但主题是艺术装置、书籍、咒语、文化内容时，也不归此类，应判非养生。
6. 四季时令养生：春天/春季/夏秋冬/三伏天/节气/时令，或泛问养肝护肝方法；若问具体食材、汤方、泡水喝，仍归药食同源/食疗。
7. 疾病管理/治疗：具体疾病、病名、慢病、疾病饮食/用药管理，如降血糖药吃什么水果、感冒痰多吃什么止咳药、血脂高中医叫什么病。
   只要前提是糖尿病、高血压高血脂高尿酸、术后、支架、瘢痕体质术后等具体疾病或医疗状态，即使又问早餐、中药方子、胶原蛋白、抹什么药，也仍归疾病管理/治疗。
   仅问中医病名、风寒风热、阴虚阳虚、辨证名，不算疾病管理/治疗。
8. 医疗检查/手术相关：生白针/升白针、拔牙后、散光挂眼科什么科。
9. 药品相关：疤痕/痘印/祛斑场景中的胶囊、药膏、凝胶、药水、外敷；若已给出明确中成药名，则可归中成药/方剂咨询。
10. 医疗机构/商业信息：挂什么科、要不要挂号、哪个医生、哪家医院。
11. 抗衰保健品(非传统)：羊胎素、AKG、胶原蛋白肽等现代保健品。
12. 品牌评价：云南本草、北京养生堂等品牌真假/效果/是否管用。

判别模板：
- “某方剂/某丸适合阴虚还是阳虚、适合什么体质” -> 中医体质调理
- “求某症状/功效的中药方子、配方大全、中成药推荐” -> 中成药/方剂咨询
- “很多药材/食材能否一起配伍、泡水、煲汤、食补” -> 药食同源/食疗
- “针灸/艾灸/泡脚怎么做、做完怎么办、补还是耗” -> 养生动作/方法
- “某季节/节气如何养生” -> 四季时令养生
- “某病吃什么药、能不能喝什么、怎么治” -> 疾病管理/治疗
- “治疗注射后反应、拔牙后、挂什么专科” -> 医疗检查/手术相关
- “祛斑祛疤祛痘印用什么胶囊/药膏/凝胶/药水” -> 药品相关

query：{query}
""".strip()

VALID_LABELS_L1 = {"养生", "泛健康", "非养生"}

VALID_LABELS_L2_YANGSHENG = {
    "中成药/方剂咨询", "中医体质调理", "药食同源/食疗",
    "经络穴位/典籍", "四季时令养生", "养生动作/方法", "品牌评价",
}

VALID_LABELS_L2_FANJIANKANG = {
    "医美/注射类", "抗衰保健品(非传统)", "疾病管理/治疗",
    "医疗检查/手术相关", "医疗机构/商业信息", "药品相关",
}

VALID_LABELS_L2 = VALID_LABELS_L2_YANGSHENG | VALID_LABELS_L2_FANJIANKANG

L1_TO_L2 = {
    "养生": VALID_LABELS_L2_YANGSHENG,
    "泛健康": VALID_LABELS_L2_FANJIANKANG,
    "非养生": set(),
}


def load_data(input_path: str) -> List[Dict[str, Any]]:
    _L1_ALIAS = {"泛健康非养生": "泛健康"}
    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"{input_path} 内容不是 list")
    for x in data:
        gt_l1 = str(x.get("人工确认", "") or x.get("人工确认一级", "")).strip()
        gt_l1 = _L1_ALIAS.get(gt_l1, gt_l1)
        x["人工确认"] = gt_l1
        gt_l2 = str(x.get("人工确认二级", "") or "").strip()
        x["人工确认二级"] = gt_l2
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


def validate_label_l1(label: str) -> str:
    value = (label or "").strip()
    return value if value in VALID_LABELS_L1 else ""


def validate_label_l2(label: str, l1: str) -> str:
    value = (label or "").strip()
    if not value:
        return ""
    valid_set = L1_TO_L2.get(l1, set())
    return value if value in valid_set else ""


def safe_generate_batch(
    llm: "LLM",
    prompts: List[str],
    init_max_tokens: int,
    temperature: float,
    top_p: float,
    max_limit: int = 512,
    stop: Optional[List[str]] = None,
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

        outputs = llm.generate(current_prompts, sampling_params)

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


def evaluate_l1(results: List[Dict[str, Any]]) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    tp = fp = fn = tn = 0
    exact_match = 0
    total = 0
    errors: List[Dict[str, Any]] = []

    pred_dist: Dict[str, int] = {"养生": 0, "泛健康": 0, "非养生": 0, "其他": 0}
    gt_dist: Dict[str, int] = {"养生": 0, "泛健康": 0, "非养生": 0, "其他": 0}
    label_stats = {
        label: {"tp": 0, "fp": 0, "fn": 0, "support": 0}
        for label in VALID_LABELS_L1
    }

    for r in results:
        gt = (r.get("gt_l1") or "").strip()
        pred = (r.get("pred_l1") or "").strip()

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

        for label in VALID_LABELS_L1:
            if gt == label:
                label_stats[label]["support"] += 1
            if gt == label and pred == label:
                label_stats[label]["tp"] += 1
            elif gt != label and pred == label:
                label_stats[label]["fp"] += 1
            elif gt == label and pred != label:
                label_stats[label]["fn"] += 1

        if gt == pred:
            exact_match += 1
        else:
            errors.append(
                {
                    "query": r.get("query", ""),
                    "gt_l1": gt,
                    "pred_l1": pred,
                    "raw_output": r.get("raw_output", ""),
                }
            )

        gt_positive = gt in ("养生", "泛健康")
        pred_positive = pred in ("养生", "泛健康")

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

    per_label_metrics = {}
    for label, stat in label_stats.items():
        lp = stat["tp"] / (stat["tp"] + stat["fp"]) if (stat["tp"] + stat["fp"]) else 0.0
        lr = stat["tp"] / (stat["tp"] + stat["fn"]) if (stat["tp"] + stat["fn"]) else 0.0
        lf1 = 2 * lp * lr / (lp + lr) if (lp + lr) else 0.0
        per_label_metrics[label] = {
            "precision": round(lp, 4), "recall": round(lr, 4), "f1": round(lf1, 4),
            "support": stat["support"], "tp": stat["tp"], "fp": stat["fp"], "fn": stat["fn"],
        }

    metrics = {
        "total_labeled": total,
        "binary_accuracy": round(accuracy_binary, 4),
        "binary_precision": round(precision, 4),
        "binary_recall": round(recall, 4),
        "binary_f1": round(f1, 4),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "three_class_accuracy": round(accuracy_3cls, 4),
        "exact_match": exact_match,
        "per_label_metrics": per_label_metrics,
        "gt_distribution": gt_dist,
        "pred_distribution": pred_dist,
    }
    return metrics, errors


def evaluate_l2(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    total = 0
    exact_match = 0
    errors: List[Dict[str, Any]] = []

    all_l2_labels = VALID_LABELS_L2
    label_stats = {
        label: {"tp": 0, "fp": 0, "fn": 0, "support": 0}
        for label in all_l2_labels
    }
    gt_dist: Dict[str, int] = Counter()
    pred_dist: Dict[str, int] = Counter()

    for r in results:
        gt_l1 = (r.get("gt_l1") or "").strip()
        gt_l2 = (r.get("gt_l2") or "").strip()
        pred_l2 = (r.get("pred_l2") or "").strip()

        if not gt_l2:
            continue

        total += 1
        gt_dist[gt_l2] += 1
        pred_dist[pred_l2 or "(空)"] += 1

        for label in all_l2_labels:
            if gt_l2 == label:
                label_stats[label]["support"] += 1
            if gt_l2 == label and pred_l2 == label:
                label_stats[label]["tp"] += 1
            elif gt_l2 != label and pred_l2 == label:
                label_stats[label]["fp"] += 1
            elif gt_l2 == label and pred_l2 != label:
                label_stats[label]["fn"] += 1

        if gt_l2 == pred_l2:
            exact_match += 1
        else:
            errors.append({
                "query": r.get("query", ""),
                "gt_l1": gt_l1, "gt_l2": gt_l2,
                "pred_l1": r.get("pred_l1", ""), "pred_l2": pred_l2,
                "raw_output": r.get("raw_output", ""),
            })

    accuracy = exact_match / total if total else 0.0

    per_label_metrics = {}
    for label, stat in label_stats.items():
        if stat["support"] == 0 and stat["fp"] == 0:
            continue
        lp = stat["tp"] / (stat["tp"] + stat["fp"]) if (stat["tp"] + stat["fp"]) else 0.0
        lr = stat["tp"] / (stat["tp"] + stat["fn"]) if (stat["tp"] + stat["fn"]) else 0.0
        lf1 = 2 * lp * lr / (lp + lr) if (lp + lr) else 0.0
        per_label_metrics[label] = {
            "precision": round(lp, 4), "recall": round(lr, 4), "f1": round(lf1, 4),
            "support": stat["support"], "tp": stat["tp"], "fp": stat["fp"], "fn": stat["fn"],
        }

    metrics = {
        "total_with_l2_gt": total,
        "l2_accuracy": round(accuracy, 4),
        "l2_exact_match": exact_match,
        "per_label_metrics": per_label_metrics,
        "gt_distribution": dict(gt_dist.most_common()),
        "pred_distribution": dict(pred_dist.most_common()),
    }
    return metrics, errors


def run_inference_qps_eval(
    data: List[Dict[str, Any]],
    model_path: str,
    batch_size: int = 16,
    max_tokens: int = 64,
    temperature: float = 0.0,
    top_p: float = 1.0,
    tensor_parallel_size: int = 1,
) -> Dict[str, Any]:
    from vllm import LLM

    num_samples = len(data)
    print(f"共 {num_samples} 条 query，batch_size={batch_size}")
    print(f"加载模型：{model_path}")

    llm = LLM(
        model=model_path,
        trust_remote_code=True,
        dtype="bfloat16",
        gpu_memory_utilization=0.88,
        max_model_len=8192,
        tensor_parallel_size=tensor_parallel_size,
    )

    tokenizer = llm.get_tokenizer()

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
        )

        batch_elapsed = time.time() - batch_start_time
        batch_output_tokens = count_output_tokens(tokenizer, texts)
        total_output_tokens += batch_output_tokens

        for item, raw in zip(batch, texts):
            fixed_raw = (raw or "").strip()
            if fixed_raw.count("{") > fixed_raw.count("}"):
                fixed_raw += "}"

            parsed = parse_model_json(fixed_raw)

            # extract L1
            pred_l1_raw = str(parsed.get("一级", "") or parsed.get("label", ""))
            pred_l1 = validate_label_l1(pred_l1_raw)

            # extract L2
            pred_l2_raw = str(parsed.get("二级", ""))
            pred_l2 = validate_label_l2(pred_l2_raw, pred_l1)

            gt_l1 = item.get("人工确认", "")
            gt_l2 = item.get("人工确认二级", "")

            all_results.append(
                {
                    "query": item.get("query", ""),
                    "gt_l1": gt_l1,
                    "gt_l2": gt_l2,
                    "pred_l1": pred_l1,
                    "pred_l2": pred_l2,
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

    labeled_l1_count = sum(1 for x in all_results if (x.get("gt_l1") or "").strip())
    labeled_l2_count = sum(1 for x in all_results if (x.get("gt_l2") or "").strip())
    performance = {
        "total_queries": num_samples,
        "labeled_l1_queries": labeled_l1_count,
        "labeled_l2_queries": labeled_l2_count,
        "elapsed_sec": round(infer_elapsed, 4),
        "qps": round(overall_qps, 4),
        "total_output_tokens": total_output_tokens,
        "output_tokens_per_sec": round(overall_tps, 4),
        "batch_size": batch_size,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "tensor_parallel_size": tensor_parallel_size,
        "model_path": model_path,
    }

    if labeled_l1_count > 0:
        eval_l1, errors_l1 = evaluate_l1(all_results)
    else:
        eval_l1, errors_l1 = {}, []

    if labeled_l2_count > 0:
        eval_l2, errors_l2 = evaluate_l2(all_results)
    else:
        eval_l2, errors_l2 = {}, []

    return {
        "performance": performance,
        "evaluation_l1": eval_l1,
        "evaluation_l2": eval_l2,
        "errors_l1": errors_l1[:100],
        "errors_l2": errors_l2[:100],
        "results": all_results,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="中医养生意图识别：一级+二级分类 QPS + Accuracy/F1 评估")
    parser.add_argument("--input", default=DEFAULT_TESTSET_PATH, help="输入 JSON 文件路径")
    parser.add_argument("--output", required=False, help="输出 JSON 文件路径")
    parser.add_argument("--model-path", required=True, help="模型路径")
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--tp-size", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    data = load_data(args.input)
    out_path = args.output or derive_output_path(args.input)

    print(f"加载数据：{len(data)} 条")
    labeled_l1 = sum(1 for x in data if (x.get("人工确认") or "").strip())
    labeled_l2 = sum(1 for x in data if (x.get("人工确认二级") or "").strip())
    print(f"一级标注样本：{labeled_l1} 条")
    print(f"二级标注样本：{labeled_l2} 条")

    total_start_time = time.time()

    output_data = run_inference_qps_eval(
        data=data,
        model_path=args.model_path,
        batch_size=args.batch_size,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        tensor_parallel_size=args.tp_size,
    )

    total_elapsed = time.time() - total_start_time

    perf = output_data["performance"]
    eval_l1 = output_data["evaluation_l1"]
    eval_l2 = output_data["evaluation_l2"]

    print("\n===== 性能指标 =====")
    print(f"总耗时: {total_elapsed:.3f}s")
    print(f"总 query 数: {perf['total_queries']}")
    print(f"一级标注 query 数: {perf['labeled_l1_queries']}")
    print(f"二级标注 query 数: {perf['labeled_l2_queries']}")
    print(f"推理耗时: {perf['elapsed_sec']}s")
    print(f"QPS: {perf['qps']} queries/s")
    print(f"总输出 tokens: {perf['total_output_tokens']}")
    print(f"输出 token 吞吐: {perf['output_tokens_per_sec']} tokens/s")

    if eval_l1:
        print("\n" + "=" * 50)
        print("===== 一级分类效果指标 =====")
        print("=" * 50)
        print(f"评估样本数: {eval_l1['total_labeled']}")
        print("\n--- 二分类（正类=养生+泛健康，负类=非养生）---")
        print(f"Accuracy :  {eval_l1['binary_accuracy']}")
        print(f"Precision:  {eval_l1['binary_precision']}")
        print(f"Recall   :  {eval_l1['binary_recall']}")
        print(f"F1       :  {eval_l1['binary_f1']}")
        print(
            f"TP={eval_l1['tp']}  "
            f"FP={eval_l1['fp']}  "
            f"FN={eval_l1['fn']}  "
            f"TN={eval_l1['tn']}"
        )

        print("\n--- 三分类 ---")
        print(
            f"三分类精确匹配准确率: "
            f"{eval_l1['three_class_accuracy']} "
            f"({eval_l1['exact_match']}/{eval_l1['total_labeled']})"
        )

        print("\n--- 各一级标签指标 ---")
        for label, stats in eval_l1["per_label_metrics"].items():
            print(f"[{label}]")
            print(f"  Precision: {stats['precision']}")
            print(f"  Recall   : {stats['recall']}")
            print(f"  F1       : {stats['f1']}")
            print(f"  Support  : {stats['support']}")
            print(f"  TP={stats['tp']}  FP={stats['fp']}  FN={stats['fn']}")

        print("\n--- 一级标签分布 ---")
        print(f"GT分布:   {eval_l1['gt_distribution']}")
        print(f"预测分布: {eval_l1['pred_distribution']}")

    if eval_l2:
        print("\n" + "=" * 50)
        print("===== 二级分类效果指标 =====")
        print("=" * 50)
        print(f"有二级GT的样本数: {eval_l2['total_with_l2_gt']}")
        print(f"二级精确匹配准确率: {eval_l2['l2_accuracy']} ({eval_l2['l2_exact_match']}/{eval_l2['total_with_l2_gt']})")

        print("\n--- 各二级标签指标 ---")
        for label, stats in eval_l2["per_label_metrics"].items():
            print(f"[{label}]")
            print(f"  Precision: {stats['precision']}")
            print(f"  Recall   : {stats['recall']}")
            print(f"  F1       : {stats['f1']}")
            print(f"  Support  : {stats['support']}")
            print(f"  TP={stats['tp']}  FP={stats['fp']}  FN={stats['fn']}")

        print("\n--- 二级标签分布 ---")
        print(f"GT分布:   {eval_l2['gt_distribution']}")
        print(f"预测分布: {eval_l2['pred_distribution']}")

    if not eval_l1 and not eval_l2:
        print("\n未发现人工标注字段，跳过评估。")

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)

    print(f"\n结果已保存至：{out_path}")


if __name__ == "__main__":
    main()
