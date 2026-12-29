#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Paper Assistant 意图/路由评测脚本

支持两种模式：
1. run   : 调用当前项目的 IntentionAgent 生成预测并直接计算指标
2. score : 对已有预测文件进行打分
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

VALID_INTENTS = [
    "paper_search",
    "paper_qa",
    "paper_implementation",
    "paper_summary",
    "paper_download",
    "citation_export",
    "library_manager",
]


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, 1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no} 不是合法 JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_no} 必须是 JSON object")
            rows.append(row)
    return rows


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def clamp_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def safe_role(value: Any) -> str:
    role = str(value or "").strip().lower()
    return role if role in {"system", "user", "assistant"} else "user"


def unique_preserve_order(items: Sequence[str]) -> List[str]:
    seen = set()
    output: List[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            output.append(item)
    return output


def normalize_schedule(schedule: Any) -> Tuple[Tuple[int, str, Tuple[str, ...]], ...]:
    normalized: List[Tuple[int, str, Tuple[str, ...]]] = []
    if not isinstance(schedule, list):
        return tuple()

    for item in schedule:
        if not isinstance(item, dict):
            continue
        agent_name = str(item.get("agent_name", "")).strip()
        if not agent_name:
            continue
        priority = item.get("priority", 1)
        try:
            priority = int(priority)
        except (TypeError, ValueError):
            priority = 1
        depends_on = item.get("depends_on", [])
        if not isinstance(depends_on, list):
            depends_on = []
        dep_tuple = tuple(sorted({str(dep).strip() for dep in depends_on if str(dep).strip()}))
        normalized.append((priority, agent_name, dep_tuple))

    return tuple(sorted(normalized, key=lambda x: (x[0], x[1], x[2])))


def normalize_gold_sample(sample: Dict[str, Any]) -> Dict[str, Any]:
    sample_id = str(sample.get("id", "")).strip()
    query = str(sample.get("query", "")).strip()
    if not sample_id:
        raise ValueError("评测样本缺少 id")
    if not query:
        raise ValueError(f"评测样本 {sample_id} 缺少 query")

    history = sample.get("history", [])
    if not isinstance(history, list):
        history = []

    gold_intents = sample.get("gold_intents", [])
    if not isinstance(gold_intents, list):
        raise ValueError(f"评测样本 {sample_id} 的 gold_intents 必须是数组")
    gold_intents = unique_preserve_order([str(label).strip() for label in gold_intents if str(label).strip()])

    primary = str(sample.get("gold_primary_intent", "")).strip()
    if not primary:
        raise ValueError(f"评测样本 {sample_id} 缺少 gold_primary_intent")
    if not gold_intents:
        raise ValueError(f"评测样本 {sample_id} 缺少 gold_intents")

    return {
        "id": sample_id,
        "split": str(sample.get("split", "") or "").strip() or "unknown",
        "scenario_group": str(sample.get("scenario_group", "") or "").strip() or "unknown",
        "difficulty": str(sample.get("difficulty", "") or "").strip() or "unknown",
        "query": query,
        "history": history,
        "system_memory": str(sample.get("system_memory", "")),
        "gold_primary_intent": primary,
        "gold_intents": tuple(sorted(gold_intents)),
        "gold_agent_schedule": normalize_schedule(sample.get("gold_agent_schedule", [])),
        "gold_should_clarify": bool(sample.get("gold_should_clarify", False)),
        "notes": str(sample.get("notes", "")),
    }


def extract_prediction_payload(row: Dict[str, Any]) -> Dict[str, Any]:
    if isinstance(row.get("raw_prediction"), dict):
        return row["raw_prediction"]
    if isinstance(row.get("prediction"), dict):
        return row["prediction"]
    return row


def extract_prediction_view(prediction: Dict[str, Any], intent_threshold: float) -> Dict[str, Any]:
    raw_intents = prediction.get("intents", [])
    if not isinstance(raw_intents, list):
        raw_intents = []

    ranked: List[Tuple[str, float]] = []
    for item in raw_intents:
        if not isinstance(item, dict):
            continue
        label = str(item.get("type", "")).strip()
        if not label:
            continue
        confidence = clamp_float(item.get("confidence"), 0.0)
        ranked.append((label, confidence))

    primary_intent = ""
    if ranked:
        primary_intent = max(ranked, key=lambda x: x[1])[0]

    pred_intents = tuple(
        sorted(unique_preserve_order([label for label, confidence in ranked if confidence >= intent_threshold]))
    )
    clarification = prediction.get("clarification", {})

    return {
        "primary_intent": primary_intent,
        "intents": pred_intents,
        "agent_schedule": normalize_schedule(prediction.get("agent_schedule", [])),
        "clarification_required": bool(isinstance(clarification, dict) and clarification.get("required")),
    }


def precision_recall_f1(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
    precision = tp / (tp + fp) if tp + fp > 0 else 0.0
    recall = tp / (tp + fn) if tp + fn > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    return precision, recall, f1


def aggregate_metrics(
    evaluated_rows: List[Dict[str, Any]],
    *,
    include_per_label: bool = False,
    include_mismatches: bool = False,
) -> Dict[str, Any]:
    total = len(evaluated_rows)
    primary_correct = 0
    intent_set_exact_correct = 0
    schedule_exact_correct = 0
    clarify_correct = 0

    micro_tp = 0
    micro_fp = 0
    micro_fn = 0

    per_label = {
        label: {"tp": 0, "fp": 0, "fn": 0, "support": 0}
        for label in VALID_INTENTS
    }

    avg_gold_intents = 0
    avg_pred_intents = 0
    clarification_count = 0
    mismatches: List[Dict[str, Any]] = []

    for row in evaluated_rows:
        gold_intents = set(row["gold_intents"])
        pred_intents = set(row["pred_intents"])

        avg_gold_intents += len(gold_intents)
        avg_pred_intents += len(pred_intents)
        if row["pred_should_clarify"]:
            clarification_count += 1

        if row["primary_correct"]:
            primary_correct += 1
        if row["intent_set_exact"]:
            intent_set_exact_correct += 1
        if row["schedule_exact"]:
            schedule_exact_correct += 1
        if row["clarify_correct"]:
            clarify_correct += 1

        tp = len(pred_intents & gold_intents)
        fp = len(pred_intents - gold_intents)
        fn = len(gold_intents - pred_intents)
        micro_tp += tp
        micro_fp += fp
        micro_fn += fn

        if include_per_label:
            for label in VALID_INTENTS:
                gold_has = label in gold_intents
                pred_has = label in pred_intents
                if gold_has:
                    per_label[label]["support"] += 1
                if gold_has and pred_has:
                    per_label[label]["tp"] += 1
                elif pred_has and not gold_has:
                    per_label[label]["fp"] += 1
                elif gold_has and not pred_has:
                    per_label[label]["fn"] += 1

        if include_mismatches and not (
            row["primary_correct"] and row["intent_set_exact"] and row["schedule_exact"] and row["clarify_correct"]
        ):
            mismatches.append(
                {
                    "id": row["id"],
                    "query": row["query"],
                    "split": row["split"],
                    "scenario_group": row["scenario_group"],
                    "difficulty": row["difficulty"],
                    "gold_primary_intent": row["gold_primary_intent"],
                    "pred_primary_intent": row["pred_primary_intent"],
                    "gold_intents": list(row["gold_intents"]),
                    "pred_intents": list(row["pred_intents"]),
                    "gold_agent_schedule": list(row["gold_agent_schedule"]),
                    "pred_agent_schedule": list(row["pred_agent_schedule"]),
                    "gold_should_clarify": row["gold_should_clarify"],
                    "pred_should_clarify": row["pred_should_clarify"],
                    "notes": row["notes"],
                }
            )

    micro_precision, micro_recall, micro_f1 = precision_recall_f1(micro_tp, micro_fp, micro_fn)

    macro_precision_sum = 0.0
    macro_recall_sum = 0.0
    macro_f1_sum = 0.0
    per_label_report = []
    active_labels = 0
    for label, stats in per_label.items():
        precision, recall, f1 = precision_recall_f1(stats["tp"], stats["fp"], stats["fn"])
        is_active = stats["support"] > 0 or stats["fp"] > 0 or stats["fn"] > 0
        if is_active:
            macro_precision_sum += precision
            macro_recall_sum += recall
            macro_f1_sum += f1
            active_labels += 1
        if include_per_label:
            per_label_report.append(
                {
                    "label": label,
                    "support": stats["support"],
                    "precision": round(precision, 4),
                    "recall": round(recall, 4),
                    "f1": round(f1, 4),
                }
            )

    label_count = active_labels or 1
    report = {
        "total_samples": total,
        "primary_intent_accuracy": round(primary_correct / total, 4) if total else 0.0,
        "intent_set_exact_match": round(intent_set_exact_correct / total, 4) if total else 0.0,
        "schedule_exact_match": round(schedule_exact_correct / total, 4) if total else 0.0,
        "clarification_accuracy": round(clarify_correct / total, 4) if total else 0.0,
        "micro_precision": round(micro_precision, 4),
        "micro_recall": round(micro_recall, 4),
        "micro_f1": round(micro_f1, 4),
        "macro_precision": round(macro_precision_sum / label_count, 4),
        "macro_recall": round(macro_recall_sum / label_count, 4),
        "macro_f1": round(macro_f1_sum / label_count, 4),
        "avg_gold_intents_per_sample": round(avg_gold_intents / total, 4) if total else 0.0,
        "avg_pred_intents_per_sample": round(avg_pred_intents / total, 4) if total else 0.0,
        "clarification_count": clarification_count,
        "clarification_rate": round(clarification_count / total, 4) if total else 0.0,
    }
    if include_per_label:
        report["per_label"] = per_label_report
    if include_mismatches:
        report["mismatch_count"] = len(mismatches)
        report["mismatches"] = mismatches
    return report


def build_group_reports(
    evaluated_rows: List[Dict[str, Any]],
    key: str,
) -> List[Dict[str, Any]]:
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for row in evaluated_rows:
        group_name = str(row.get(key, "") or "").strip() or "unknown"
        groups.setdefault(group_name, []).append(row)

    if not groups or (len(groups) == 1 and "unknown" in groups):
        return []

    reports: List[Dict[str, Any]] = []
    for group_name in sorted(groups):
        item = aggregate_metrics(groups[group_name], include_per_label=False, include_mismatches=False)
        item["name"] = group_name
        reports.append(item)
    return reports


def build_metrics(
    gold_rows: List[Dict[str, Any]],
    prediction_rows: List[Dict[str, Any]],
    intent_threshold: float,
) -> Dict[str, Any]:
    gold_map = {}
    for row in gold_rows:
        normalized = normalize_gold_sample(row)
        gold_map[normalized["id"]] = normalized

    prediction_map = {}
    for row in prediction_rows:
        row_id = str(row.get("id", "")).strip()
        if not row_id:
            continue
        prediction_map[row_id] = row

    missing = [sample_id for sample_id in gold_map if sample_id not in prediction_map]
    if missing:
        missing_display = ", ".join(missing[:10])
        raise ValueError(f"预测文件缺少样本: {missing_display}")

    evaluated_rows: List[Dict[str, Any]] = []

    for sample_id, gold in gold_map.items():
        payload = extract_prediction_payload(prediction_map[sample_id])
        pred = extract_prediction_view(payload, intent_threshold)

        pred_intents = tuple(sorted(set(pred["intents"])))
        evaluated_rows.append(
            {
                "id": sample_id,
                "split": gold["split"],
                "scenario_group": gold["scenario_group"],
                "difficulty": gold["difficulty"],
                "query": gold["query"],
                "notes": gold["notes"],
                "gold_primary_intent": gold["gold_primary_intent"],
                "pred_primary_intent": pred["primary_intent"],
                "gold_intents": gold["gold_intents"],
                "pred_intents": pred_intents,
                "gold_agent_schedule": gold["gold_agent_schedule"],
                "pred_agent_schedule": pred["agent_schedule"],
                "gold_should_clarify": gold["gold_should_clarify"],
                "pred_should_clarify": pred["clarification_required"],
                "primary_correct": pred["primary_intent"] == gold["gold_primary_intent"],
                "intent_set_exact": pred_intents == gold["gold_intents"],
                "schedule_exact": pred["agent_schedule"] == gold["gold_agent_schedule"],
                "clarify_correct": pred["clarification_required"] == gold["gold_should_clarify"],
            }
        )

    report = aggregate_metrics(evaluated_rows, include_per_label=True, include_mismatches=True)
    report["thresholds"] = {"intent_threshold": intent_threshold}
    report["by_split"] = build_group_reports(evaluated_rows, "split")
    report["by_scenario_group"] = build_group_reports(evaluated_rows, "scenario_group")
    report["by_difficulty"] = build_group_reports(evaluated_rows, "difficulty")
    return report


def print_group_report(title: str, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    print("")
    print(f"{title}:")
    for item in rows:
        print(
            f"  {item['name']:<28} "
            f"n={item['total_samples']:<3} "
            f"PIA={item['primary_intent_accuracy']:.4f} "
            f"EM={item['intent_set_exact_match']:.4f} "
            f"SEM={item['schedule_exact_match']:.4f} "
            f"CA={item['clarification_accuracy']:.4f} "
            f"MicroF1={item['micro_f1']:.4f}"
        )


def print_report(report: Dict[str, Any]) -> None:
    print("=== Paper Assistant Intent Evaluation ===")
    print(f"样本数: {report['total_samples']}")
    print(f"阈值: intent>={report['thresholds']['intent_threshold']:.2f}")
    print(f"Primary Intent Accuracy : {report['primary_intent_accuracy']:.4f}")
    print(f"Intent Set Exact Match  : {report['intent_set_exact_match']:.4f}")
    print(f"Schedule Exact Match    : {report['schedule_exact_match']:.4f}")
    print(f"Clarification Accuracy  : {report['clarification_accuracy']:.4f}")
    print(f"Micro P/R/F1            : {report['micro_precision']:.4f} / {report['micro_recall']:.4f} / {report['micro_f1']:.4f}")
    print(f"Macro P/R/F1            : {report['macro_precision']:.4f} / {report['macro_recall']:.4f} / {report['macro_f1']:.4f}")
    print(
        f"平均意图数 Gold/Pred      : "
        f"{report['avg_gold_intents_per_sample']:.2f} / {report['avg_pred_intents_per_sample']:.2f}"
    )
    print(f"Clarification Rate      : {report['clarification_rate']:.4f} ({report['clarification_count']})")
    print("")
    print("Per-label:")
    for item in report["per_label"]:
        print(
            f"  {item['label']:<20} support={item['support']:<3} "
            f"P={item['precision']:.4f} R={item['recall']:.4f} F1={item['f1']:.4f}"
        )
    print_group_report("By split", report.get("by_split", []))
    print_group_report("By scenario_group", report.get("by_scenario_group", []))
    print_group_report("By difficulty", report.get("by_difficulty", []))
    print("")
    print(f"错误样本数: {report['mismatch_count']}")


def save_report(path: Optional[Path], report: Dict[str, Any]) -> None:
    if not path:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)


async def run_live_predictions(
    dataset_rows: List[Dict[str, Any]],
    temperature: float,
    max_tokens: int,
) -> List[Dict[str, Any]]:
    from agentscope.message import Msg
    from agentscope.model import OpenAIChatModel

    from agents.intention_agent import IntentionAgent
    from config import LLM_CONFIG, SYSTEM_CONFIG
    from config_agentscope import init_agentscope

    init_agentscope()

    model = None
    if SYSTEM_CONFIG.get("enable_llm", True) and LLM_CONFIG.get("api_key"):
        model = OpenAIChatModel(
            model_name=LLM_CONFIG["model_name"],
            api_key=LLM_CONFIG["api_key"],
            client_kwargs={
                "base_url": LLM_CONFIG["base_url"],
                "timeout": float(SYSTEM_CONFIG.get("timeout", 60)),
            },
            generate_kwargs={
                "temperature": temperature,
                "max_tokens": max_tokens,
            },
        )
    agent = IntentionAgent(name="PaperIntentEvalAgent", model=model)

    outputs: List[Dict[str, Any]] = []
    for index, raw_sample in enumerate(dataset_rows, 1):
        sample = normalize_gold_sample(raw_sample)
        print(f"[{index}/{len(dataset_rows)}] evaluating {sample['id']} ...", file=sys.stderr)

        messages: List[Msg] = []
        if sample["system_memory"]:
            messages.append(Msg(name="system", content=sample["system_memory"], role="system"))

        for item in sample["history"]:
            if not isinstance(item, dict):
                continue
            content = str(item.get("content", ""))
            if not content:
                continue
            role = safe_role(item.get("role"))
            messages.append(Msg(name=role, content=content, role=role))

        messages.append(Msg(name="user", content=sample["query"], role="user"))
        response = await agent.reply(messages)

        try:
            raw_prediction = json.loads(response.content) if isinstance(response.content, str) else response.content
        except json.JSONDecodeError as exc:
            raise ValueError(f"{sample['id']} 的预测结果不是合法 JSON: {exc}") from exc

        outputs.append(
            {
                "id": sample["id"],
                "query": sample["query"],
                "raw_prediction": raw_prediction,
            }
        )

    return outputs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Paper Assistant 意图/路由评测脚本")
    subparsers = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--dataset", required=True, help="Gold dataset jsonl 路径")
    common.add_argument("--intent-threshold", type=float, default=0.5, help="多意图集合阈值，默认 0.5")
    common.add_argument("--report-out", help="评测报告 JSON 输出路径")

    run_parser = subparsers.add_parser("run", parents=[common], help="直接调用当前 IntentionAgent 评测")
    run_parser.add_argument("--predictions-out", help="预测结果 jsonl 输出路径")
    run_parser.add_argument("--temperature", type=float, default=0.0, help="评测时模型温度，默认 0.0")
    run_parser.add_argument("--max-tokens", type=int, default=4096, help="评测时模型 max_tokens")

    score_parser = subparsers.add_parser("score", parents=[common], help="对已有预测文件打分")
    score_parser.add_argument("--predictions-in", required=True, help="预测结果 jsonl 路径")

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    dataset_path = Path(args.dataset).resolve()
    dataset_rows = load_jsonl(dataset_path)

    if args.command == "run":
        predictions = asyncio.run(
            run_live_predictions(
                dataset_rows=dataset_rows,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
            )
        )
        if args.predictions_out:
            write_jsonl(Path(args.predictions_out).resolve(), predictions)
    else:
        predictions = load_jsonl(Path(args.predictions_in).resolve())

    report = build_metrics(
        gold_rows=dataset_rows,
        prediction_rows=predictions,
        intent_threshold=args.intent_threshold,
    )
    print_report(report)
    save_report(Path(args.report_out).resolve() if args.report_out else None, report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
