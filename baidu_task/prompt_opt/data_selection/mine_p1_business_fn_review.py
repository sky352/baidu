#!/usr/bin/env python3
"""Mine diverse business-label false-negative candidates from P1 for review.

The workflow deliberately keeps the V1 evaluation set out of candidate mining.
Candidates are P1 users with business label=1 for which the current baseline
predicts 0.  They are review candidates, not automatically relabelled samples.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

try:
    from .finance_p1_common import (
        extract_top_items,
        make_sample,
        sample_label,
        sample_query,
        stable_hash,
        write_jsonl,
    )
except ImportError:
    from finance_p1_common import (
        extract_top_items,
        make_sample,
        sample_label,
        sample_query,
        stable_hash,
        write_jsonl,
    )


Record = Dict[str, Any]


def read_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_jsonl(path: Path) -> List[Record]:
    rows: List[Record] = []
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_no} is not a JSON object")
            rows.append(value)
    return rows


def sorted_parquet_paths(raw_dir: Path) -> List[Path]:
    def key(path: Path) -> tuple[int, str]:
        match = re.search(r"(\d+)", path.stem)
        return (int(match.group(1)) if match else 10**12, path.name)

    return sorted(raw_dir.glob("*.parquet"), key=key)


def build_positive_pool(args: argparse.Namespace) -> None:
    """Extract only business-positive P1 users, avoiding a huge full master file."""
    try:
        import pyarrow as pa
        import pyarrow.compute as pc
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("build-pool requires pyarrow (use the vLLM environment)") from exc
    try:
        from .build_finance_p1_master import behavior_metadata
    except ImportError:
        from build_finance_p1_master import behavior_metadata

    raw_labels = read_json(Path(args.label_map))
    positive_ids = {str(key) for key, value in raw_labels.items() if int(value) == 1}
    if not positive_ids:
        raise ValueError("label map has no positive business labels")

    seen_mobiles = set()
    rows: List[Record] = []
    stats: Counter[str] = Counter()
    for parquet_path in sorted_parquet_paths(Path(args.raw_dir)):
        parquet = pq.ParquetFile(parquet_path)
        for batch in parquet.iter_batches(
            batch_size=args.batch_rows,
            columns=["mobile_md5", "search"],
        ):
            stats["raw_rows"] += batch.num_rows
            values = pa.array(list(positive_ids), type=batch.column(0).type)
            matched = batch.filter(pc.is_in(batch.column(0), value_set=values))
            for mobile, search in zip(
                matched.column(0).to_pylist(), matched.column(1).to_pylist()
            ):
                mobile_key = str(mobile or "")
                stats["positive_label_matched_rows"] += 1
                if not mobile_key or mobile_key in seen_mobiles:
                    stats["duplicate_mobile_rows"] += 1
                    continue
                seen_mobiles.add(mobile_key)
                items = extract_top_items(
                    search, top_days=args.top_days, top_n=args.top_n
                )
                if not items:
                    stats["empty_after_security_sequence_filter"] += 1
                    continue
                meta = behavior_metadata(items)
                meta.update(
                    {
                        "source_file": parquet_path.name,
                        "data_source": "p1_business_label_positive_pool",
                        "source_business_label": 1,
                        "top_days": args.top_days,
                        "top_n": args.top_n,
                    }
                )
                rows.append(make_sample(mobile_key, 1, items, meta))
                stats["eligible_positive_rows"] += 1
        print(
            "[fn-pool] %s eligible=%d" % (parquet_path.name, stats["eligible_positive_rows"]),
            flush=True,
        )

    rows.sort(key=lambda row: stable_hash(str((row.get("meta") or {}).get("mobile_md5", ""))))
    out_path = Path(args.output)
    write_jsonl(out_path, rows)
    write_json(
        out_path.with_name("p1_positive_pool_manifest.json"),
        {
            "purpose": "candidate source for baseline false-negative review",
            "label_map": str(Path(args.label_map).resolve()),
            "raw_dir": str(Path(args.raw_dir).resolve()),
            "top_days": args.top_days,
            "top_n": args.top_n,
            "positive_label_map_count": len(positive_ids),
            "output": str(out_path.resolve()),
            "stats": dict(stats),
        },
    )


def read_predictions(prediction_dir: Path) -> Dict[int, Record]:
    paths = sorted(prediction_dir.glob("shard_*.jsonl"))
    if not paths:
        paths = sorted(prediction_dir.glob("**/shard_*.jsonl"))
    if not paths:
        raise FileNotFoundError("no shard_*.jsonl predictions under %s" % prediction_dir)
    output: Dict[int, Record] = {}
    for path in paths:
        for row in read_jsonl(path):
            row_id = int(row.get("row_id", -1))
            if row_id < 0 or row_id in output:
                raise ValueError("invalid or duplicate prediction row_id=%s" % row_id)
            output[row_id] = row
    return output


def count_bin(value: int) -> str:
    if value <= 3:
        return "q01_03"
    if value <= 7:
        return "q04_07"
    if value <= 12:
        return "q08_12"
    return "q13_plus"


def day_bin(value: int) -> str:
    if value <= 1:
        return "days01"
    if value <= 3:
        return "days02_03"
    return "days04_plus"


def stratum(row: Record) -> str:
    meta = row.get("meta") or {}
    return "|".join(
        [
            str(meta.get("behavior_class", "unknown")),
            count_bin(int(meta.get("query_count", 0))),
            day_bin(int(meta.get("active_days", 0))),
        ]
    )


def choose_diverse(rows: Sequence[Record], target: int, seed: int) -> List[Record]:
    """Round-robin across behavior/length/time strata before taking extra rows."""
    by_stratum: Dict[str, deque[Record]] = defaultdict(deque)
    for row in rows:
        by_stratum[stratum(row)].append(row)
    for name, values in by_stratum.items():
        ordered = sorted(
            values,
            key=lambda row: stable_hash(
                "%s\t%s" % (name, (row.get("meta") or {}).get("sequence_hash", "")), seed
            ),
        )
        by_stratum[name] = deque(ordered)

    selected: List[Record] = []
    names = sorted(by_stratum)
    while len(selected) < target:
        progressed = False
        for name in names:
            if not by_stratum[name]:
                continue
            selected.append(by_stratum[name].popleft())
            progressed = True
            if len(selected) == target:
                break
        if not progressed:
            break
    return selected


def annotator_sequence(row: Record) -> str:
    queries = []
    for line in sample_query(row).splitlines():
        match = re.search(r"近7天同词\d+次：(.*)$", line.strip())
        queries.append((match.group(1) if match else line).strip())
    width = max(2, len(str(len(queries))))
    return "\n".join(
        "%0*d. %s" % (width, index, query)
        for index, query in enumerate(queries, start=1)
    )


def export_selected(rows: Sequence[Record], out_dir: Path, seed: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    ordered = sorted(
        rows,
        key=lambda row: stable_hash(
            str((row.get("meta") or {}).get("sequence_hash", "")), seed + 991
        ),
    )
    csv_path = out_dir / "annotator_fn_review_400.csv"
    audit_path = out_dir / "selection_audit_fn_400.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle, audit_path.open(
        "w", encoding="utf-8-sig", newline=""
    ) as audit_handle:
        fields = [
            "样本编号", "样本类型", "Query数量", "Query序列（按时间从早到晚）",
            "原始业务标签", "baseline模型预测", "baseline原始输出",
            "Query是否支持业务正类（0/1）", "人工最终标签（0/1）",
            "人工置信度（高/中/低）", "人工备注",
        ]
        audit_fields = [
            "review_id", "business_label", "baseline_prediction", "baseline_raw_output",
            "behavior_stratum", "behavior_class", "query_count", "active_days",
            "repeat_ratio", "observation_span_hours", "mobile_md5", "sequence_hash",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        audit_writer = csv.DictWriter(audit_handle, fieldnames=audit_fields)
        writer.writeheader()
        audit_writer.writeheader()
        for index, row in enumerate(ordered, start=1):
            meta = row.get("meta") or {}
            mining = meta.get("fn_mining") or {}
            review_id = "BFN-%04d" % index
            writer.writerow(
                {
                    "样本编号": review_id,
                    "样本类型": "baseline漏判业务正例待确认",
                    "Query数量": meta.get("query_count", ""),
                    "Query序列（按时间从早到晚）": annotator_sequence(row),
                    "原始业务标签": 1,
                    "baseline模型预测": mining.get("baseline_prediction", ""),
                    "baseline原始输出": mining.get("baseline_raw_output", ""),
                    "Query是否支持业务正类（0/1）": "",
                    "人工最终标签（0/1）": "",
                    "人工置信度（高/中/低）": "",
                    "人工备注": "",
                }
            )
            audit_writer.writerow(
                {
                    "review_id": review_id,
                    "business_label": 1,
                    "baseline_prediction": mining.get("baseline_prediction", ""),
                    "baseline_raw_output": mining.get("baseline_raw_output", ""),
                    "behavior_stratum": stratum(row),
                    "behavior_class": meta.get("behavior_class", ""),
                    "query_count": meta.get("query_count", ""),
                    "active_days": meta.get("active_days", ""),
                    "repeat_ratio": meta.get("repeat_ratio", ""),
                    "observation_span_hours": meta.get("observation_span_hours", ""),
                    "mobile_md5": meta.get("mobile_md5", ""),
                    "sequence_hash": meta.get("sequence_hash", ""),
                }
            )
    write_jsonl(out_dir / "selected_fn_review_400.jsonl", ordered)
    (out_dir / "ANNOTATION_GUIDE.md").write_text(
        "# Baseline 漏判业务正例复核\n\n"
        "每条候选均满足：P1 原始业务标签为 1，且当前 baseline 模型预测为 0。\n\n"
        "请只依据 Query 序列填写：\n\n"
        "- `Query是否支持业务正类（0/1）`：序列是否足以支撑业务正类；\n"
        "- `人工最终标签（0/1）`：用于后续 Prompt 反馈的标签；\n"
        "- `人工置信度`：高、中或低；\n"
        "- `人工备注`：简短记录正类依据，或说明业务标签可能依赖 Query 以外信号。\n\n"
        "不要因为原始业务标签是 1 而强行判正；若 Query 本身无法支持，请如实填 0。\n",
        encoding="utf-8",
    )


def select_false_negatives(args: argparse.Namespace) -> None:
    candidates = read_jsonl(Path(args.candidates))
    predictions = read_predictions(Path(args.prediction_dir))
    if len(predictions) != len(candidates):
        raise ValueError(
            "prediction count %d does not match candidate count %d"
            % (len(predictions), len(candidates))
        )
    # Reviewers only see the normalized query sequence.  Deduplicate on that
    # representation too, so two timing variants do not consume two slots.
    seen_sequence_hashes = set()
    seen_review_sequences = set()
    false_negatives: List[Record] = []
    counts: Counter[str] = Counter()
    for row_id, row in enumerate(candidates):
        prediction = predictions[row_id]
        pred = str(prediction.get("prediction_l1", "")).strip()
        counts["prediction_" + (pred or "invalid")] += 1
        if sample_label(row) != 1 or pred != "0":
            continue
        meta = dict(row.get("meta") or {})
        sequence_hash = str(meta.get("sequence_hash", ""))
        review_sequence = annotator_sequence(row)
        if not sequence_hash or sequence_hash in seen_sequence_hashes:
            counts["duplicate_sequence_hash_removed"] += 1
            continue
        if review_sequence in seen_review_sequences:
            counts["duplicate_visible_query_sequence_removed"] += 1
            continue
        seen_sequence_hashes.add(sequence_hash)
        seen_review_sequences.add(review_sequence)
        item = dict(row)
        meta["fn_mining"] = {
            "baseline_prediction": 0,
            "baseline_raw_output": str(prediction.get("raw_output", "")),
            "source_row_id": row_id,
        }
        item["meta"] = meta
        false_negatives.append(item)
        counts["eligible_business_fn"] += 1

    selected = choose_diverse(false_negatives, args.target, args.seed)
    if len(selected) < args.target:
        raise ValueError(
            "only %d unique baseline false-negative candidates; need %d"
            % (len(selected), args.target)
        )
    out_dir = Path(args.out_dir)
    export_selected(selected, out_dir, args.seed)
    write_json(
        out_dir / "selection_manifest.json",
        {
            "purpose": "P1 business-label FN candidates for human query-observability review",
            "selection_definition": "source_business_label=1 AND baseline_prediction=0",
            "v1_usage": "none; V1 rows or labels are not read",
            "candidate_input": str(Path(args.candidates).resolve()),
            "prediction_dir": str(Path(args.prediction_dir).resolve()),
            "target": args.target,
            "seed": args.seed,
            "counts": dict(counts),
            "stratum_counts": dict(Counter(stratum(row) for row in selected)),
            "outputs": {
                "annotator_csv": str((out_dir / "annotator_fn_review_400.csv").resolve()),
                "audit_csv": str((out_dir / "selection_audit_fn_400.csv").resolve()),
                "selected_jsonl": str((out_dir / "selected_fn_review_400.jsonl").resolve()),
            },
        },
    )
    print(json.dumps({"selected": len(selected), "counts": dict(counts)}, ensure_ascii=False), flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    build = subparsers.add_parser("build-pool")
    build.add_argument("--raw-dir", required=True)
    build.add_argument("--label-map", required=True)
    build.add_argument("--output", required=True)
    build.add_argument("--top-days", type=int, default=7)
    build.add_argument("--top-n", type=int, default=15)
    build.add_argument("--batch-rows", type=int, default=8192)
    select = subparsers.add_parser("select")
    select.add_argument("--candidates", required=True)
    select.add_argument("--prediction-dir", required=True)
    select.add_argument("--out-dir", required=True)
    select.add_argument("--target", type=int, default=400)
    select.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.command == "build-pool":
        build_positive_pool(args)
    else:
        if args.target < 1:
            raise ValueError("target must be positive")
        select_false_negatives(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
