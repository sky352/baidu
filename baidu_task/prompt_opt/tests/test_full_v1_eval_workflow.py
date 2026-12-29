import json
from pathlib import Path

from agent_loop.full_v1_eval_workflow import (
    BinaryMetricsAccumulator,
    apply_population_adjustment,
    build_dataset_manifest,
    completed_shard,
    compare_prompt_predictions,
    parse_label_only_prediction,
    parse_prompt_specs,
    prediction_paths,
    read_source_shard,
    write_prompt_manifest,
)
from task_config import load_prompt_task


def write_jsonl(path: Path, rows):
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def test_binary_metrics_include_natural_distribution_diagnostics():
    metrics = BinaryMetricsAccumulator(["0", "1"], ["1"])
    for gold, pred in [("1", "1"), ("1", "0"), ("0", "1"), ("0", "0"), ("0", "0")]:
        metrics.update(gold, pred)
    result = metrics.finalize()
    assert (result["tp"], result["fp"], result["fn"], result["tn"]) == (1, 1, 1, 2)
    assert result["binary_precision"] == 0.5
    assert result["binary_recall"] == 0.5
    assert result["prevalence"] == 0.4
    assert result["false_positive_rate"] == 0.33333333
    assert result["precision_lift_over_prevalence"] == 1.25


def test_population_adjustment_counts_filtered_rows_as_default_negative():
    observable = {"total": 5, "tp": 1, "fp": 1, "fn": 1, "tn": 2}
    adjustment = {"default_negative_excluded": {"0": 10, "1": 2}}
    result = apply_population_adjustment(observable, adjustment)
    assert result is not None
    assert result["total"] == 17
    assert (result["tp"], result["fp"], result["fn"], result["tn"]) == (1, 1, 3, 12)
    assert result["binary_recall"] == 0.25


def test_dataset_manifest_indexes_source_without_copying(tmp_path):
    task_config = Path("configs/finance_stock_human_review_task.json").resolve()
    task = load_prompt_task(str(task_config))
    source = tmp_path / "input.jsonl"
    rows = [
        {"messages": [{"role": "user", "content": "搜索行为：\nquery-%d" % i}, {"role": "assistant", "content": str(i % 2)}]}
        for i in range(5)
    ]
    write_jsonl(source, rows)
    manifest = build_dataset_manifest(
        source, task_config, task, tmp_path / "manifest.json", shard_size=2
    )
    assert manifest["source_rows"] == 5
    assert manifest["query_observable_rows"] == 5
    assert manifest["shard_count"] == 3
    middle = read_source_shard(source, manifest["shards"][1], task)
    assert [row["row_id"] for row in middle] == [2, 3]
    assert [row["query"] for row in middle] == ["query-2", "query-3"]


def test_paired_comparison_counts_fixed_and_new_errors(tmp_path):
    dataset = {
        "shard_count": 1,
        "shards": [{"shard_id": 0, "row_count": 4, "sha256": "data"}],
    }
    baseline_dir = tmp_path / "baseline"
    candidate_dir = tmp_path / "candidate"
    base_manifest = {"rules_sha256": "base", "evaluation_sha256": "base-eval"}
    cand_manifest = {
        "rules_sha256": "candidate",
        "evaluation_sha256": "candidate-eval",
    }
    base_rows = [
        {"row_id": 0, "gold_l1": "0", "prediction_l1": "1"},
        {"row_id": 1, "gold_l1": "0", "prediction_l1": "0"},
        {"row_id": 2, "gold_l1": "1", "prediction_l1": "0"},
        {"row_id": 3, "gold_l1": "1", "prediction_l1": "1"},
    ]
    cand_rows = [
        {"row_id": 0, "gold_l1": "0", "prediction_l1": "0"},
        {"row_id": 1, "gold_l1": "0", "prediction_l1": "1"},
        {"row_id": 2, "gold_l1": "1", "prediction_l1": "1"},
        {"row_id": 3, "gold_l1": "1", "prediction_l1": "0"},
    ]
    for directory, manifest, rows in [
        (baseline_dir, base_manifest, base_rows),
        (candidate_dir, cand_manifest, cand_rows),
    ]:
        prediction_path, summary_path = prediction_paths(directory, 0)
        prediction_path.parent.mkdir(parents=True)
        write_jsonl(prediction_path, rows)
        summary_path.write_text(
            json.dumps(
                {
                    "status": "complete",
                    "row_count": 4,
                    "rules_sha256": manifest["rules_sha256"],
                    "evaluation_sha256": manifest["evaluation_sha256"],
                    "source_shard_sha256": "data",
                }
            ),
            encoding="utf-8",
        )
    result = compare_prompt_predictions(
        baseline_dir,
        candidate_dir,
        base_manifest,
        cand_manifest,
        dataset,
        ["1"],
    )
    assert result["status"] == "complete"
    assert result["business_changes"] == {
        "fn_fixed": 1,
        "fp_fixed": 1,
        "new_fn": 1,
        "new_fp": 1,
    }


def test_parse_prompt_specs(tmp_path):
    rules = tmp_path / "rules.txt"
    rules.write_text("rule", encoding="utf-8")
    assert parse_prompt_specs(["baseline=%s" % rules]) == [
        ("baseline", rules.resolve())
    ]


def test_label_only_parser_accepts_json_and_minor_formatting_noise():
    task = load_prompt_task("configs/finance_stock_human_review_task.json")
    assert parse_label_only_prediction('{"label":1}', task) == ("1", "")
    assert parse_label_only_prediction('result: label=0 because ...', task) == (
        "0",
        "",
    )
    assert parse_label_only_prediction('{"label":1', task) == ("1", "")


def test_decode_protocol_invalidates_completed_shard(tmp_path):
    rules = tmp_path / "rules.txt"
    rules.write_text("same rules", encoding="utf-8")
    prompt_dir = tmp_path / "prompt"
    old = write_prompt_manifest(
        prompt_dir, "baseline", rules, "same rules", "label_only_json_v1_max16"
    )
    prediction_path, summary_path = prediction_paths(prompt_dir, 0)
    prediction_path.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(prediction_path, [{"row_id": 0}])
    summary_path.write_text(
        json.dumps(
            {
                "status": "complete",
                "row_count": 1,
                "source_shard_sha256": "source",
                "evaluation_sha256": old["evaluation_sha256"],
            }
        ),
        encoding="utf-8",
    )
    shard = {"shard_id": 0, "row_count": 1, "sha256": "source"}
    assert completed_shard(prompt_dir, shard, old["evaluation_sha256"])

    new = write_prompt_manifest(
        prompt_dir, "baseline", rules, "same rules", "label_only_json_v1_max8"
    )
    assert new["evaluation_sha256"] != old["evaluation_sha256"]
    assert not completed_shard(prompt_dir, shard, new["evaluation_sha256"])
