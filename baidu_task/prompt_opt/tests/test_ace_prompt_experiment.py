import json
import tempfile
import unittest
from pathlib import Path

from agent_loop.ace_prompt_experiment import (
    compare_outcomes,
    configure_selection_objective,
    feedback_manifest,
    infer_shared_source_context,
    map_reduce_reducer_payload,
    load_contrast_pairs,
    load_resume_artifacts,
    minimum_residual_quotas,
    pairs_for_prompt,
    pareto_frontier,
    proportional_quotas,
    select_contrast_pairs,
    select_labeled_examples,
    select_dual_split_badcases,
    select_stratified_badcase_batches,
    select_stratified_badcases,
    select_round_winner,
    selection_score,
    validate_rule_rewrite,
)

RULES = "根据完整搜索时序判断用户是否具有较高投顾或投教转化可能；普通股票研究不自动判为正类。"


class AcePromptExperimentTest(unittest.TestCase):
    def test_weighted_selection_score_includes_fp_penalty(self):
        metrics = {
            "total": 100,
            "binary_precision": 0.4,
            "binary_recall": 0.6,
            "binary_f1": 0.48,
            "fp": 10,
        }
        try:
            configure_selection_objective(0.7, 0.58)
            self.assertAlmostEqual(selection_score(metrics), 0.402)
        finally:
            configure_selection_objective(None, 0.0)

    def test_contrast_pair_loader_requires_target_labels(self):
        pair = {
            "pair_id": "a",
            "positive": {"input": "positive", "label": "1"},
            "negative": {"input": "negative", "label": "0"},
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pairs.jsonl"
            path.write_text(json.dumps(pair) + "\n", encoding="utf-8")
            self.assertEqual(load_contrast_pairs(str(path)), [pair])

    def test_free_rewrite_does_not_require_sections_or_headings(self):
        new_text = "先综合完整搜索轨迹的间隔、持续性和主题演进。只有整体显示外部支持或系统学习转化需求时判为正类。"
        candidate, operations, reason = validate_rule_rewrite(
            RULES,
            {"new_rules_text": new_text, "evidence_ids": ["a"], "rationale": "自由重写"},
        )
        self.assertEqual(reason, "ok")
        self.assertEqual(candidate, new_text)
        self.assertEqual(operations[0].action, "replace_all")
        self.assertEqual(operations[0].evidence_ids, ["a"])

    def test_free_rewrite_keeps_only_total_length_limit(self):
        candidate, operations, reason = validate_rule_rewrite(
            RULES,
            {"new_rules_text": "太短"},
        )
        self.assertEqual((candidate, operations, reason), ("", [], "rules_too_short"))
        candidate, operations, reason = validate_rule_rewrite(
            RULES,
            {"new_rules_text": RULES * 2},
        )
        self.assertEqual((candidate, operations, reason), ("", [], "rules_too_long"))

    def test_feedback_and_pareto(self):
        base = [{"query": "a", "gold_l1": "1", "prediction_l1": "0"},
                {"query": "b", "gold_l1": "0", "prediction_l1": "0"}]
        candidate = [{"query": "a", "gold_l1": "1", "prediction_l1": "1"},
                     {"query": "b", "gold_l1": "0", "prediction_l1": "1"}]
        self.assertEqual(compare_outcomes(base, candidate), (["a"], ["b"]))
        rows = [
            {"candidate_id": "a", "dev_metrics": {"binary_precision": 0.4, "binary_recall": 0.4, "binary_f1": 0.4}},
            {"candidate_id": "b", "dev_metrics": {"binary_precision": 0.5, "binary_recall": 0.5, "binary_f1": 0.5}},
            {"candidate_id": "c", "dev_metrics": {"binary_precision": 0.6, "binary_recall": 0.3, "binary_f1": 0.4}},
        ]
        self.assertEqual({x["candidate_id"] for x in pareto_frontier(rows)}, {"b", "c"})

    def test_reflector_feedback_mixes_source_and_dev_errors(self):
        source = [
            {"query": "source-fp", "gold": "0", "pred": "1", "type": "误判(负->正)"},
            {"query": "source-fn", "gold": "1", "pred": "0", "type": "漏判(正->负)"},
        ]
        dev = [
            {"query": "dev-fp", "gold": "0", "pred": "1", "type": "误判(负->正)"},
            {"query": "dev-fn", "gold": "1", "pred": "0", "type": "漏判(正->负)"},
        ]
        selected = select_dual_split_badcases(source, dev, limit=4)
        self.assertEqual(len(selected), 4)
        self.assertEqual(
            {row["feedback_split"] for row in selected},
            {"source/P1-opt", "dev/P1-validation"},
        )
        self.assertEqual(sum(row["feedback_split"] == "source/P1-opt" for row in selected), 2)

    def test_empirical_feedback_preserves_observed_error_mix(self):
        source = [
            {"query": f"source-fp-{index}", "type": "误判(负->正)"}
            for index in range(70)
        ] + [
            {"query": f"source-fn-{index}", "type": "漏判(正->负)"}
            for index in range(10)
        ]
        dev = [
            {"query": f"dev-fp-{index}", "type": "误判(负->正)"}
            for index in range(15)
        ] + [
            {"query": f"dev-fn-{index}", "type": "漏判(正->负)"}
            for index in range(5)
        ]
        selected = select_dual_split_badcases(
            source,
            dev,
            limit=20,
            sampling_mode="empirical",
        )
        self.assertEqual(len(selected), 20)
        self.assertEqual(sum(row["type"] == "误判(负->正)" for row in selected), 17)
        self.assertEqual(sum(row["feedback_split"] == "source/P1-opt" for row in selected), 16)

    def test_empirical_feedback_excludes_duplicate_l1_error_views(self):
        source = []
        for index in range(8):
            query = f"source-fp-{index}"
            source.extend([
                {"query": query, "type": "误判(负->正)"},
                {"query": query, "type": "L1错分"},
            ])
        for index in range(2):
            query = f"source-fn-{index}"
            source.extend([
                {"query": query, "type": "漏判(正->负)"},
                {"query": query, "type": "L1错分"},
            ])

        selected = select_dual_split_badcases(
            source,
            [],
            limit=5,
            sampling_mode="empirical",
        )

        self.assertEqual(len(selected), 5)
        self.assertEqual(len({row["query"] for row in selected}), 5)
        self.assertNotIn("L1错分", {row["type"] for row in selected})
        self.assertEqual(sum(row["type"] == "误判(负->正)" for row in selected), 4)

    def test_empirical_feedback_falls_back_when_binary_errors_are_absent(self):
        source = [
            {"query": "positive-internal", "type": "正类内部混淆"},
            {"query": "positive-internal", "type": "L1错分"},
            {"query": "l1-only", "type": "L1错分"},
        ]

        selected = select_dual_split_badcases(
            source,
            [],
            limit=3,
            sampling_mode="empirical",
        )

        self.assertEqual(len(selected), 2)
        self.assertEqual(len({row["query"] for row in selected}), 2)

    def test_empirical_feedback_deduplicates_queries_across_splits(self):
        source = [
            {"query": "shared", "type": "误判(负->正)"},
            {"query": "source-only", "type": "漏判(正->负)"},
        ]
        dev = [
            {"query": "shared", "type": "误判(负->正)"},
            {"query": "dev-only", "type": "漏判(正->负)"},
        ]

        selected = select_dual_split_badcases(
            source,
            dev,
            limit=4,
            sampling_mode="empirical",
        )

        self.assertEqual(len(selected), 3)
        self.assertEqual(len({row["query"] for row in selected}), 3)

    @staticmethod
    def _four_bucket_errors():
        source = [
            {"query": f"source-fp-{index}", "type": "误判(负->正)"}
            for index in range(70)
        ] + [
            {"query": f"source-fn-{index}", "type": "漏判(正->负)"}
            for index in range(10)
        ]
        dev = [
            {"query": f"dev-fp-{index}", "type": "误判(负->正)"}
            for index in range(15)
        ] + [
            {"query": f"dev-fn-{index}", "type": "漏判(正->负)"}
            for index in range(5)
        ]
        return source, dev

    def test_stratified_feedback_guarantees_every_nonempty_bucket(self):
        source, dev = self._four_bucket_errors()
        selected = select_stratified_badcases(
            source,
            dev,
            limit=20,
            minimum_per_bucket=2,
        )
        manifest = feedback_manifest([selected])
        self.assertEqual(len(selected), 20)
        self.assertEqual(len(manifest["bucket_counts"]), 4)
        self.assertTrue(all(count >= 2 for count in manifest["bucket_counts"].values()))

    def test_stratified_residual_budget_follows_empirical_counts(self):
        quotas = minimum_residual_quotas(
            {"source-fp": 70, "source-fn": 10, "dev-fp": 15, "dev-fn": 5},
            limit=20,
            minimum_per_bucket=2,
        )
        self.assertEqual(quotas, {
            "source-fp": 11,
            "source-fn": 3,
            "dev-fp": 4,
            "dev-fn": 2,
        })

    def test_map_batches_are_nonoverlapping_and_cover_all_available_rows(self):
        source, dev = self._four_bucket_errors()
        batches = select_stratified_badcase_batches(
            source,
            dev,
            batch_count=8,
            batch_size=24,
            minimum_per_bucket=2,
        )
        queries = [row["query"] for batch in batches for row in batch]
        self.assertEqual(len(queries), 100)
        self.assertEqual(len(set(queries)), 100)
        self.assertEqual([len(batch) for batch in batches[:4]], [24, 24, 24, 24])
        self.assertEqual(sum(len(batch) for batch in batches[4:]), 4)

    def test_map_batches_cover_192_unique_rows_when_available(self):
        source = [
            {"query": f"source-fp-{index}", "type": "误判(负->正)"}
            for index in range(300)
        ] + [
            {"query": f"source-fn-{index}", "type": "漏判(正->负)"}
            for index in range(80)
        ]
        dev = [
            {"query": f"dev-fp-{index}", "type": "误判(负->正)"}
            for index in range(150)
        ] + [
            {"query": f"dev-fn-{index}", "type": "漏判(正->负)"}
            for index in range(50)
        ]
        batches = select_stratified_badcase_batches(
            source,
            dev,
            batch_count=8,
            batch_size=24,
            offset=7,
            minimum_per_bucket=2,
        )
        queries = [row["query"] for batch in batches for row in batch]
        self.assertEqual([len(batch) for batch in batches], [24] * 8)
        self.assertEqual(len(set(queries)), 192)

    def test_reducer_payload_contains_every_local_reflection(self):
        local = [
            {"batch_index": index, "diagnosis": f"diagnosis-{index}"}
            for index in range(8)
        ]
        payload = map_reduce_reducer_payload(
            RULES,
            {"dev": {"binary_f1": 0.2}},
            local,
            [],
        )
        self.assertEqual(payload["local_reflections"], local)
        self.assertEqual(
            [row["batch_index"] for row in payload["local_reflections"]],
            list(range(8)),
        )

    def test_feedback_manifest_matches_exact_inputs(self):
        source, dev = self._four_bucket_errors()
        batches = select_stratified_badcase_batches(
            source,
            dev,
            batch_count=2,
            batch_size=12,
            minimum_per_bucket=2,
        )
        manifest = feedback_manifest(batches)
        self.assertEqual(manifest["batch_count"], 2)
        self.assertEqual(manifest["selected_count"], 24)
        self.assertEqual(manifest["unique_count"], 24)
        self.assertEqual(len(manifest["samples"]), 24)
        self.assertEqual({row["batch_index"] for row in manifest["samples"]}, {0, 1})

    def test_proportional_quotas_use_largest_remainder(self):
        self.assertEqual(proportional_quotas({"0": 920, "1": 184}, 12), {"0": 10, "1": 2})

    def test_shared_source_context_is_recovered_from_removed_prefix(self):
        rows = [
            {
                "messages": [
                    {"content": "共同任务说明。\n搜索行为：\n样本-%d" % index},
                    {"content": str(index % 2)},
                ]
            }
            for index in range(5)
        ]
        rows.append({"messages": [{"content": "其他说明。\n搜索行为：\n噪声"}, {"content": "0"}]})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "source.jsonl"
            path.write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                encoding="utf-8",
            )
            context, report = infer_shared_source_context(
                str(path),
                "messages.0.content",
                "搜索行为：",
                min_coverage=0.8,
            )
        self.assertEqual(context, "共同任务说明。")
        self.assertEqual(report["rows"], 6)
        self.assertEqual(report["rows_with_selected_prefix"], 5)
        self.assertEqual(report["coverage"], 0.833333)

    def test_initial_examples_are_label_balanced_without_semantic_selection(self):
        items = [
            {"query": f"negative-{index}", "gold_l1": "0"} for index in range(10)
        ] + [
            {"query": f"positive-{index}", "gold_l1": "1"} for index in range(4)
        ]
        selected = select_labeled_examples(items, per_label=3)
        self.assertEqual(len(selected), 6)
        self.assertEqual(sum(row["label"] == "0" for row in selected), 3)
        self.assertEqual(sum(row["label"] == "1" for row in selected), 3)

    def test_initial_examples_can_preserve_empirical_label_rate(self):
        items = [
            {"query": f"negative-{index}", "gold_l1": "0"} for index in range(10)
        ] + [
            {"query": f"positive-{index}", "gold_l1": "1"} for index in range(2)
        ]
        selected = select_labeled_examples(items, sampling_mode="empirical", limit=6)
        self.assertEqual(len(selected), 6)
        self.assertEqual(sum(row["label"] == "0" for row in selected), 5)
        self.assertEqual(sum(row["label"] == "1" for row in selected), 1)

    def test_paired_evidence_rotation_never_breaks_pairs(self):
        pairs = [
            {
                "pair_id": f"pair-{index}",
                "positive": {"input": f"positive-{index}", "label": "1"},
                "negative": {"input": f"negative-{index}", "label": "0"},
            }
            for index in range(5)
        ]
        selected = select_contrast_pairs(pairs, limit=3, offset=4)
        self.assertEqual([row["pair_id"] for row in selected], ["pair-4", "pair-0", "pair-1"])
        self.assertEqual(
            [(row["positive"]["input"], row["negative"]["input"]) for row in selected],
            [("positive-4", "negative-4"), ("positive-0", "negative-0"), ("positive-1", "negative-1")],
        )

    def test_prompt_pairs_keep_examples_but_drop_retrieval_metadata(self):
        pairs = [{
            "pair_id": "pair-1",
            "source": "bge",
            "cosine_similarity": 0.93,
            "positive": {"input": "positive", "label": "1"},
            "negative": {"input": "negative", "label": "0"},
        }]
        compact = pairs_for_prompt(pairs)
        self.assertEqual(compact[0]["pair_id"], "pair-1")
        self.assertEqual(compact[0]["positive"], pairs[0]["positive"])
        self.assertEqual(compact[0]["negative"], pairs[0]["negative"])
        self.assertNotIn("cosine_similarity", compact[0])
        self.assertNotIn("source", compact[0])

    def test_round_selection_keeps_parent_when_candidates_regress(self):
        parent = {
            "candidate_id": "parent",
            "dev_metrics": {"binary_precision": 0.14, "binary_recall": 0.51, "binary_f1": 0.22},
            "selection_score": 0.22,
        }
        regressed = {
            "candidate_id": "candidate",
            "dev_metrics": {"binary_precision": 0.13, "binary_recall": 0.40, "binary_f1": 0.20},
            "selection_score": 0.20,
        }
        winner, frontier, accepted = select_round_winner(parent, [regressed])
        self.assertIs(winner, parent)
        self.assertFalse(accepted)
        self.assertEqual([x["candidate_id"] for x in frontier], ["parent"])

    def test_round_selection_accepts_strict_candidate_improvement(self):
        parent = {
            "candidate_id": "parent",
            "dev_metrics": {"binary_precision": 0.14, "binary_recall": 0.51, "binary_f1": 0.22},
            "selection_score": 0.22,
        }
        improved = {
            "candidate_id": "candidate",
            "dev_metrics": {"binary_precision": 0.20, "binary_recall": 0.50, "binary_f1": 0.29},
            "selection_score": 0.29,
        }
        winner, frontier, accepted = select_round_winner(parent, [improved], min_score_gain=0.01)
        self.assertIs(winner, improved)
        self.assertTrue(accepted)
        self.assertEqual({x["candidate_id"] for x in frontier}, {"parent", "candidate"})

    def test_resume_replays_only_completed_rounds(self):
        metrics = {"binary_precision": 0.2, "binary_recall": 0.5, "binary_f1": 0.29}
        with tempfile.TemporaryDirectory() as directory:
            out_dir = Path(directory)
            (out_dir / "baseline_rules.txt").write_text("baseline\n", encoding="utf-8")
            (out_dir / "baseline_metrics.json").write_text(
                json.dumps({"opt_train": metrics, "dev": metrics}), encoding="utf-8"
            )
            (out_dir / "initial_rule_induction.json").write_text(
                json.dumps({"selected_candidate": "initial_candidate_01", "candidates": []}),
                encoding="utf-8",
            )
            round_dir = out_dir / "round_01"
            round_dir.mkdir()
            winner_rules = round_dir / "round_01_candidate_01_rules.txt"
            winner_rules.write_text("accepted rules\n", encoding="utf-8")
            candidate = {
                "candidate_id": "round_01_candidate_01",
                "parent_id": "baseline",
                "rules_path": str(winner_rules),
                "dev_metrics": metrics,
                "corrected_count": 2,
                "regressed_count": 1,
            }
            (round_dir / "round_01_candidate_01.json").write_text(
                json.dumps(candidate), encoding="utf-8"
            )
            (round_dir / "round_summary.json").write_text(
                json.dumps(
                    {
                        "round": 1,
                        "parent_id": "baseline",
                        "candidate_ids": ["round_01_candidate_01"],
                        "winner_id": "round_01_candidate_01",
                        "accepted": True,
                        "pareto_frontier": ["round_01_candidate_01"],
                    }
                ),
                encoding="utf-8",
            )

            state = load_resume_artifacts(out_dir)

        self.assertEqual(state["next_round"], 2)
        self.assertEqual(state["current_parent_id"], "round_01_candidate_01")
        self.assertEqual(state["current_rules"], "accepted rules")
        self.assertEqual(len(state["round_history"]), 1)
        self.assertEqual(state["experience"][0]["status"], "evaluated")


if __name__ == "__main__":
    unittest.main()
