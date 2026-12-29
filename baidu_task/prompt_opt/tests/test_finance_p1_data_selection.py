import unittest

import numpy as np

from data_selection.finance_p1_common import (
    PROMPT_PREFIX,
    extract_top_items,
    format_duration,
    query_text,
)
from data_selection.build_finance_p2_contrast_pairs import (
    nearest_unique_cross_label_pairs,
    select_diverse_pairs,
    select_similarity_band,
)
from data_selection.select_finance_p1_coreset import (
    deduplicate_records,
    mark_proxy_suspects,
    record_key,
    select_opt_coreset,
    stratified_user_split,
)


def sample(mobile, label, sequence_hash, query, behavior="stock_company_info", strong=False):
    return {
        "messages": [
            {"role": "user", "content": PROMPT_PREFIX + f"距今0天：{query}"},
            {"role": "assistant", "content": str(label)},
        ],
        "meta": {
            "mobile_md5": mobile,
            "sequence_hash": sequence_hash,
            "behavior_class": behavior,
            "behavior_signals": {
                "advisor_service": strong,
                "decision": strong,
            },
            "label_consistency_score": 0.8,
        },
    }


class FinanceP1DataSelectionTest(unittest.TestCase):
    def test_p2_contrast_pairs_match_opposite_labels_without_reuse(self):
        labels = np.asarray([1, 1, 0, 0], dtype=np.int64)
        embeddings = np.asarray(
            [[1.0, 0.0], [0.0, 1.0], [0.99, 0.1], [0.1, 0.99]],
            dtype=np.float32,
        )
        embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)
        pairs = nearest_unique_cross_label_pairs(labels, embeddings)
        self.assertEqual({(pos, neg) for pos, neg, _ in pairs}, {(0, 2), (1, 3)})
        self.assertEqual(len({neg for _, neg, _ in pairs}), len(pairs))
        self.assertEqual(len(select_diverse_pairs(pairs, embeddings, count=2)), 2)

    def test_similarity_band_excludes_extreme_pairs(self):
        pairs = [(0, 10, 0.60), (1, 11, 0.80), (2, 12, 0.90), (3, 13, 0.999)]
        selected, lower, upper = select_similarity_band(pairs, 0.25, 0.75)
        self.assertEqual(selected, [(2, 12, 0.90), (1, 11, 0.80)])
        self.assertLess(lower, 0.80)
        self.assertGreater(upper, 0.90)

    def test_temporal_events_keep_real_order_gaps_and_repetition(self):
        search = [
            {"query": "较早研究", "ts": 1000, "query_level_2": "证券业"},
            {"query": "重复求助", "ts": 2000, "query_level_2": "证券业"},
            {"query": "重复求助", "ts": 2300, "query_level_2": "证券业"},
            {"query": "最新证券行为", "ts": 5900, "query_level_2": "证券业"},
            {"query": "最新非证券行为", "ts": 6000, "query_level_2": "其他"},
        ]
        items = extract_top_items(search, top_days=7, top_n=3)
        self.assertEqual([item["query"] for item in items], ["重复求助", "重复求助", "最新证券行为"])
        self.assertEqual([item["gap_seconds"] for item in items], [None, 300, 3600])
        self.assertEqual([item["count_7d"] for item in items], [2, 2, 1])
        rendered = query_text(items)
        self.assertIn("与上一条间隔序列起点", rendered)
        self.assertIn("与上一条间隔5分钟", rendered)
        self.assertIn("与上一条间隔1小时", rendered)
        self.assertIn("近7天同词2次", rendered)

    def test_duration_format_is_stable(self):
        self.assertEqual(format_duration(0), "0分钟")
        self.assertEqual(format_duration(90 * 60), "1小时30分钟")
        self.assertEqual(format_duration(26 * 3600), "1天2小时")

    def test_exact_duplicates_and_label_conflicts_are_separated(self):
        rows = [
            sample("a0", 0, "same-negative", "股票行情"),
            sample("a1", 0, "same-negative", "股票行情"),
            sample("b0", 0, "conflict", "上证指数"),
            sample("b1", 1, "conflict", "上证指数"),
            sample("c1", 1, "positive", "股票推荐"),
        ]
        canonical, duplicates, conflicts = deduplicate_records(rows, seed=42)
        self.assertEqual(len(canonical), 2)
        self.assertEqual(len(duplicates), 1)
        self.assertEqual(len(conflicts), 2)
        self.assertEqual({row["meta"]["sequence_hash"] for row in canonical}, {"same-negative", "positive"})

    def test_stratified_split_is_deterministic_and_disjoint(self):
        rows = [sample(f"n{i}", 0, f"n{i}", f"行情{i}") for i in range(20)]
        rows += [sample(f"p{i}", 1, f"p{i}", f"选股{i}") for i in range(10)]
        opt_a, dev_a = stratified_user_split(rows, dev_ratio=0.2, seed=7)
        opt_b, dev_b = stratified_user_split(list(reversed(rows)), dev_ratio=0.2, seed=7)
        self.assertEqual([record_key(row) for row in opt_a], [record_key(row) for row in opt_b])
        self.assertEqual([record_key(row) for row in dev_a], [record_key(row) for row in dev_b])
        self.assertFalse({record_key(row) for row in opt_a} & {record_key(row) for row in dev_a})
        self.assertEqual(sum(row["messages"][1]["content"] == "1" for row in dev_a), 2)

    def test_proxy_suspects_are_ranked_within_each_label(self):
        rows = [
            sample("n0", 0, "n0", "行情"),
            sample("n1", 0, "n1", "公告"),
            sample("p0", 1, "p0", "选股"),
            sample("p1", 1, "p1", "荐股"),
        ]
        clean, suspects = mark_proxy_suspects(
            rows,
            np.asarray([0.9, 0.1, 0.1, 0.9], dtype=np.float32),
            fraction=0.5,
        )
        self.assertEqual(len(clean), 2)
        self.assertEqual({row["meta"]["mobile_md5"] for row in suspects}, {"n0", "p0"})

    def test_coreset_selection_respects_budget_and_uniqueness(self):
        rows = [
            sample("p0", 1, "p0", "股票推荐"),
            sample("p1", 1, "p1", "如何选股"),
        ]
        behaviors = ["stock_company_info", "market_index", "fund_etf", "metal", "trading_rules"]
        for idx in range(12):
            rows.append(
                sample(
                    f"n{idx}",
                    0,
                    f"n{idx}",
                    f"证券查询{idx}",
                    behavior=behaviors[idx % len(behaviors)],
                    strong=idx < 4,
                )
            )
        rng = np.random.default_rng(3)
        embeddings = rng.normal(size=(len(rows), 16)).astype(np.float32)
        embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)
        selected, report = select_opt_coreset(
            rows,
            embeddings,
            {
                "seed": 42,
                "negative_ratio": 3.0,
                "negative_clusters": 3,
                "selection_fractions": {
                    "cluster_representative": 0.4,
                    "cross_label_boundary": 0.3,
                    "strong_signal_negative": 0.2,
                    "long_tail_coverage": 0.1,
                },
            },
        )
        self.assertEqual(report["selected_positive"], 2)
        self.assertEqual(report["selected_negative"], 6)
        self.assertEqual(len(selected), 8)
        self.assertEqual(len({record_key(row) for row in selected}), 8)


if __name__ == "__main__":
    unittest.main()
