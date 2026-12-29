#!/usr/bin/env python3

import unittest

import numpy as np

from data_selection.build_query_observable_review import (
    aggregate_judgments,
    annotator_query_sequence,
    parse_judgment,
    proportional_quotas,
    review_score,
)


def sample(label):
    return {
        "messages": [
            {"role": "user", "content": "搜索行为：\n测试"},
            {"role": "assistant", "content": str(label)},
        ],
        "meta": {
            "query_count": 10,
            "query_observable_review": {
                "proxy_positive_probability": 0.8,
                "unlabeled_v1_domain_probability": 0.7,
            }
        },
    }


class QueryObservableReviewTest(unittest.TestCase):
    def test_annotator_sequence_keeps_only_numbered_chronological_queries(self):
        row = {
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "搜索行为：\n"
                        "距观察时点2小时｜与上一条间隔序列起点｜近7天同词1次：第一条查询\n"
                        "距观察时点0分钟｜与上一条间隔2小时｜近7天同词1次：第二条查询"
                    ),
                },
                {"role": "assistant", "content": "1"},
            ]
        }
        self.assertEqual(
            annotator_query_sequence(row), "01. 第一条查询\n02. 第二条查询"
        )

    def test_parse_and_aggregate_valid_judgment(self):
        raw = """{
          "current_prompt_prediction": 1,
          "observable_support": 1,
          "support_strength": 3,
          "evidence_event_ids": [2, 3],
          "without_evidence_prediction": 0,
          "density_only": false,
          "self_directed_only": false,
          "confidence": 0.9,
          "reason": "存在具体求助"
        }"""
        parsed = parse_judgment(raw)
        aggregate = aggregate_judgments([parsed, parsed, parsed])
        self.assertTrue(parsed["valid"])
        self.assertEqual(aggregate["observable_positive_votes"], 3)
        self.assertEqual(aggregate["counterfactual_negative_votes"], 3)
        self.assertEqual(aggregate["evidence_event_ids"], [2, 3])

    def test_string_false_is_not_treated_as_true(self):
        raw = """{
          "current_prompt_prediction": 1,
          "observable_support": 0,
          "support_strength": 0,
          "evidence_event_ids": [],
          "without_evidence_prediction": 0,
          "density_only": "false",
          "self_directed_only": "true",
          "confidence": 0.8,
          "reason": "仅自主研究"
        }"""
        parsed = parse_judgment(raw)
        self.assertFalse(parsed["density_only"])
        self.assertTrue(parsed["self_directed_only"])

    def test_positive_strict_requires_observable_counterfactual_evidence(self):
        aggregate = {
            "valid_votes": 3,
            "current_positive_votes": 3,
            "observable_positive_votes": 3,
            "counterfactual_negative_votes": 2,
            "density_only_votes": 0,
            "self_directed_only_votes": 0,
            "mean_confidence": 0.9,
            "evidence_event_ids": [1, 2],
        }
        score, strict = review_score(sample(1), aggregate)
        self.assertTrue(strict)
        self.assertGreater(score, 0.8)

    def test_hard_negative_is_high_frequency_prompt_false_positive(self):
        aggregate = {
            "valid_votes": 3,
            "current_positive_votes": 3,
            "observable_positive_votes": 0,
            "counterfactual_negative_votes": 0,
            "density_only_votes": 3,
            "self_directed_only_votes": 2,
            "mean_confidence": 0.85,
            "evidence_event_ids": [],
        }
        score, strict = review_score(sample(0), aggregate)
        self.assertTrue(strict)
        self.assertGreater(score, 0.8)

    def test_low_frequency_negative_is_not_strict_hard_negative(self):
        row = sample(0)
        row["meta"]["query_count"] = 2
        aggregate = {
            "valid_votes": 3,
            "current_positive_votes": 3,
            "observable_positive_votes": 3,
            "counterfactual_negative_votes": 3,
            "density_only_votes": 0,
            "self_directed_only_votes": 0,
            "mean_confidence": 0.9,
            "evidence_event_ids": [1],
        }
        _, strict = review_score(row, aggregate)
        self.assertFalse(strict)

    def test_quotas_have_exact_budget(self):
        quotas = proportional_quotas(np.asarray([0, 0, 0, 1, 1, 2]), 4)
        self.assertEqual(sum(quotas.values()), 4)
        self.assertGreaterEqual(quotas[0], quotas[2])


if __name__ == "__main__":
    unittest.main()
