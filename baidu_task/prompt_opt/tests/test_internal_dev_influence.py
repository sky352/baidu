#!/usr/bin/env python3

import unittest

import numpy as np

from data_selection.select_internal_dev_influence import (
    diagonal_influence_scores,
    proportional_quotas,
    select_influence_filtered_mixture,
)


class InternalDevInfluenceTest(unittest.TestCase):
    def test_quotas_sum_and_follow_cluster_sizes(self):
        assignments = np.asarray([0, 0, 0, 1, 1, 2])
        quotas = proportional_quotas(assignments, 4)
        self.assertEqual(sum(quotas.values()), 4)
        self.assertGreaterEqual(quotas[0], quotas[2])

    def test_class_targeted_influence_prefers_aligned_examples(self):
        train_x = np.asarray(
            [[2.0, 0.0], [1.7, 0.1], [-2.0, 0.0], [-1.7, -0.1], [0.0, 2.0], [0.0, -2.0]],
            dtype=np.float32,
        )
        train_y = np.asarray([1, 1, 0, 0, 0, 1], dtype=np.int64)
        dev_x = np.asarray([[1.8, 0.0], [-1.8, 0.0]], dtype=np.float32)
        dev_y = np.asarray([1, 0], dtype=np.int64)
        targeted, global_scores, report = diagonal_influence_scores(
            train_x,
            train_y,
            dev_x,
            dev_y,
            c_value=1.0,
            target_positive_rate=0.5,
            seed=42,
            max_iter=200,
        )
        self.assertEqual(targeted.shape, (6,))
        self.assertEqual(global_scores.shape, (6,))
        self.assertGreater(targeted[0], targeted[5])
        self.assertGreater(targeted[2], targeted[4])
        self.assertIn("dev_roc_auc", report)

    def test_filtered_mixture_preserves_exact_label_budget(self):
        labels = np.asarray([1] * 10 + [0] * 20)
        targeted = np.arange(30, dtype=np.float64)
        global_scores = np.arange(30, dtype=np.float64)
        selected = select_influence_filtered_mixture(
            labels,
            targeted,
            global_scores,
            [str(index) for index in range(30)],
            {1: 4, 0: 8},
            harmful_fraction=0.1,
            helpful_fraction=0.25,
            seed=42,
        )
        selected_labels = labels[selected]
        self.assertEqual(int(np.sum(selected_labels == 1)), 4)
        self.assertEqual(int(np.sum(selected_labels == 0)), 8)
        self.assertNotIn(0, selected)
        self.assertNotIn(10, selected)


if __name__ == "__main__":
    unittest.main()
