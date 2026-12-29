import unittest

from agent_loop.autonomous_diagnostic import (
    build_error_inventory,
    execute_diagnostic_plan,
    planner_payload,
)


def row(query, gold, pred):
    return {"query": query, "gold_l1": gold, "prediction_l1": pred}


class AutonomousDiagnosticTest(unittest.TestCase):
    def setUp(self):
        self.source_errors = [
            row("事件：alpha alpha", "0", "1"),
            row("事件：alpha beta", "0", "1"),
            row("事件：gamma gamma", "1", "0"),
        ]
        self.dev_errors = [row("事件：alpha delta", "0", "1")]
        self.source_results = self.source_errors + [
            row("事件：alpha neutral", "1", "1"),
            row("事件：gamma neutral", "0", "0"),
        ]

    def test_inventory_covers_every_error_once(self):
        inventory = build_error_inventory(
            self.source_errors, self.dev_errors, self.source_results, []
        )
        selected = [
            item["sample_id"]
            for values in inventory["cluster_rows"].values()
            for item in values
        ]
        self.assertEqual(len(selected), 4)
        self.assertEqual(len(set(selected)), 4)
        self.assertEqual(inventory["error_count"], 4)

    def test_agent_selected_cluster_controls_evidence(self):
        inventory = build_error_inventory(
            self.source_errors, self.dev_errors, self.source_results, []
        )
        cluster_id = inventory["clusters"][0]["cluster_id"]
        diagnostic = execute_diagnostic_plan(
            inventory,
            {
                "selected_cluster_ids": [cluster_id],
                "contrast_mode": "same_cluster_opposite_gold",
            },
        )
        self.assertEqual(diagnostic["executed_cluster_ids"], [cluster_id])
        self.assertTrue(diagnostic["evidence"])
        self.assertTrue(
            all(item["cluster_id"] == cluster_id for item in diagnostic["evidence"])
        )

    def test_planner_only_receives_summaries_not_queries(self):
        inventory = build_error_inventory(
            self.source_errors, self.dev_errors, self.source_results, []
        )
        payload = planner_payload(inventory)
        self.assertNotIn("cluster_rows", payload)
        self.assertNotIn("all_rows", payload)
        self.assertNotIn("query", str(payload))

    def test_excluded_cluster_cannot_be_selected_again(self):
        inventory = build_error_inventory(
            self.source_errors, self.dev_errors, self.source_results, []
        )
        first = inventory["clusters"][0]["cluster_id"]
        alternatives = [row["cluster_id"] for row in inventory["clusters"] if row["cluster_id"] != first]
        if not alternatives:
            self.skipTest("fixture has only one automatic cohort")
        diagnostic = execute_diagnostic_plan(
            inventory,
            {"selected_cluster_ids": [first], "contrast_mode": "same_cluster_correct"},
            allowed_cluster_ids=alternatives,
        )
        self.assertNotEqual(diagnostic["executed_cluster_ids"], [first])

    def test_semantic_vectors_enable_semantic_kmeans(self):
        rows = [
            row("事件：alpha %d" % index, "0", "1")
            for index in range(6)
        ] + [
            row("事件：beta %d" % index, "1", "0")
            for index in range(6)
        ]
        vectors = {}
        for index, item in enumerate(rows):
            from agent_loop.autonomous_diagnostic import embedding_key
            vectors[embedding_key(item)] = [1.0, 0.0] if index < 6 else [0.0, 1.0]
        inventory = build_error_inventory(
            rows,
            [],
            rows,
            [],
            embedding_vectors=vectors,
        )
        self.assertEqual(
            inventory["clustering_method"],
            "bge_semantic_kmeans",
            inventory["clustering_fallback_reason"],
        )
        self.assertEqual(inventory["error_count"], 12)


if __name__ == "__main__":
    unittest.main()
