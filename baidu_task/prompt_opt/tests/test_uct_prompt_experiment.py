import unittest

from agent_loop.uct_prompt_experiment import (
    UCTNode,
    backpropagate,
    precision_recall_frontier,
    select_pareto_deployment_node,
    select_weighted_deployment_node,
    select_expansion_parent,
    uct_score,
)
from agent_loop.ace_prompt_experiment import configure_selection_objective


def node(node_id, parent_id=None, depth=0, reward=0.0, precision=0.0, recall=0.0):
    return UCTNode(
        node_id=node_id,
        parent_id=parent_id,
        depth=depth,
        rules_text=node_id,
        rules_path=node_id + ".txt",
        dev_metrics={"binary_precision": precision, "binary_recall": recall},
        selection_metrics={"binary_precision": precision, "binary_recall": recall},
        reward=reward,
    )


class UCTPromptExperimentTest(unittest.TestCase):
    def test_root_is_expanded_until_child_capacity_is_full(self):
        root = node("root")
        a = node("a", "root", 1, 0.3)
        root.children = ["a"]
        nodes = {"root": root, "a": a}

        parent, path, decisions = select_expansion_parent(
            nodes, "root", max_children=3, max_depth=3, exploration=0.05
        )

        self.assertEqual(parent.node_id, "root")
        self.assertEqual(path, ["root"])
        self.assertEqual(decisions, [])

    def test_uct_exploration_can_revisit_a_less_sampled_branch(self):
        root = node("root")
        a = node("a", "root", 1, 0.30)
        b = node("b", "root", 1, 0.28)
        c = node("c", "root", 1, 0.10)
        root.children = ["a", "b", "c"]
        root.visit_count = 12
        a.visit_count, a.total_reward = 10, 3.0
        b.visit_count, b.total_reward = 1, 0.28
        c.visit_count, c.total_reward = 1, 0.10
        nodes = {value.node_id: value for value in (root, a, b, c)}

        parent, path, decisions = select_expansion_parent(
            nodes, "root", max_children=3, max_depth=3, exploration=0.10
        )

        self.assertGreater(uct_score(root.visit_count, b, 0.10), uct_score(root.visit_count, a, 0.10))
        self.assertEqual(parent.node_id, "b")
        self.assertEqual(path, ["root", "b"])
        self.assertEqual(decisions[0]["selected_child"], "b")

    def test_zero_exploration_selects_highest_mean_reward(self):
        root = node("root")
        children = [node("a", "root", 1), node("b", "root", 1), node("c", "root", 1)]
        root.children = [value.node_id for value in children]
        root.visit_count = 3
        for value, reward in zip(children, (0.2, 0.4, 0.3)):
            value.visit_count = 1
            value.total_reward = reward
        nodes = {value.node_id: value for value in [root] + children}

        parent, path, _ = select_expansion_parent(
            nodes, "root", max_children=3, max_depth=3, exploration=0.0
        )

        self.assertEqual(parent.node_id, "b")
        self.assertEqual(path, ["root", "b"])

    def test_backpropagation_updates_child_and_all_ancestors(self):
        nodes = {
            "root": node("root"),
            "a": node("a", "root", 1),
            "a1": node("a1", "a", 2),
        }

        backpropagate(nodes, ["root", "a", "a1"], 0.42)

        for value in nodes.values():
            self.assertEqual(value.visit_count, 1)
            self.assertAlmostEqual(value.total_reward, 0.42)
            self.assertAlmostEqual(value.mean_reward, 0.42)

    def test_precision_recall_frontier_keeps_tradeoffs(self):
        high_recall = node("high_recall", precision=0.76, recall=0.95)
        high_precision = node("high_precision", precision=0.79, recall=0.88)
        dominated = node("dominated", precision=0.74, recall=0.90)

        frontier = precision_recall_frontier(
            [high_recall, high_precision, dominated]
        )

        self.assertEqual(
            [value.node_id for value in frontier],
            ["high_precision", "high_recall"],
        )

    def test_pareto_deployment_respects_root_relative_recall_floor(self):
        high_recall = node("high_recall", precision=0.76, recall=0.95)
        high_precision = node("high_precision", precision=0.79, recall=0.88)

        selected, recall_floor, satisfied = select_pareto_deployment_node(
            [high_recall, high_precision],
            root_recall=0.95,
            minimum_recall=0.90,
            max_recall_drop=0.02,
        )

        self.assertEqual(selected.node_id, "high_recall")
        self.assertAlmostEqual(recall_floor, 0.93)
        self.assertTrue(satisfied)

    def test_pareto_tree_selection_can_focus_on_recall(self):
        root = node("root")
        high_recall = node("high_recall", "root", 1, precision=0.76, recall=0.95)
        high_precision = node(
            "high_precision", "root", 1, precision=0.79, recall=0.88
        )
        dominated = node("dominated", "root", 1, precision=0.74, recall=0.80)
        children = [high_recall, high_precision, dominated]
        root.children = [value.node_id for value in children]
        root.visit_count = 3
        for value in children:
            value.visit_count = 1
            value.total_precision = value.dev_metrics["binary_precision"]
            value.total_recall = value.dev_metrics["binary_recall"]
        nodes = {value.node_id: value for value in [root] + children}

        parent, _, decisions = select_expansion_parent(
            nodes,
            "root",
            max_children=3,
            max_depth=3,
            exploration=0.0,
            search_mode="pareto",
            selection_step=1,
        )

        self.assertEqual(parent.node_id, "high_recall")
        self.assertEqual(decisions[0]["selection_focus"], "recall")

    def test_weighted_deployment_has_no_recall_gate(self):
        configure_selection_objective(0.70, 0.0)
        high_precision = node("high_precision", precision=0.82, recall=0.82)
        high_recall = node("high_recall", precision=0.74, recall=0.95)
        selected = select_weighted_deployment_node([high_precision, high_recall])
        self.assertEqual(selected.node_id, "high_precision")


if __name__ == "__main__":
    unittest.main()
