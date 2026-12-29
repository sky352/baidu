#!/usr/bin/env python
"""UCT tree search over free-form classification prompts.

This experiment keeps the existing P1 feedback, prompt rewrite, and evaluation
primitives, while replacing winner-only expansion with a persistent search tree.
"""

import argparse
import hashlib
import json
import math
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

PROMPT_OPT_DIR = Path(__file__).resolve().parents[1]
if str(PROMPT_OPT_DIR) not in sys.path:
    sys.path.insert(0, str(PROMPT_OPT_DIR))

from agent_loop.ace_prompt_experiment import (  # noqa: E402
    compare_outcomes,
    configure_selection_objective,
    curate_delta,
    feedback_manifest,
    infer_shared_source_context,
    interleave_badcase_representatives,
    read_json,
    reduce_badcase_reflections,
    reflect_local_badcase_batch,
    rules_hash,
    select_stratified_badcase_batches,
    selection_objective_manifest,
    selection_score,
    validate_rule_rewrite,
    write_json,
    write_text,
)
from agent_loop.autonomous_diagnostic import (  # noqa: E402
    build_error_inventory,
    diagnostic_feedback_manifest,
    execute_diagnostic_plan,
    plan_autonomous_diagnosis,
    planner_payload,
    verify_diagnostic_hypothesis,
)
from prompt_optimizer import OptimizationConfig, PromptOptimizer, normalize_text  # noqa: E402
from task_config import load_prompt_task  # noqa: E402

Record = Dict[str, Any]


@dataclass
class UCTNode:
    node_id: str
    parent_id: Optional[str]
    depth: int
    rules_text: str
    rules_path: str
    dev_metrics: Record
    selection_metrics: Record
    reward: float
    visit_count: int = 0
    total_reward: float = 0.0
    total_precision: float = 0.0
    total_recall: float = 0.0
    children: List[str] = field(default_factory=list)
    dev_badcases: List[Record] = field(default_factory=list, repr=False)
    dev_results: List[Record] = field(default_factory=list, repr=False)
    source_metrics: Record = field(default_factory=dict, repr=False)
    source_badcases: List[Record] = field(default_factory=list, repr=False)
    source_results: List[Record] = field(default_factory=list, repr=False)
    diagnosed_cluster_ids: List[str] = field(default_factory=list)

    @property
    def mean_reward(self) -> float:
        return self.total_reward / self.visit_count if self.visit_count else 0.0

    @property
    def mean_precision(self) -> float:
        if self.visit_count and self.total_precision:
            return self.total_precision / self.visit_count
        return float(self.selection_metrics.get("binary_precision", 0.0))

    @property
    def mean_recall(self) -> float:
        if self.visit_count and self.total_recall:
            return self.total_recall / self.visit_count
        return float(self.selection_metrics.get("binary_recall", 0.0))

    def to_dict(self) -> Record:
        return {
            "node_id": self.node_id,
            "parent_id": self.parent_id,
            "depth": self.depth,
            "rules_hash": rules_hash(self.rules_text),
            "rules_path": self.rules_path,
            "dev_metrics": self.dev_metrics,
            "selection_metrics": self.selection_metrics,
            "reward": round(self.reward, 8),
            "visit_count": self.visit_count,
            "total_reward": round(self.total_reward, 8),
            "mean_reward": round(self.mean_reward, 8),
            "mean_precision": round(self.mean_precision, 8),
            "mean_recall": round(self.mean_recall, 8),
            "children": list(self.children),
            "source_evaluated": bool(self.source_metrics),
            "diagnosed_cluster_ids": list(self.diagnosed_cluster_ids),
        }


def uct_score(parent_visits: int, child: UCTNode, exploration: float) -> float:
    if child.visit_count <= 0:
        return float("inf")
    exploration_bonus = exploration * math.sqrt(
        math.log(max(1, parent_visits) + 1.0) / child.visit_count
    )
    return child.mean_reward + exploration_bonus


def pareto_uct_scores(
    parent_visits: int,
    child: UCTNode,
    exploration: float,
) -> Tuple[float, float]:
    if child.visit_count <= 0:
        return float("inf"), float("inf")
    exploration_bonus = exploration * math.sqrt(
        math.log(max(1, parent_visits) + 1.0) / child.visit_count
    )
    return (
        child.mean_precision + exploration_bonus,
        child.mean_recall + exploration_bonus,
    )


def dominates_pair(left: Tuple[float, float], right: Tuple[float, float]) -> bool:
    return (
        left[0] >= right[0]
        and left[1] >= right[1]
        and (left[0] > right[0] or left[1] > right[1])
    )


def precision_recall_frontier(nodes: Sequence[UCTNode]) -> List[UCTNode]:
    """Return nodes not dominated on dev precision and recall."""
    output = []
    for node in nodes:
        pair = (
            float(node.dev_metrics.get("binary_precision", 0.0)),
            float(node.dev_metrics.get("binary_recall", 0.0)),
        )
        if any(
            dominates_pair(
                (
                    float(other.dev_metrics.get("binary_precision", 0.0)),
                    float(other.dev_metrics.get("binary_recall", 0.0)),
                ),
                pair,
            )
            for other in nodes
            if other is not node
        ):
            continue
        output.append(node)
    return sorted(output, key=lambda value: value.node_id)


def select_pareto_deployment_node(
    frontier: Sequence[UCTNode],
    root_recall: float,
    minimum_recall: float,
    max_recall_drop: float,
) -> Tuple[UCTNode, float, bool]:
    """Maximize precision on the frontier subject to a root-relative recall floor."""
    recall_floor = max(minimum_recall, root_recall - max_recall_drop)
    feasible = [
        node
        for node in frontier
        if float(node.dev_metrics.get("binary_recall", 0.0)) >= recall_floor
    ]
    if feasible:
        selected = max(
            feasible,
            key=lambda node: (
                float(node.dev_metrics.get("binary_precision", 0.0)),
                float(node.dev_metrics.get("binary_recall", 0.0)),
                -node.depth,
                node.node_id,
            ),
        )
        return selected, recall_floor, True
    selected = max(
        frontier,
        key=lambda node: (
            float(node.dev_metrics.get("binary_recall", 0.0)),
            float(node.dev_metrics.get("binary_precision", 0.0)),
            -node.depth,
            node.node_id,
        ),
    )
    return selected, recall_floor, False


def select_weighted_deployment_node(frontier: Sequence[UCTNode]) -> UCTNode:
    """Choose a Pareto node by the configured P/R/FP utility without a gate."""
    return max(
        frontier,
        key=lambda node: (
            selection_score(node.dev_metrics),
            float(node.dev_metrics.get("binary_precision", 0.0)),
            float(node.dev_metrics.get("binary_recall", 0.0)),
            -node.depth,
            node.node_id,
        ),
    )


def subtree_has_capacity(
    node: UCTNode,
    nodes: Dict[str, UCTNode],
    max_children: int,
    max_depth: int,
) -> bool:
    if node.depth < max_depth and len(node.children) < max_children:
        return True
    return any(
        subtree_has_capacity(nodes[child_id], nodes, max_children, max_depth)
        for child_id in node.children
    )


def select_expansion_parent(
    nodes: Dict[str, UCTNode],
    root_id: str,
    max_children: int,
    max_depth: int,
    exploration: float,
    search_mode: str = "reward",
    selection_step: int = 0,
) -> Tuple[UCTNode, List[str], List[Record]]:
    """Traverse by UCT until reaching the first node with an expansion slot."""
    current = nodes[root_id]
    path = [current.node_id]
    decisions: List[Record] = []
    while current.depth < max_depth:
        if len(current.children) < max_children:
            return current, path, decisions
        eligible = [
            nodes[child_id]
            for child_id in current.children
            if subtree_has_capacity(nodes[child_id], nodes, max_children, max_depth)
        ]
        if not eligible:
            break
        if search_mode == "pareto":
            score_pairs = {
                child.node_id: pareto_uct_scores(
                    current.visit_count, child, exploration
                )
                for child in eligible
            }
            frontier = [
                child
                for child in eligible
                if not any(
                    dominates_pair(score_pairs[other.node_id], score_pairs[child.node_id])
                    for other in eligible
                    if other is not child
                )
            ]
            focus = ("precision", "recall", "balanced")[selection_step % 3]

            def pareto_key(child: UCTNode) -> Tuple[float, float, float, str]:
                precision, recall = score_pairs[child.node_id]
                if focus == "precision":
                    return precision, recall, -child.visit_count, child.node_id
                if focus == "recall":
                    return recall, precision, -child.visit_count, child.node_id
                harmonic = (
                    2.0 * precision * recall / (precision + recall)
                    if precision + recall
                    else 0.0
                )
                return harmonic, min(precision, recall), -child.visit_count, child.node_id

            winner = max(frontier, key=pareto_key)
            scored = [
                {
                    "node_id": child.node_id,
                    "visit_count": child.visit_count,
                    "precision_ucb": round(score_pairs[child.node_id][0], 8),
                    "recall_ucb": round(score_pairs[child.node_id][1], 8),
                    "pareto_eligible": child in frontier,
                }
                for child in eligible
            ]
        else:
            focus = "reward"
            scored = [
                {
                    "node_id": child.node_id,
                    "mean_reward": round(child.mean_reward, 8),
                    "visit_count": child.visit_count,
                    "uct_score": round(
                        uct_score(current.visit_count, child, exploration), 8
                    ),
                }
                for child in eligible
            ]
            winner = max(
                eligible,
                key=lambda child: (
                    uct_score(current.visit_count, child, exploration),
                    child.reward,
                    child.node_id,
                ),
            )
        decisions.append(
            {
                "parent_id": current.node_id,
                "eligible_children": scored,
                "selected_child": winner.node_id,
                "selection_focus": focus,
            }
        )
        current = winner
        path.append(current.node_id)
    raise RuntimeError("UCT tree has no remaining expansion capacity")


def backpropagate(
    nodes: Dict[str, UCTNode],
    path: Sequence[str],
    reward: float,
    metrics: Optional[Record] = None,
) -> None:
    precision = float((metrics or {}).get("binary_precision", 0.0))
    recall = float((metrics or {}).get("binary_recall", 0.0))
    for node_id in path:
        node = nodes[node_id]
        node.visit_count += 1
        node.total_reward += reward
        node.total_precision += precision
        node.total_recall += recall


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="UCT prompt tree search")
    parser.add_argument("--task-config", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--source-input", required=True)
    parser.add_argument("--dev-input", required=True)
    parser.add_argument("--holdout-input", required=True)
    parser.add_argument("--init-rules", required=True)
    parser.add_argument("--reference-summary", default="")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--expansion-budget", type=int, default=6)
    parser.add_argument("--max-children", type=int, default=3)
    parser.add_argument("--max-depth", type=int, default=3)
    parser.add_argument("--exploration", type=float, default=0.05)
    parser.add_argument("--search-mode", choices=("reward", "pareto"), default="reward")
    parser.add_argument("--pareto-min-recall", type=float, default=0.90)
    parser.add_argument("--pareto-max-recall-drop", type=float, default=0.02)
    parser.add_argument(
        "--pareto-deployment-selection",
        choices=("recall_floor", "weighted_utility"),
        default="recall_floor",
        help="Recall-gated precision or configured weighted P/R/FP utility on the Pareto frontier.",
    )
    parser.add_argument("--map-batches", type=int, default=6)
    parser.add_argument("--map-batch-size", type=int, default=20)
    parser.add_argument("--min-per-bucket", type=int, default=5)
    parser.add_argument(
        "--feedback-mode",
        choices=("stratified_map_reduce", "autonomous_diagnostic"),
        default="stratified_map_reduce",
        help="Fixed stratified feedback or Agent-selected error-cohort diagnosis.",
    )
    parser.add_argument("--diagnostic-max-clusters", type=int, default=18)
    parser.add_argument("--diagnostic-examples-per-cluster", type=int, default=6)
    parser.add_argument(
        "--diagnostic-feedback-scope",
        choices=("source_only", "source_and_dev"),
        default="source_and_dev",
        help="Whether labelled dev examples may enter diagnostic/rewrite feedback.",
    )
    parser.add_argument(
        "--diagnostic-required-error-types",
        choices=("none", "fp_fn"),
        default="none",
        help="Require selected diagnostic evidence to cover both FP and FN when available.",
    )
    parser.add_argument(
        "--embedding-cache",
        default="",
        help="Optional .npz cache keyed by labelled query for semantic diagnostic cohorts.",
    )
    parser.add_argument("--max-candidate-attempts", type=int, default=2)
    parser.add_argument("--min-rule-length-ratio", type=float, default=0.55)
    parser.add_argument("--max-rule-length-ratio", type=float, default=1.35)
    parser.add_argument("--precision-weight", type=float, default=0.70)
    parser.add_argument("--fp-penalty-alpha", type=float, default=0.58)
    parser.add_argument(
        "--selection-objective",
        choices=("weighted_utility", "binary_f1", "balanced_precision_recall"),
        default="weighted_utility",
        help="Reward formula used by UCT and final selection.",
    )
    parser.add_argument(
        "--reward-evaluation",
        choices=("p1_dev", "v1_holdout"),
        default="p1_dev",
        help="Dataset that supplies scalar UCT rewards; its examples never enter prompt diagnostics.",
    )
    parser.add_argument(
        "--evaluate-root-holdout",
        action="store_true",
        help="Evaluate the fixed root on holdout for a final-only matched baseline; never expose it to search feedback.",
    )
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--tp-size", type=int, default=2)
    parser.add_argument("--gpu-mem", type=float, default=0.90)
    parser.add_argument(
        "--cpu-offload-gb",
        type=float,
        default=0.0,
        help="Per-GPU model-weight capacity to offload to CPU RAM when GPU memory is tight.",
    )
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--enforce-eager", action="store_true")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.expansion_budget < 0:
        raise ValueError("expansion-budget must be non-negative")
    if args.max_children < 1 or args.max_depth < 1:
        raise ValueError("max-children and max-depth must be positive")
    if args.exploration < 0:
        raise ValueError("exploration must be non-negative")
    if not 0.0 <= args.pareto_min_recall <= 1.0:
        raise ValueError("pareto-min-recall must be in [0, 1]")
    if not 0.0 <= args.pareto_max_recall_drop <= 1.0:
        raise ValueError("pareto-max-recall-drop must be in [0, 1]")
    if args.map_batches < 1 or args.map_batch_size < 1:
        raise ValueError("map feedback sizes must be positive")
    if args.diagnostic_max_clusters < 1 or args.diagnostic_examples_per_cluster < 1:
        raise ValueError("diagnostic feedback sizes must be positive")
    if not 0.0 <= args.precision_weight <= 1.0:
        raise ValueError("precision-weight must be in [0, 1]")
    if args.fp_penalty_alpha < 0:
        raise ValueError("fp-penalty-alpha must be non-negative")
    if args.cpu_offload_gb < 0:
        raise ValueError("cpu-offload-gb must be non-negative")
    if not 0 < args.min_rule_length_ratio <= args.max_rule_length_ratio:
        raise ValueError("invalid rule length ratios")


def query_hashes(values: Sequence[str]) -> List[str]:
    return [hashlib.md5(value.encode("utf-8")).hexdigest()[:12] for value in values]


def update_diagnostic_action_memory(
    memory: Dict[str, Record],
    diagnostic: Record,
    verification: Record,
    reward_gain: float,
) -> List[Record]:
    """Backpropagate measured prompt value to the selected diagnostic action."""
    updates = []
    evidence_quality = 1.0 if verification.get("supported") else 0.0
    if diagnostic.get("contrast_count", 0) <= 0:
        evidence_quality *= 0.5
    for key in diagnostic.get("executed_action_keys", []):
        row = memory.setdefault(key, {"visits": 0, "total_gain": 0.0, "evidence_quality": 0.0})
        row["visits"] += 1
        row["total_gain"] += reward_gain
        row["evidence_quality"] += evidence_quality
        updates.append({
            "action_key": key,
            "visits": row["visits"],
            "mean_dev_reward_gain": round(row["total_gain"] / row["visits"], 6),
            "mean_evidence_quality": round(row["evidence_quality"] / row["visits"], 6),
        })
    return updates


def load_task_context(task: Any, source_input: str, out_dir: Path) -> Tuple[str, Record]:
    markers = [
        normalize_text(item.get("marker"))
        for item in task.query_transforms
        if isinstance(item, dict) and normalize_text(item.get("type")) == "after_marker"
    ]
    marker = next((value for value in markers if value), "")
    context, report = infer_shared_source_context(
        source_input,
        task.query_path,
        marker,
        min_coverage=0.8,
    )
    write_json(out_dir / "inferred_task_context.json", {**report, "context": context})
    return context, report


def load_embedding_cache(path: str) -> Dict[str, Any]:
    if not path:
        return {}
    import numpy as np

    with np.load(path, allow_pickle=False) as data:
        keys = [str(value) for value in data["keys"]]
        vectors = data["vectors"]
    if len(keys) != len(vectors):
        raise ValueError("embedding cache has mismatched keys and vectors")
    return {key: vectors[index] for index, key in enumerate(keys)}


def tree_payload(nodes: Dict[str, UCTNode], root_id: str) -> Record:
    return {
        "root_id": root_id,
        "nodes": [nodes[node_id].to_dict() for node_id in sorted(nodes)],
    }


def main() -> int:
    from vllm import LLM

    args = parse_args()
    validate_args(args)
    started = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    nodes_dir = out_dir / "nodes"
    nodes_dir.mkdir(parents=True, exist_ok=True)

    if args.selection_objective == "binary_f1":
        configure_selection_objective(None, 0.0)
    elif args.selection_objective == "balanced_precision_recall":
        configure_selection_objective(0.5, 0.0)
    else:
        configure_selection_objective(args.precision_weight, args.fp_penalty_alpha)
    objective = selection_objective_manifest()
    if args.selection_objective == "balanced_precision_recall":
        objective = {
            "mode": "balanced_precision_recall",
            "formula": "0.5*binary_precision + 0.5*binary_recall",
            "precision_weight": 0.5,
            "recall_weight": 0.5,
            "fp_penalty_alpha": 0.0,
        }
    task = load_prompt_task(args.task_config)
    embedding_vectors = load_embedding_cache(args.embedding_cache)
    task_context, task_context_report = load_task_context(task, args.source_input, out_dir)
    base_rules = Path(args.init_rules).read_text(encoding="utf-8").strip()
    if not base_rules:
        raise ValueError("init-rules is empty")

    llm = LLM(
        model=args.model_path,
        trust_remote_code=True,
        dtype="bfloat16",
        gpu_memory_utilization=args.gpu_mem,
        cpu_offload_gb=args.cpu_offload_gb,
        tensor_parallel_size=args.tp_size,
        enable_prefix_caching=True,
        max_model_len=args.max_model_len,
        enforce_eager=args.enforce_eager,
        max_num_seqs=args.batch_size,
    )
    config = OptimizationConfig(
        rounds=1,
        batch_size=args.batch_size,
        valid_ratio=0.0,
        seed=42,
        n_candidates=1,
        out_dir=str(out_dir),
        objective_mode="metric",
        objective_metric="binary_f1",
    )
    optimizer = PromptOptimizer(llm=llm, task=task, config=config, faq_retriever=None)
    source_data = optimizer.load_data(args.source_input)
    dev_data = optimizer.load_data(args.dev_input)
    holdout_data = optimizer.load_data(args.holdout_input)

    print("[UCT] evaluating root on P1-opt: n=%d" % len(source_data), flush=True)
    root_source_metrics, root_source_badcases, root_source_results, _ = optimizer.run_eval_collect_badcases(
        source_data, base_rules
    )
    print("[UCT] evaluating root on P1-dev: n=%d" % len(dev_data), flush=True)
    root_dev_metrics, root_dev_badcases, root_dev_results, _ = (
        optimizer.run_eval_collect_badcases(dev_data, base_rules)
    )
    root_selection_metrics = root_dev_metrics
    if args.reward_evaluation == "v1_holdout":
        print("[UCT] scoring root on V1 selection set: n=%d" % len(holdout_data), flush=True)
        root_selection_metrics, _, _, _ = optimizer.run_eval_collect_badcases(
            holdout_data, base_rules
        )
    root_rules_path = out_dir / "baseline_rules.txt"
    write_text(root_rules_path, base_rules)
    root = UCTNode(
        node_id="root",
        parent_id=None,
        depth=0,
        rules_text=base_rules,
        rules_path=str(root_rules_path),
        dev_metrics=root_dev_metrics,
        selection_metrics=root_selection_metrics,
        reward=selection_score(root_selection_metrics),
        dev_badcases=list(root_dev_badcases),
        dev_results=list(root_dev_results),
        source_metrics=root_source_metrics,
        source_badcases=list(root_source_badcases),
        source_results=list(root_source_results),
    )
    nodes: Dict[str, UCTNode] = {root.node_id: root}
    write_json(
        out_dir / "baseline_metrics.json",
        {
            "opt_train": root_source_metrics,
            "dev": root_dev_metrics,
            "selection": root_selection_metrics,
            "selection_dataset": args.reward_evaluation,
        },
    )
    root_holdout_metrics: Record = {}
    if args.evaluate_root_holdout:
        print("[UCT] final-only matched root evaluation on V1: n=%d" % len(holdout_data), flush=True)
        root_holdout_metrics, _, _, _ = optimizer.run_eval_collect_badcases(
            holdout_data, base_rules
        )
        write_json(out_dir / "baseline_holdout_metrics.json", root_holdout_metrics)

    expansions: List[Record] = []
    experience: List[Record] = []
    diagnostic_action_memory: Dict[str, Record] = {}
    valid_expansions = 0
    expansion_attempt = 0
    max_total_attempts = args.expansion_budget * 3
    while valid_expansions < args.expansion_budget and expansion_attempt < max_total_attempts:
        expansion_attempt += 1
        parent, selection_path, uct_decisions = select_expansion_parent(
            nodes,
            root.node_id,
            args.max_children,
            args.max_depth,
            args.exploration,
            search_mode=args.search_mode,
            selection_step=valid_expansions,
        )
        node_id = "node_%02d" % (valid_expansions + 1)
        print(
            "[UCT] expansion %d/%d parent=%s depth=%d path=%s"
            % (
                valid_expansions + 1,
                args.expansion_budget,
                parent.node_id,
                parent.depth,
                "->".join(selection_path),
            ),
            flush=True,
        )

        if not parent.source_metrics:
            print("[UCT] lazy P1-opt evaluation for %s" % parent.node_id, flush=True)
            parent.source_metrics, parent.source_badcases, parent.source_results, _ = (
                optimizer.run_eval_collect_badcases(source_data, parent.rules_text)
            )

        feedback_metrics = {"source/P1-opt": parent.source_metrics}
        if args.diagnostic_feedback_scope == "source_and_dev":
            feedback_metrics["dev/P1-validation"] = parent.dev_metrics
        diagnostic: Record = {}
        verification: Record = {}
        if args.feedback_mode == "autonomous_diagnostic":
            feedback_dev_badcases: Sequence[Record] = []
            feedback_dev_results: Sequence[Record] = []
            if args.diagnostic_feedback_scope == "source_and_dev":
                feedback_dev_badcases = parent.dev_badcases
                feedback_dev_results = parent.dev_results
            required_error_types: Sequence[str] = (
                ("FP", "FN")
                if args.diagnostic_required_error_types == "fp_fn"
                else ()
            )
            inventory = build_error_inventory(
                parent.source_badcases,
                feedback_dev_badcases,
                parent.source_results,
                feedback_dev_results,
                max_clusters=args.diagnostic_max_clusters,
                embedding_vectors=embedding_vectors,
            )
            print(
                "[UCT] %s diagnostic planner sees %d errors in %d automatic cohorts"
                % (node_id, inventory["error_count"], inventory["cluster_count"]),
                flush=True,
            )
            plan = plan_autonomous_diagnosis(
                llm,
                parent.rules_text,
                feedback_metrics,
                inventory,
                experience,
                task_context,
                excluded_cluster_ids=parent.diagnosed_cluster_ids,
                action_memory=diagnostic_action_memory,
                required_error_types=required_error_types,
            )
            available_cluster_ids = [
                row["cluster_id"]
                for row in planner_payload(
                    inventory,
                    parent.diagnosed_cluster_ids,
                    action_memory=diagnostic_action_memory,
                )["clusters"]
            ]
            diagnostic = execute_diagnostic_plan(
                inventory,
                plan,
                examples_per_cluster=args.diagnostic_examples_per_cluster,
                allowed_cluster_ids=available_cluster_ids,
                required_error_types=required_error_types,
            )
            parent.diagnosed_cluster_ids.extend(
                cluster_id
                for cluster_id in diagnostic["executed_cluster_ids"]
                if cluster_id not in parent.diagnosed_cluster_ids
            )
            verification = verify_diagnostic_hypothesis(
                llm, parent.rules_text, diagnostic, task_context
            )
            if not verification.get("supported"):
                rejected = {
                    "status": "hypothesis_rejected",
                    "expansion_attempt": expansion_attempt,
                    "parent_id": parent.node_id,
                    "selection_path": selection_path,
                    "uct_decisions": uct_decisions,
                    "feedback_mode": args.feedback_mode,
                    "diagnostic": diagnostic,
                    "hypothesis_verification": verification,
                }
                expansions.append(rejected)
                rejected["diagnostic_action_updates"] = update_diagnostic_action_memory(
                    diagnostic_action_memory, diagnostic, verification, reward_gain=0.0
                )
                experience.append(
                    {
                        "candidate_id": "rejected_%02d" % expansion_attempt,
                        "parent_id": parent.node_id,
                        "status": "hypothesis_rejected",
                        "hypothesis": diagnostic.get("plan", {}).get("hypothesis", ""),
                        "diagnostic_clusters": diagnostic.get("executed_cluster_ids", []),
                        "hypothesis_supported": False,
                        "limitations": verification.get("limitations", []),
                    }
                )
                write_json(
                    out_dir / ("rejected_hypothesis_%02d.json" % expansion_attempt), rejected
                )
                print("[UCT] %s hypothesis rejected by evidence; selecting another diagnosis" % node_id, flush=True)
                continue
            # The verifier is the only reflection supplied to the rewrite model.
            reflection = verification
            selected_badcases = diagnostic["evidence"]
            manifest = diagnostic_feedback_manifest(diagnostic, verification)
            local_reflections = [verification]
        else:
            offset = expansion_attempt * args.map_batch_size
            feedback_batches = select_stratified_badcase_batches(
                parent.source_badcases,
                parent.dev_badcases,
                batch_count=args.map_batches,
                batch_size=args.map_batch_size,
                offset=offset,
                minimum_per_bucket=args.min_per_bucket,
            )
            local_reflections = []
            for batch_index, batch in enumerate(feedback_batches):
                print(
                    "[UCT] %s local reflector %d/%d"
                    % (node_id, batch_index + 1, len(feedback_batches)),
                    flush=True,
                )
                local_reflections.append(
                    reflect_local_badcase_batch(
                        llm,
                        parent.rules_text,
                        feedback_metrics,
                        batch,
                        batch_index,
                    )
                )
            reflection = reduce_badcase_reflections(
                llm,
                parent.rules_text,
                feedback_metrics,
                local_reflections,
                experience,
                task_definition=task_context,
            )
            selected_badcases = interleave_badcase_representatives(
                feedback_batches,
                limit=args.map_batch_size,
            )
            manifest = feedback_manifest(feedback_batches)

        candidate_rules = ""
        operations: Sequence[Any] = []
        validation = "not_generated"
        retry_feedback = ""
        generation_attempts: List[Record] = []
        sibling_index = len(parent.children)
        for generation_attempt in range(1, args.max_candidate_attempts + 1):
            raw_delta = curate_delta(
                llm,
                parent.rules_text,
                reflection,
                selected_badcases,
                temperature=0.20 + 0.07 * sibling_index + 0.01 * parent.depth,
                retry_feedback=retry_feedback,
                min_length_ratio=args.min_rule_length_ratio,
                max_length_ratio=args.max_rule_length_ratio,
                task_definition=task_context,
            )
            candidate_rules, operations, validation = validate_rule_rewrite(
                parent.rules_text,
                raw_delta,
                min_length_ratio=args.min_rule_length_ratio,
                max_length_ratio=args.max_rule_length_ratio,
            )
            if candidate_rules and any(
                rules_hash(candidate_rules) == rules_hash(node.rules_text)
                for node in nodes.values()
            ):
                candidate_rules = ""
                validation = "duplicate_tree_prompt"
            generation_attempts.append(
                {
                    "attempt": generation_attempt,
                    "validation": validation,
                    "raw_delta": raw_delta,
                }
            )
            if candidate_rules:
                break
            retry_feedback = validation

        if not candidate_rules:
            failed = {
                "status": "invalid",
                "expansion_attempt": expansion_attempt,
                "parent_id": parent.node_id,
                "selection_path": selection_path,
                "uct_decisions": uct_decisions,
                "validation": validation,
                "generation_attempts": generation_attempts,
            }
            expansions.append(failed)
            write_json(out_dir / ("failed_expansion_%02d.json" % expansion_attempt), failed)
            continue

        valid_expansions += 1
        node_id = "node_%02d" % valid_expansions
        node_dir = nodes_dir / node_id
        node_dir.mkdir(parents=True, exist_ok=True)
        rules_path = node_dir / "rules.txt"
        write_text(rules_path, candidate_rules)
        write_json(node_dir / "feedback_manifest.json", manifest)
        print("[UCT] evaluating %s on P1-dev" % node_id, flush=True)
        dev_metrics, dev_badcases, dev_results, _ = optimizer.run_eval_collect_badcases(
            dev_data, candidate_rules
        )
        selection_metrics = dev_metrics
        if args.reward_evaluation == "v1_holdout":
            print("[UCT] scoring %s on V1 selection set" % node_id, flush=True)
            selection_metrics, _, _, _ = optimizer.run_eval_collect_badcases(
                holdout_data, candidate_rules
            )
            write_json(node_dir / "v1_selection_metrics.json", selection_metrics)
        reward = selection_score(selection_metrics)
        p1_diagnostic_reward = selection_score(dev_metrics)
        corrected, regressed = compare_outcomes(parent.dev_results, dev_results)
        child = UCTNode(
            node_id=node_id,
            parent_id=parent.node_id,
            depth=parent.depth + 1,
            rules_text=candidate_rules,
            rules_path=str(rules_path),
            dev_metrics=dev_metrics,
            selection_metrics=selection_metrics,
            reward=reward,
            dev_badcases=list(dev_badcases),
            dev_results=list(dev_results),
        )
        nodes[node_id] = child
        parent.children.append(node_id)
        backpropagate(
            nodes,
            list(selection_path) + [node_id],
            reward,
            metrics=selection_metrics,
        )
        frontier_after_expansion = precision_recall_frontier(list(nodes.values()))

        artifact = {
            "status": "evaluated",
            "expansion": valid_expansions,
            "expansion_attempt": expansion_attempt,
            "node": child.to_dict(),
            "selection_path": selection_path,
            "uct_decisions": uct_decisions,
            "parent_reward": round(parent.reward, 8),
            "reward_gain_vs_parent": round(reward - parent.reward, 8),
            "selection_dataset": args.reward_evaluation,
            "selection_metrics": selection_metrics,
            "corrected_count": len(corrected),
            "regressed_count": len(regressed),
            "corrected_query_hashes": query_hashes(corrected),
            "regressed_query_hashes": query_hashes(regressed),
            "feedback_mode": args.feedback_mode,
            "feedback_bucket_counts": manifest.get("bucket_counts", {}),
            "diagnostic": diagnostic,
            "hypothesis_verification": verification,
            "pareto_frontier_after_expansion": [
                node.node_id for node in frontier_after_expansion
            ],
            "local_reflections": local_reflections,
            "reflection": reflection,
            "generation_attempts": generation_attempts,
            "operations": [vars(operation) for operation in operations],
        }
        if diagnostic:
            artifact["diagnostic_action_updates"] = update_diagnostic_action_memory(
                diagnostic_action_memory,
                diagnostic,
                verification,
                reward_gain=p1_diagnostic_reward - selection_score(parent.dev_metrics),
            )
        write_json(node_dir / "artifact.json", artifact)
        expansions.append(artifact)
        experience_entry = {
            "candidate_id": node_id,
            "parent_id": parent.node_id,
            "status": "evaluated",
            "corrected_count": len(corrected),
            "regressed_count": len(regressed),
            "precision": dev_metrics.get("binary_precision"),
            "recall": dev_metrics.get("binary_recall"),
            "f1": dev_metrics.get("binary_f1"),
        }
        if diagnostic:
            experience_entry.update(
                {
                    "hypothesis": diagnostic.get("plan", {}).get("hypothesis", ""),
                    "diagnostic_clusters": diagnostic.get("executed_cluster_ids", []),
                    "hypothesis_supported": bool(verification.get("supported")),
                }
            )
        if args.search_mode == "pareto":
            experience_entry["pareto_frontier"] = node_id in {
                value.node_id for value in frontier_after_expansion
            }
        else:
            experience_entry["reward"] = round(p1_diagnostic_reward, 8)
        experience.append(experience_entry)
        write_json(out_dir / "search_tree.json", tree_payload(nodes, root.node_id))
        write_json(out_dir / "search_trace.json", expansions)
        print(
            "[UCT] %s reward=%.6f P=%.4f R=%.4f FP=%s visits=%s"
            % (
                node_id,
                reward,
                float(selection_metrics.get("binary_precision", 0.0)),
                float(selection_metrics.get("binary_recall", 0.0)),
                selection_metrics.get("fp"),
                {key: node.visit_count for key, node in sorted(nodes.items())},
            ),
            flush=True,
        )

    if valid_expansions < args.expansion_budget:
        raise RuntimeError(
            "only %d/%d valid UCT nodes were generated"
            % (valid_expansions, args.expansion_budget)
        )

    frontier = precision_recall_frontier(list(nodes.values()))
    pareto_recall_floor = None
    pareto_constraint_satisfied = None
    if args.search_mode == "pareto":
        if args.pareto_deployment_selection == "weighted_utility":
            selected = select_weighted_deployment_node(frontier)
            pareto_constraint_satisfied = None
        else:
            selected, pareto_recall_floor, pareto_constraint_satisfied = (
                select_pareto_deployment_node(
                    frontier,
                    root_recall=float(root.dev_metrics.get("binary_recall", 0.0)),
                    minimum_recall=args.pareto_min_recall,
                    max_recall_drop=args.pareto_max_recall_drop,
                )
            )
    else:
        selected = max(
            nodes.values(),
            key=lambda node: (node.reward, -node.depth, node.node_id),
        )

    frontier_dir = out_dir / "pareto_frontier"
    frontier_dir.mkdir(parents=True, exist_ok=True)
    frontier_payload = []
    for node in frontier:
        frontier_rules_path = frontier_dir / (node.node_id + ".txt")
        write_text(frontier_rules_path, node.rules_text)
        frontier_payload.append(
            {
                **node.to_dict(),
                "frontier_rules_path": str(frontier_rules_path),
                "meets_recall_constraint": (
                    float(node.dev_metrics.get("binary_recall", 0.0))
                    >= pareto_recall_floor
                    if pareto_recall_floor is not None
                    else None
                ),
            }
        )
    write_json(
        out_dir / "pareto_frontier.json",
        {
            "axes": ["binary_precision", "binary_recall"],
            "node_count": len(frontier),
            "recall_floor": pareto_recall_floor,
            "constraint_satisfied": pareto_constraint_satisfied,
            "selected_node_id": selected.node_id,
            "nodes": frontier_payload,
        },
    )
    write_text(out_dir / "selected_rules.txt", selected.rules_text)
    print("[UCT] selected=%s; V1 holdout evaluation" % selected.node_id, flush=True)
    holdout_metrics, holdout_badcases, holdout_results, _ = (
        optimizer.run_eval_collect_badcases(holdout_data, selected.rules_text)
    )
    write_json(out_dir / "holdout_badcases.json", holdout_badcases)
    write_json(out_dir / "holdout_predictions.json", holdout_results)

    reference = read_json(args.reference_summary, {})
    baseline_holdout = root_holdout_metrics or reference.get("baseline_holdout_metrics", {})
    greedy_dev = reference.get("selected_dev_metrics", {})
    greedy_holdout = reference.get("selected_holdout_metrics", {})
    final = {
        "workflow": "pareto_uct_prompt_tree_search" if args.search_mode == "pareto" else "uct_prompt_tree_search",
        "version": "v2_pareto_p1_uct" if args.search_mode == "pareto" else "v1_fixed_budget_p1_uct",
        "task": task.name,
        "data_split": {
            "opt_train": len(source_data),
            "dev": len(dev_data),
            "holdout": len(holdout_data),
            "source_input": args.source_input,
            "dev_input": args.dev_input,
            "holdout_input": args.holdout_input,
        },
        "search": {
            "expansion_budget": args.expansion_budget,
            "valid_expansions": valid_expansions,
            "max_children": args.max_children,
            "max_depth": args.max_depth,
            "exploration": args.exploration,
            "selection": "Pareto-UCB" if args.search_mode == "pareto" else "UCT",
            "expansion": "one LLM-rewritten child",
            "simulation": (
                "fixed P1-dev value evaluation"
                if args.reward_evaluation == "p1_dev"
                else "fixed V1 metric-only reward evaluation"
            ),
            "reward_evaluation": args.reward_evaluation,
            "root_holdout_evaluated_final_only": args.evaluate_root_holdout,
            "backpropagation": (
                "mean terminal precision/recall vector"
                if args.search_mode == "pareto"
                else "mean terminal reward"
            ),
            "task_context_report": task_context_report,
            "feedback_mode": args.feedback_mode,
            "diagnostic": {
                "cluster_discovery": "automatic text-fragment and sequence-shape cohorts",
                "selection": "LLM selects cohort IDs and generic contrast retrieval",
                "holdout_used_for_feedback": False,
                "holdout_used_for_reward": args.reward_evaluation == "v1_holdout",
                "feedback_scope": args.diagnostic_feedback_scope,
                "required_error_types": (
                    ["FP", "FN"]
                    if args.diagnostic_required_error_types == "fp_fn"
                    else []
                ),
            } if args.feedback_mode == "autonomous_diagnostic" else None,
        },
        "selection_objective": {
            **objective,
            "role": "diagnostic_only" if args.search_mode == "pareto" else "tree_and_final_selection",
        },
        "pareto_selection": {
            "enabled": args.search_mode == "pareto",
            "axes": ["binary_precision", "binary_recall"],
            "frontier_node_ids": [node.node_id for node in frontier],
            "minimum_recall": args.pareto_min_recall,
            "max_recall_drop_vs_root": args.pareto_max_recall_drop,
            "effective_recall_floor": pareto_recall_floor,
            "constraint_satisfied": pareto_constraint_satisfied,
            "policy": (
                "maximize weighted precision/recall/FP utility on the frontier without a recall gate"
                if args.pareto_deployment_selection == "weighted_utility"
                else "maximize precision on the frontier subject to recall floor"
            ),
        },
        "root": root.to_dict(),
        "selected_node": selected.to_dict(),
        "tree": tree_payload(nodes, root.node_id),
        "expansions": expansions,
        "selected_dev_metrics": selected.dev_metrics,
        "selected_selection_metrics": selected.selection_metrics,
        "selected_holdout_metrics": holdout_metrics,
        "baseline_holdout_metrics": baseline_holdout,
        "reference_greedy_dev_metrics": greedy_dev,
        "reference_greedy_holdout_metrics": greedy_holdout,
        "dev_reward_gain_vs_root": (
            None
            if args.search_mode == "pareto"
            else round(selected.reward - root.reward, 8)
        ),
        "holdout_delta_vs_baseline": {
            key: round(
                float(holdout_metrics.get(key, 0.0))
                - float(baseline_holdout.get(key, 0.0)),
                6,
            )
            for key in ("binary_precision", "binary_recall", "binary_f1")
        },
        "holdout_delta_vs_reference_greedy": {
            key: round(
                float(holdout_metrics.get(key, 0.0))
                - float(greedy_holdout.get(key, 0.0)),
                6,
            )
            for key in ("binary_precision", "binary_recall", "binary_f1")
        },
        "elapsed_sec": round(time.time() - started, 2),
        "selected_rules_path": str(out_dir / "selected_rules.txt"),
    }
    write_json(out_dir / "search_tree.json", tree_payload(nodes, root.node_id))
    write_json(out_dir / "search_trace.json", expansions)
    write_json(out_dir / "final_summary.json", final)
    print(json.dumps(final, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
