"""
Cost-aware reward scoring for scientific search.

Extends the standard EM reward with:
1. Process reward from PRM (per-step search quality)
2. Cost penalty (search rounds, docs accessed, reasoning tokens)

Used by the modified RewardManager in main_ppo_scientific.py.
"""

import re
import string
import random
import torch
import numpy as np


def normalize_answer(s):
    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)
    def white_space_fix(text):
        return " ".join(text.split())
    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)
    return white_space_fix(remove_articles(remove_punc(s.lower())))


def em_check(prediction, golden_answers):
    if isinstance(golden_answers, str):
        golden_answers = [golden_answers]
    norm_pred = normalize_answer(prediction)
    return any(normalize_answer(ga) == norm_pred for ga in golden_answers)


def f1_score(prediction, golden_answers):
    """Token-level F1 between prediction and best matching golden answer."""
    if isinstance(golden_answers, str):
        golden_answers = [golden_answers]
    pred_tokens = normalize_answer(prediction).split()
    best_f1 = 0.0
    for ga in golden_answers:
        ga_tokens = normalize_answer(ga).split()
        common = set(pred_tokens) & set(ga_tokens)
        if not common:
            continue
        precision = len(common) / len(pred_tokens) if pred_tokens else 0
        recall = len(common) / len(ga_tokens) if ga_tokens else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        best_f1 = max(best_f1, f1)
    return best_f1


def extract_answer(solution_str):
    """Extract answer from <answer>...</answer> tags."""
    pattern = r'<answer>(.*?)</answer>'
    matches = list(re.finditer(pattern, solution_str, re.DOTALL))
    if len(matches) <= 1:
        return None
    return matches[-1].group(1).strip()


def count_search_steps(solution_str):
    """Count number of search invocations in the trajectory."""
    return len(re.findall(r'<search>.*?</search>', solution_str, re.DOTALL))


def count_information_blocks(solution_str):
    """Count number of retrieved document blocks."""
    return len(re.findall(r'<information>.*?</information>', solution_str, re.DOTALL))


def count_reasoning_tokens(solution_str, tokenizer=None):
    """Count reasoning tokens (approximate by character count / 4 if no tokenizer)."""
    if tokenizer:
        return len(tokenizer.encode(solution_str))
    return len(solution_str) // 4


def compute_cost(solution_str, w_search=0.1, w_docs=0.05, w_tokens=0.001, tokenizer=None):
    """Compute the search cost of a trajectory.

    Args:
        solution_str: Full trajectory string.
        w_search: Weight for number of search calls.
        w_docs: Weight for number of document blocks.
        w_tokens: Weight for reasoning token count.

    Returns:
        cost (float), cost_breakdown (dict)
    """
    n_search = count_search_steps(solution_str)
    n_docs = count_information_blocks(solution_str)
    n_tokens = count_reasoning_tokens(solution_str, tokenizer)

    cost = w_search * n_search + w_docs * n_docs + w_tokens * n_tokens

    return cost, {
        "n_search": n_search,
        "n_docs": n_docs,
        "n_tokens": n_tokens,
        "cost": cost,
    }


def compute_score_cost_aware(
    solution_str,
    ground_truth,
    prm_scores=None,
    alpha=0.3,
    lambda_cost=0.1,
    w_search=0.1,
    w_docs=0.05,
    w_tokens=0.001,
    format_score=0.0,
    tokenizer=None,
):
    """Compute the cost-aware composite reward.

    R(τ) = R_outcome + α * R_process - λ * C(τ)

    Args:
        solution_str: Full trajectory string.
        ground_truth: Dict with 'target' key containing golden answers.
        prm_scores: List of PRM scores for each search step, or None.
        alpha: Weight for process reward.
        lambda_cost: Lagrangian multiplier for cost penalty.
        w_search, w_docs, w_tokens: Cost component weights.
        format_score: Score for correct format but wrong answer.
        tokenizer: Optional tokenizer for token counting.

    Returns:
        composite_score (float), breakdown (dict)
    """
    answer = extract_answer(solution_str)

    # Outcome reward
    if answer is None:
        r_outcome = 0.0
    elif em_check(answer, ground_truth['target']):
        r_outcome = 1.0
    else:
        f1 = f1_score(answer, ground_truth['target'])
        r_outcome = max(format_score, f1)

    # Process reward
    if prm_scores and len(prm_scores) > 0:
        r_process = np.mean(prm_scores)
    else:
        r_process = 0.0

    # Cost
    cost, cost_breakdown = compute_cost(
        solution_str, w_search=w_search, w_docs=w_docs, w_tokens=w_tokens, tokenizer=tokenizer
    )

    # Composite reward
    composite = r_outcome + alpha * r_process - lambda_cost * cost

    do_print = random.randint(1, 128) == 1
    if do_print:
        print(f"[CostAware] outcome={r_outcome:.3f} process={r_process:.3f} "
              f"cost={cost:.3f} composite={composite:.3f} "
              f"searches={cost_breakdown['n_search']} docs={cost_breakdown['n_docs']}")

    return composite, {
        "r_outcome": r_outcome,
        "r_process": r_process,
        "cost": cost,
        "composite": composite,
        **cost_breakdown,
    }
