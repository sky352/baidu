"""
Self-evaluation prompts for retrieval step quality annotation.

Uses LLM-as-a-Judge to assess whether each search step in a trajectory
is helpful, redundant, or harmful to the final answer.
"""

SELF_EVAL_SYSTEM_PROMPT = """You are an expert evaluator for scientific literature search agents. \
Your task is to assess whether a specific search step in a multi-step retrieval trajectory \
contributes positively to answering the given question.

You must evaluate the search step along four dimensions:
1. Query Relevance: How well does the search query relate to the original question?
2. Information Gain: Does the retrieved content provide new information not already available from previous steps?
3. Evidence Quality: Is the retrieved content reliable and directly relevant to answering the question?
4. Distraction Risk: Could the retrieved content mislead the reasoning process?

Based on your analysis, classify the search step into one of three categories:
- helpful: The step provides critical evidence that advances toward the correct answer.
- redundant: The step does not add meaningful new information.
- harmful: The step introduces misleading or distracting information.

You must output your evaluation in the following exact format:
Analysis: <your reasoning>
Classification: <helpful/redundant/harmful>
Confidence: <a float between 0.0 and 1.0>
Score: <a float between -1.0 and 1.0, positive means positive contribution>"""


def build_self_eval_prompt(question: str, trajectory_prefix: list[dict], step_to_eval: dict) -> str:
    """Build the self-evaluation prompt for a single search step.

    Args:
        question: The original question.
        trajectory_prefix: List of steps before and including the step to evaluate.
            Each step is a dict with keys: 'type' ('think'/'search'), 'content',
            and optionally 'search_query', 'search_results'.
        step_to_eval: The specific search step to evaluate.

    Returns:
        The formatted evaluation prompt string.
    """
    parts = [f"## Question\n{question}\n"]

    parts.append("## Retrieval Trajectory (up to the step being evaluated)\n")
    for i, step in enumerate(trajectory_prefix):
        step_type = step.get("type", "unknown")
        if step_type == "think":
            parts.append(f"Step {i+1} [Think]: {step['content'][:500]}")
        elif step_type == "search":
            query = step.get("search_query", step.get("content", ""))
            results_summary = step.get("search_results", "")
            if isinstance(results_summary, list):
                results_summary = "\n".join(
                    f"  - Doc {j+1}: {doc[:300]}" for j, doc in enumerate(results_summary[:5])
                )
            elif len(results_summary) > 1500:
                results_summary = results_summary[:1500] + "..."
            parts.append(f"Step {i+1} [Search]: query=\"{query}\"")
            parts.append(f"  Retrieved:\n{results_summary}")
        parts.append("")

    eval_query = step_to_eval.get("search_query", step_to_eval.get("content", ""))
    eval_results = step_to_eval.get("search_results", "")
    if isinstance(eval_results, list):
        eval_results = "\n".join(
            f"  - Doc {j+1}: {doc[:300]}" for j, doc in enumerate(eval_results[:5])
        )

    parts.append(f"## Step to Evaluate")
    parts.append(f"Search query: \"{eval_query}\"")
    parts.append(f"Retrieved content:\n{eval_results}")
    parts.append("")
    parts.append(
        "## Please evaluate this search step's contribution to answering the question. "
        "Follow the output format strictly."
    )

    return "\n".join(parts)


FEW_SHOT_EXAMPLES = [
    {
        "question": "What is the mechanism of action of pembrolizumab?",
        "step_description": "Search: 'pembrolizumab mechanism PD-1' -> Returns paper about PD-1/PD-L1 checkpoint blockade",
        "evaluation": (
            "Analysis: The search query directly targets the mechanism of action of pembrolizumab. "
            "The retrieved paper discusses PD-1/PD-L1 checkpoint blockade, which is the core mechanism. "
            "This provides essential evidence for answering the question.\n"
            "Classification: helpful\n"
            "Confidence: 0.95\n"
            "Score: 0.85"
        ),
    },
    {
        "question": "What is the mechanism of action of pembrolizumab?",
        "step_description": "Search: 'pembrolizumab FDA approval history' -> Returns paper about FDA approval timeline",
        "evaluation": (
            "Analysis: The search query asks about FDA approval, which is not related to the mechanism "
            "of action. While the retrieved content is factually correct, it does not advance the "
            "reasoning toward answering the mechanism question. This is a wasted retrieval step.\n"
            "Classification: redundant\n"
            "Confidence: 0.90\n"
            "Score: 0.0"
        ),
    },
    {
        "question": "What protein does imatinib primarily inhibit?",
        "step_description": "Search: 'imatinib inhibitor targets' -> Returns paper about multi-kinase inhibitors mentioning several unrelated kinases",
        "evaluation": (
            "Analysis: While the query is relevant, the retrieved paper focuses on multi-kinase "
            "inhibitors broadly and mentions several kinases that imatinib does NOT primarily target. "
            "This could mislead the model into naming the wrong protein. The primary target (BCR-ABL) "
            "is buried among distractors.\n"
            "Classification: harmful\n"
            "Confidence: 0.75\n"
            "Score: -0.4"
        ),
    },
]


def build_few_shot_prompt(question: str, trajectory_prefix: list[dict], step_to_eval: dict) -> str:
    """Build the evaluation prompt with few-shot examples prepended."""
    few_shot_parts = ["## Examples\n"]
    for ex in FEW_SHOT_EXAMPLES:
        few_shot_parts.append(f"Question: {ex['question']}")
        few_shot_parts.append(f"Step: {ex['step_description']}")
        few_shot_parts.append(f"Evaluation:\n{ex['evaluation']}\n")

    few_shot_parts.append("---\n## Now evaluate the following:\n")
    main_prompt = build_self_eval_prompt(question, trajectory_prefix, step_to_eval)

    return "\n".join(few_shot_parts) + main_prompt
