#!/usr/bin/env python
"""Baseline 2: SearchR1 zero-shot evaluation with retrieval, using vLLM."""
import argparse
import json
import re
import time
from pathlib import Path
from typing import List

import pandas as pd
import requests

from papersearchqa_exp.utils.inference_backends import GenerationBackend
from papersearchqa_exp.utils.metrics_utils import (
    compute_cost,
    compute_efficiency,
    compute_generated_tokens,
    compute_reasoning_tokens,
    em_check,
    f1_score,
)

# --------------- prompt / parsing helpers ---------------

SEARCH_PROMPT_TEMPLATE = (
    "Answer the given question based on scientific literature. "
    "You must conduct reasoning inside <think> and </think> first every time you get new information. "
    "After reasoning, if you find you lack some knowledge, you can call a search engine by "
    "<search> query </search> and it will return the top relevant passages. "
    "You can search multiple times if needed. "
    "If you find no more search is needed, you can directly provide the answer inside "
    "<answer> and </answer>, without any extra explanation. "
    "For example, <answer> HER2 (ERBB2) </answer>. Now, please answer the following question: "
    "Question: {question}\n"
)


def get_answer(text: str):
    matches = re.findall(r"<answer>(.*?)</answer>", text, re.DOTALL)
    return matches[-1].strip() if matches else None


def extract_search_query(text: str):
    matches = re.findall(r"<search>(.*?)</search>", text, re.DOTALL)
    return matches[-1].strip() if matches else None


def extract_question_and_answers(row):
    prompt_data = row.get("prompt", [])
    if hasattr(prompt_data, "tolist"):
        prompt_data = prompt_data.tolist()
    if isinstance(prompt_data, str):
        prompt_data = json.loads(prompt_data)
    content = prompt_data[0]["content"] if prompt_data else ""
    q_match = re.search(r"Question:\s*(.+?)$", content, re.DOTALL)
    question = q_match.group(1).strip() if q_match else content.strip()

    reward_model_data = row.get("reward_model", {})
    if isinstance(reward_model_data, str):
        reward_model_data = json.loads(reward_model_data)
    golden_answers = reward_model_data.get("ground_truth", {}).get("target", [])
    if isinstance(golden_answers, str):
        golden_answers = [golden_answers]
    if hasattr(golden_answers, "tolist"):
        golden_answers = golden_answers.tolist()
    return question, golden_answers


# --------------- retrieval ---------------

def retrieve(queries: List[str], retriever_url: str, topk: int = 3) -> List[List[dict]]:
    resp = requests.post(
        f"{retriever_url}/retrieve",
        json={"queries": queries, "topk": topk, "return_scores": True},
        timeout=120,
    )
    resp.raise_for_status()
    # When return_scores=True, each item is [{"document": {...}, "score": ...}, ...]
    raw = resp.json()["result"]
    return [[item["document"] for item in query_results] for query_results in raw]


def format_docs(docs: List[dict]) -> str:
    pieces = []
    for i, doc in enumerate(docs, 1):
        title = doc.get("title", "")
        text = doc.get("text", "")
        contents = doc.get("contents", "")
        if title and text:
            pieces.append(f"Doc {i}: {title}\n{text}")
        elif contents:
            pieces.append(f"Doc {i}: {contents}")
    return "\n".join(pieces)


# --------------- multi-turn search loop ---------------

def run_search_agent(
    generator: GenerationBackend,
    questions: List[str],
    golden_answers_list: List[list],
    retriever_url: str,
    topk: int = 3,
    max_turns: int = 4,
    max_new_tokens: int = 512,
    temperature: float = 0.0,
    hf_batch_size: int = 4,
):
    """Run multi-turn search-reason loop for a batch of questions.

    Key design: we maintain a running text prefix per sample. On turn 0 we apply
    the chat template; on subsequent turns the prefix already contains the full
    chat-template header + all prior model output + <information> blocks, so we
    just keep appending and feed the whole string as a raw prompt to vLLM.
    """
    n = len(questions)

    # Build initial prompts (with chat template applied once)
    user_msgs = [SEARCH_PROMPT_TEMPLATE.format(question=q) for q in questions]
    prefixes: List[str] = generator.apply_chat_template(user_msgs)

    # Track per-sample state
    finished = [False] * n
    full_outputs = [""] * n  # accumulated model-generated text (for metrics)
    num_searches = [0] * n
    num_docs = [0] * n

    for turn in range(max_turns):
        active_indices = [i for i in range(n) if not finished[i]]
        if not active_indices:
            break

        # Feed the running prefix directly (already contains chat header)
        active_prompts = [prefixes[i] for i in active_indices]

        outputs = generator.generate(
            active_prompts,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            stop=["</search>", "</answer>"],
            batch_size=hf_batch_size,
        )

        queries_to_retrieve = {}  # idx -> query
        for j, i in enumerate(active_indices):
            text = outputs[j]
            full_outputs[i] += text
            # Also extend the running prefix so next turn sees everything
            prefixes[i] += text

            answer = get_answer(text)
            if answer is not None:
                finished[i] = True
                continue

            search_query = extract_search_query(text)
            if search_query:
                queries_to_retrieve[i] = search_query
                num_searches[i] += 1
            else:
                finished[i] = True

        # Batch retrieve
        if queries_to_retrieve:
            idx_list = list(queries_to_retrieve.keys())
            query_list = [queries_to_retrieve[i] for i in idx_list]
            try:
                all_docs = retrieve(query_list, retriever_url, topk)
            except Exception as e:
                print(f"  [WARN] Retrieval failed: {e}")
                for i in idx_list:
                    finished[i] = True
                continue

            for j, i in enumerate(idx_list):
                docs = all_docs[j]
                num_docs[i] += len(docs)
                info_text = format_docs(docs)
                info_block = f"\n<information>\n{info_text}\n</information>\n"
                full_outputs[i] += info_block
                prefixes[i] += info_block

        active_count = sum(1 for f in finished if not f)
        print(f"  Turn {turn+1}: {len(queries_to_retrieve)} searches, {active_count} still active")

    return full_outputs, num_searches, num_docs


# --------------- main ---------------

def main():
    parser = argparse.ArgumentParser(description="Baseline 2: SearchR1 + retrieval evaluation")
    parser.add_argument("--model_path", type=str, default="/ssd3/qianxiyu/models/SearchR1-qwen2.5-7b-em-ppo")
    parser.add_argument("--data_path", type=str, default="/ssd3/qianxiyu/data/papersearchqa/search_r1_format/test.parquet")
    parser.add_argument("--retriever_url", type=str, default="http://localhost:8004")
    parser.add_argument("--num_samples", type=int, default=5000)
    parser.add_argument("--batch_size", type=int, default=64, help="Number of questions per batch")
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--max_turns", type=int, default=4)
    parser.add_argument("--topk", type=int, default=3)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--backend", type=str, choices=["auto", "vllm", "hf"], default="auto")
    parser.add_argument("--hf_batch_size", type=int, default=4)
    parser.add_argument("--tensor_parallel_size", type=int, default=1)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.9)
    parser.add_argument("--output", type=str, default="/ssd3/qianxiyu/data/papersearchqa/eval/searchr1_zero_shot_test.jsonl")
    parser.add_argument("--w_search", type=float, default=0.1)
    parser.add_argument("--w_docs", type=float, default=0.05)
    parser.add_argument("--w_reasoning", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # --- Load data ---
    print(f"Loading data from {args.data_path}...")
    df = pd.read_parquet(args.data_path)
    df = df.reset_index().rename(columns={"index": "sample_idx"})
    if args.num_samples < len(df):
        df = df.sample(n=args.num_samples, random_state=args.seed).sort_values("sample_idx").reset_index(drop=True)

    sample_indices, questions, golden_answers_list = [], [], []
    for _, row in df.iterrows():
        q, ga = extract_question_and_answers(row)
        sample_indices.append(int(row["sample_idx"]))
        questions.append(q)
        golden_answers_list.append(ga)
    print(f"Loaded {len(questions)} questions.")

    # --- Init backend ---
    print(f"Loading model from {args.model_path} (backend={args.backend})...")
    generator = GenerationBackend(
        model_path=args.model_path,
        backend=args.backend,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        seed=args.seed,
        max_model_len=4096,
    )
    tokenizer = generator.tokenizer

    # --- Run evaluation in batches ---
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    all_results = []
    correct_count = 0
    total_f1 = 0.0
    start_time = time.time()

    with open(output_path, "w") as f:
        for batch_start in range(0, len(questions), args.batch_size):
            batch_end = min(batch_start + args.batch_size, len(questions))
            batch_q = questions[batch_start:batch_end]
            batch_ga = golden_answers_list[batch_start:batch_end]

            print(f"\nBatch [{batch_start+1}-{batch_end}] / {len(questions)}")

            full_outputs, n_searches, n_docs = run_search_agent(
                generator=generator,
                questions=batch_q,
                golden_answers_list=batch_ga,
                retriever_url=args.retriever_url,
                topk=args.topk,
                max_turns=args.max_turns,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature if args.temperature > 0 else 0.0,
                hf_batch_size=args.hf_batch_size,
            )

            for j in range(len(batch_q)):
                output_text = full_outputs[j]
                final_answer = get_answer(output_text)
                if not final_answer:
                    first_line = output_text.strip().splitlines()
                    final_answer = first_line[0].strip() if first_line else ""

                is_correct = em_check(final_answer, batch_ga[j]) if final_answer else False
                sample_f1 = f1_score(final_answer, batch_ga[j]) if final_answer else 0.0
                generated_tokens_count = compute_generated_tokens(output_text, tokenizer)
                reasoning_tokens = compute_reasoning_tokens(output_text, tokenizer)
                cost = compute_cost(
                    num_searches=n_searches[j],
                    num_docs_accessed=n_docs[j],
                    reasoning_tokens=reasoning_tokens,
                    w_search=args.w_search,
                    w_docs=args.w_docs,
                    w_reasoning=args.w_reasoning,
                )
                efficiency = compute_efficiency(sample_f1, cost)
                correct_count += int(is_correct)
                total_f1 += sample_f1

                result = {
                    "sample_idx": sample_indices[batch_start + j],
                    "question": batch_q[j],
                    "golden_answers": batch_ga[j],
                    "final_answer": final_answer,
                    "is_correct": is_correct,
                    "f1": sample_f1,
                    "num_searches": n_searches[j],
                    "num_docs_accessed": n_docs[j],
                    "generated_tokens": generated_tokens_count,
                    "reasoning_tokens": reasoning_tokens,
                    "cost": cost,
                    "efficiency": efficiency,
                    "raw_output": output_text,
                }
                all_results.append(result)
                f.write(json.dumps(result, ensure_ascii=False) + "\n")
            f.flush()

            processed = len(all_results)
            elapsed = time.time() - start_time
            print(
                f"  Running: EM={correct_count}/{processed} ({correct_count/processed*100:.1f}%) "
                f"F1={total_f1/processed*100:.1f}% "
                f"Avg searches={sum(r['num_searches'] for r in all_results)/processed:.2f} "
                f"({elapsed:.0f}s elapsed)"
            )

    # --- Final summary ---
    n = len(all_results)
    elapsed = time.time() - start_time
    avg_searches = sum(r["num_searches"] for r in all_results) / n
    avg_docs = sum(r["num_docs_accessed"] for r in all_results) / n
    avg_gen_tok = sum(r["generated_tokens"] for r in all_results) / n
    avg_think_tok = sum(r["reasoning_tokens"] for r in all_results) / n
    avg_cost = sum(r["cost"] for r in all_results) / n
    avg_eff = sum(r["efficiency"] for r in all_results) / n

    print(f"\n{'='*60}")
    print(f"SearchR1 Zero-Shot + Retrieval Results ({n} samples)")
    print(f"{'='*60}")
    print(f"  EM Accuracy   : {correct_count}/{n} ({correct_count/n*100:.2f}%)")
    print(f"  Avg F1        : {total_f1/n*100:.2f}%")
    print(f"  Avg searches  : {avg_searches:.2f}")
    print(f"  Avg docs      : {avg_docs:.1f}")
    print(f"  Avg gen tok   : {avg_gen_tok:.1f}")
    print(f"  Avg think tok : {avg_think_tok:.1f}")
    print(f"  Avg cost      : {avg_cost:.4f}")
    print(f"  Avg efficiency: {avg_eff:.4f}")
    print(f"  Total time    : {elapsed:.0f}s ({n/elapsed:.1f} samples/sec)")
    print(f"{'='*60}")
    print(f"Saved results to {output_path}")


if __name__ == "__main__":
    main()
