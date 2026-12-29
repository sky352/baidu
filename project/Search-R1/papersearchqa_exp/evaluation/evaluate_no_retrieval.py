#!/usr/bin/env python
"""No-retrieval baseline evaluation using vLLM for fast inference."""
import argparse
import json
import re
import time
from pathlib import Path

import pandas as pd

from papersearchqa_exp.utils.inference_backends import GenerationBackend
from papersearchqa_exp.utils.metrics_utils import (
    compute_cost,
    compute_efficiency,
    compute_generated_tokens,
    compute_reasoning_tokens,
    em_check,
    f1_score,
)


def get_answer(text: str):
    pattern = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
    matches = pattern.findall(text)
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


def build_prompt(question: str):
    return (
        "Answer the following biomedical question using only your internal knowledge. "
        "Do not use any search tool or external information. "
        "Reason briefly inside <think> and then give the final answer inside <answer> and </answer>. "
        f"Question: {question}\n"
    )


def main():
    parser = argparse.ArgumentParser(description="Evaluate no-retrieval baseline")
    parser.add_argument("--model_path", type=str, default="/ssd3/qianxiyu/models/Qwen2.5-7B-Instruct")
    parser.add_argument("--data_path", type=str, default="/ssd3/qianxiyu/data/papersearchqa/search_r1_format/test.parquet")
    parser.add_argument("--num_samples", type=int, default=5000)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--backend", type=str, choices=["auto", "vllm", "hf"], default="auto")
    parser.add_argument("--hf_batch_size", type=int, default=4)
    parser.add_argument("--tensor_parallel_size", type=int, default=1)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.9)
    parser.add_argument("--output", type=str, default="/ssd3/qianxiyu/data/papersearchqa/eval/no_retrieval_qwen25_7b_instruct_test.jsonl")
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

    sample_indices, questions, golden_answers_list, prompts = [], [], [], []
    for _, row in df.iterrows():
        question, golden_answers = extract_question_and_answers(row)
        sample_indices.append(int(row["sample_idx"]))
        questions.append(question)
        golden_answers_list.append(golden_answers)
        prompts.append(build_prompt(question))

    print(f"Prepared {len(prompts)} prompts.")

    # --- Init backend ---
    print(f"Loading model from {args.model_path} (backend={args.backend})...")
    generator = GenerationBackend(
        model_path=args.model_path,
        backend=args.backend,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        seed=args.seed,
        max_model_len=2048,
    )
    tokenizer = generator.tokenizer

    # Apply chat template
    chat_prompts = generator.apply_chat_template(prompts)

    # --- Generate all at once ---
    print(f"Running inference with backend={generator.backend}...")
    start_time = time.time()
    outputs = generator.generate(
        chat_prompts,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature if args.temperature > 0 else 0.0,
        batch_size=args.hf_batch_size,
    )
    gen_time = time.time() - start_time
    print(f"Generation done in {gen_time:.1f}s ({len(outputs)/max(gen_time, 1e-6):.1f} samples/sec)")

    # --- Evaluate ---
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    correct_count = 0
    total_f1 = 0.0
    results = []

    with open(output_path, "w") as f:
        for i, output_text in enumerate(outputs):
            final_answer = get_answer(output_text)
            if not final_answer:
                first_line = output_text.strip().splitlines()
                final_answer = first_line[0].strip() if first_line else ""

            is_correct = em_check(final_answer, golden_answers_list[i]) if final_answer else False
            sample_f1 = f1_score(final_answer, golden_answers_list[i]) if final_answer else 0.0
            generated_tokens_count = compute_generated_tokens(output_text, tokenizer)
            reasoning_tokens = compute_reasoning_tokens(output_text, tokenizer)
            cost = compute_cost(
                num_searches=0,
                num_docs_accessed=0,
                reasoning_tokens=reasoning_tokens,
                w_search=args.w_search,
                w_docs=args.w_docs,
                w_reasoning=args.w_reasoning,
            )
            efficiency = compute_efficiency(sample_f1, cost)
            correct_count += int(is_correct)
            total_f1 += sample_f1

            result = {
                "sample_idx": sample_indices[i],
                "question": questions[i],
                "golden_answers": golden_answers_list[i],
                "final_answer": final_answer,
                "is_correct": is_correct,
                "f1": sample_f1,
                "num_searches": 0,
                "num_docs_accessed": 0,
                "generated_tokens": generated_tokens_count,
                "reasoning_tokens": reasoning_tokens,
                "cost": cost,
                "efficiency": efficiency,
                "raw_output": output_text,
            }
            results.append(result)
            f.write(json.dumps(result, ensure_ascii=False) + "\n")

    n = len(results)
    avg_gen_tok = sum(r["generated_tokens"] for r in results) / n
    avg_think_tok = sum(r["reasoning_tokens"] for r in results) / n
    avg_cost = sum(r["cost"] for r in results) / n
    avg_eff = sum(r["efficiency"] for r in results) / n

    print(f"\n{'='*60}")
    print(f"No-Retrieval Baseline Results ({n} samples)")
    print(f"{'='*60}")
    print(f"  EM Accuracy : {correct_count}/{n} ({correct_count/n*100:.2f}%)")
    print(f"  Avg F1      : {total_f1/n*100:.2f}%")
    print(f"  Avg gen tok : {avg_gen_tok:.1f}")
    print(f"  Avg think   : {avg_think_tok:.1f}")
    print(f"  Avg cost    : {avg_cost:.4f}")
    print(f"  Avg effic   : {avg_eff:.4f}")
    print(f"  Throughput  : {n/gen_time:.1f} samples/sec")
    print(f"{'='*60}")
    print(f"Saved results to {output_path}")


if __name__ == "__main__":
    main()
