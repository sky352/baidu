"""
Convert PaperSearchQA dataset to Search-R1 compatible parquet format.

Input: PaperSearchQA parquet from HuggingFace (question, answer, golden_answers, ...)
Output: Search-R1 format parquet (data_source, prompt, ability, reward_model, extra_info)

Usage:
    python scripts/pubmed/convert_papersearchqa.py \
        --input_dir /ssd3/qianxiyu/data/papersearchqa \
        --output_dir /ssd3/qianxiyu/data/papersearchqa/search_r1_format
"""

import argparse
import os
import ast
import pandas as pd
import datasets


SEARCH_PROMPT_TEMPLATE = """Answer the given question based on scientific literature. \
You must conduct reasoning inside <think> and </think> first every time you get new information. \
After reasoning, if you find you lack some knowledge, you can call a search engine by <search> query </search> and it will return the top searched results between <information> and </information>. \
You can search as many times as your want. \
If you find no further external knowledge needed, you can directly provide the answer inside <answer> and </answer>, without detailed illustrations. For example, <answer> Foramen of Monro </answer>. Question: {question}
"""


def convert_split(input_path, output_path, data_source="papersearchqa"):
    """Convert a single split from PaperSearchQA to Search-R1 format."""
    df = pd.read_parquet(input_path)
    print(f"Loaded {len(df)} samples from {input_path}")

    samples = []
    for _, row in df.iterrows():
        question = row["question"].strip()
        if not question.endswith("?"):
            question += "?"

        # Parse golden_answers - could be string repr of list or actual list
        golden_answers = row.get("golden_answers", [row["answer"]])
        if isinstance(golden_answers, str):
            try:
                golden_answers = ast.literal_eval(golden_answers)
            except (ValueError, SyntaxError):
                golden_answers = [golden_answers]
        # Convert numpy array to list if needed
        if hasattr(golden_answers, 'tolist'):
            golden_answers = golden_answers.tolist()
        if not isinstance(golden_answers, list):
            golden_answers = [str(golden_answers)]

        # Ensure primary answer is first
        primary_answer = row["answer"]
        if primary_answer not in golden_answers:
            golden_answers = [primary_answer] + golden_answers

        prompt_text = SEARCH_PROMPT_TEMPLATE.format(question=question)

        sample = {
            "data_source": data_source,
            "prompt": [{"role": "user", "content": prompt_text}],
            "ability": "scientific-search",
            "reward_model": {
                "style": "rule",
                "ground_truth": {"target": golden_answers},
            },
            "extra_info": {
                "split": os.path.basename(input_path).replace(".parquet", ""),
                "index": int(_),
                "pmid": str(row.get("pmid", "")),
                "category": row.get("cat", ""),
                "is_paraphrased": bool(row.get("is_paraphrased", False)),
            },
        }
        samples.append(sample)

    # Save as parquet
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    ds = datasets.Dataset.from_list(samples)
    ds.to_parquet(output_path)
    print(f"Saved {len(samples)} samples to {output_path}")
    return samples


def convert_bioasq(input_path, output_path):
    """Convert BioASQ factoid to Search-R1 format."""
    df = pd.read_parquet(input_path)
    print(f"Loaded {len(df)} BioASQ samples from {input_path}")

    samples = []
    for _, row in df.iterrows():
        question = row["question"].strip()
        if not question.endswith("?"):
            question += "?"

        golden_answers = row.get("golden_answers", [row["answer"]])
        if isinstance(golden_answers, str):
            try:
                golden_answers = ast.literal_eval(golden_answers)
            except (ValueError, SyntaxError):
                golden_answers = [golden_answers]
        if hasattr(golden_answers, 'tolist'):
            golden_answers = golden_answers.tolist()
        if not isinstance(golden_answers, list):
            golden_answers = [str(golden_answers)]

        primary_answer = row.get("answer", "")
        if primary_answer and primary_answer not in golden_answers:
            golden_answers = [primary_answer] + golden_answers

        prompt_text = SEARCH_PROMPT_TEMPLATE.format(question=question)

        sample = {
            "data_source": "bioasq",
            "prompt": [{"role": "user", "content": prompt_text}],
            "ability": "scientific-search",
            "reward_model": {
                "style": "rule",
                "ground_truth": {"target": golden_answers},
            },
            "extra_info": {
                "split": "test",
                "index": int(_),
                "question_type": row.get("type", "factoid"),
            },
        }
        samples.append(sample)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    ds = datasets.Dataset.from_list(samples)
    ds.to_parquet(output_path)
    print(f"Saved {len(samples)} BioASQ samples to {output_path}")
    return samples


def main():
    parser = argparse.ArgumentParser(description="Convert PaperSearchQA to Search-R1 format")
    parser.add_argument("--input_dir", type=str, default="/ssd3/qianxiyu/data/papersearchqa")
    parser.add_argument("--output_dir", type=str, default="/ssd3/qianxiyu/data/papersearchqa/search_r1_format")
    args = parser.parse_args()

    # Convert PaperSearchQA train/test
    for split in ["train", "test"]:
        input_path = os.path.join(args.input_dir, f"{split}.parquet")
        if os.path.exists(input_path):
            output_path = os.path.join(args.output_dir, f"{split}.parquet")
            convert_split(input_path, output_path, data_source="papersearchqa")

    # Convert BioASQ
    bioasq_path = os.path.join(args.input_dir, "bioasq", "test.parquet")
    if os.path.exists(bioasq_path):
        output_path = os.path.join(args.output_dir, "bioasq_test.parquet")
        convert_bioasq(bioasq_path, output_path)


if __name__ == "__main__":
    main()
