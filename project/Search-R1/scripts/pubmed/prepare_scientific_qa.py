"""
Process scientific QA datasets into Search-R1 compatible parquet format.

Supports:
- PubMedQA: biomedical yes/no/maybe questions
- BioASQ: biomedical factoid/list/yesno questions
- Custom: load from local JSONL

Output format matches nq_search: parquet with columns
[data_source, prompt, ability, reward_model, extra_info]

Usage:
    python scripts/pubmed/prepare_scientific_qa.py \
        --dataset pubmedqa \
        --output_dir data/pubmedqa

    python scripts/pubmed/prepare_scientific_qa.py \
        --dataset bioasq \
        --bioasq_path /path/to/BioASQ-training.json \
        --output_dir data/bioasq
"""

import argparse
import json
import os
import datasets


SEARCH_PROMPT_TEMPLATE = """Answer the given question based on scientific literature. \
You must conduct reasoning inside <think> and </think> first every time you get new information. \
After reasoning, if you find you lack some knowledge, you can call a search engine by <search> query </search> and it will return the top searched results between <information> and </information>. \
You can search as many times as your want. \
If you find no further external knowledge needed, you can directly provide the answer inside <answer> and </answer>, without detailed illustrations. For example, <answer> The protein is EGFR </answer>. Question: {question}
"""


def make_search_r1_sample(question, golden_answers, data_source, split, idx):
    """Create a single sample in Search-R1 format."""
    prompt_text = SEARCH_PROMPT_TEMPLATE.format(question=question)

    if isinstance(golden_answers, str):
        golden_answers = [golden_answers]

    return {
        "data_source": data_source,
        "prompt": [{"role": "user", "content": prompt_text}],
        "ability": "scientific-reasoning",
        "reward_model": {
            "style": "rule",
            "ground_truth": {"target": golden_answers},
        },
        "extra_info": {
            "split": split,
            "index": idx,
        },
    }


def process_pubmedqa(output_dir):
    """Process PubMedQA dataset."""
    print("Loading PubMedQA from HuggingFace...")
    ds = datasets.load_dataset("qiaojin/PubMedQA", "pqa_labeled", trust_remote_code=True)

    train_samples = []
    test_samples = []

    # PubMedQA labeled split
    for i, item in enumerate(ds["train"]):
        question = item["question"].strip()
        if not question.endswith("?"):
            question += "?"

        # Golden answer is yes/no/maybe + long answer
        final_decision = item.get("final_decision", "")
        long_answer = item.get("long_answer", "")

        golden_answers = []
        if final_decision:
            golden_answers.append(final_decision)
        if long_answer:
            golden_answers.append(long_answer)
        if not golden_answers:
            golden_answers = ["yes"]  # fallback

        sample = make_search_r1_sample(
            question=question,
            golden_answers=golden_answers,
            data_source="pubmedqa",
            split="train" if i < len(ds["train"]) * 0.9 else "test",
            idx=i,
        )

        if i < len(ds["train"]) * 0.9:
            train_samples.append(sample)
        else:
            test_samples.append(sample)

    # Also load pqa_artificial for more training data
    try:
        ds_artificial = datasets.load_dataset("qiaojin/PubMedQA", "pqa_artificial", trust_remote_code=True)
        for i, item in enumerate(ds_artificial["train"]):
            question = item["question"].strip()
            if not question.endswith("?"):
                question += "?"
            final_decision = item.get("final_decision", "")
            long_answer = item.get("long_answer", "")
            golden_answers = []
            if final_decision:
                golden_answers.append(final_decision)
            if long_answer:
                golden_answers.append(long_answer)
            if not golden_answers:
                continue
            sample = make_search_r1_sample(
                question=question,
                golden_answers=golden_answers,
                data_source="pubmedqa",
                split="train",
                idx=len(train_samples),
            )
            train_samples.append(sample)
    except Exception as e:
        print(f"Could not load pqa_artificial: {e}")

    save_parquet(train_samples, test_samples, output_dir)
    return train_samples, test_samples


def process_bioasq(output_dir, bioasq_path=None):
    """Process BioASQ dataset.

    BioASQ data needs to be downloaded manually from http://bioasq.org/
    Expected format: JSON with 'questions' array.
    """
    if bioasq_path and os.path.exists(bioasq_path):
        print(f"Loading BioASQ from {bioasq_path}...")
        with open(bioasq_path) as f:
            data = json.load(f)
        questions = data.get("questions", [])
    else:
        print("BioASQ path not provided. Trying HuggingFace...")
        try:
            ds = datasets.load_dataset("rag-datasets/rag-mini-bioasq", "question-answer-passages",
                                       trust_remote_code=True)
            questions = []
            for item in ds["test"]:
                questions.append({
                    "body": item.get("question", ""),
                    "type": "factoid",
                    "exact_answer": [item.get("answer", "")],
                })
        except Exception as e:
            print(f"Failed to load BioASQ: {e}")
            print("Please download BioASQ manually from http://bioasq.org/")
            return [], []

    train_samples = []
    test_samples = []

    for i, q in enumerate(questions):
        question = q.get("body", "").strip()
        if not question:
            continue
        if not question.endswith("?"):
            question += "?"

        q_type = q.get("type", "factoid")
        exact_answer = q.get("exact_answer", [])

        # Normalize answers
        golden_answers = []
        if isinstance(exact_answer, list):
            for ans in exact_answer:
                if isinstance(ans, list):
                    golden_answers.extend(ans)
                elif isinstance(ans, str):
                    golden_answers.append(ans)
        elif isinstance(exact_answer, str):
            golden_answers = [exact_answer]

        # For yesno questions
        if q_type == "yesno":
            golden_answers = [q.get("exact_answer", "yes")]
            if isinstance(golden_answers[0], list):
                golden_answers = golden_answers[0]

        if not golden_answers:
            continue

        split = "train" if i < len(questions) * 0.8 else "test"
        sample = make_search_r1_sample(
            question=question,
            golden_answers=golden_answers,
            data_source="bioasq",
            split=split,
            idx=i,
        )

        if split == "train":
            train_samples.append(sample)
        else:
            test_samples.append(sample)

    save_parquet(train_samples, test_samples, output_dir)
    return train_samples, test_samples


def save_parquet(train_samples, test_samples, output_dir):
    """Save samples as parquet files."""
    os.makedirs(output_dir, exist_ok=True)

    if train_samples:
        train_ds = datasets.Dataset.from_list(train_samples)
        train_path = os.path.join(output_dir, "train.parquet")
        train_ds.to_parquet(train_path)
        print(f"Saved {len(train_samples)} train samples to {train_path}")

    if test_samples:
        test_ds = datasets.Dataset.from_list(test_samples)
        test_path = os.path.join(output_dir, "test.parquet")
        test_ds.to_parquet(test_path)
        print(f"Saved {len(test_samples)} test samples to {test_path}")


def main():
    parser = argparse.ArgumentParser(description="Prepare scientific QA data")
    parser.add_argument("--dataset", type=str, choices=["pubmedqa", "bioasq", "all"], default="all")
    parser.add_argument("--output_dir", type=str, default="data/scientific_qa")
    parser.add_argument("--bioasq_path", type=str, default=None, help="Path to BioASQ JSON file")
    args = parser.parse_args()

    if args.dataset in ("pubmedqa", "all"):
        pubmedqa_dir = os.path.join(args.output_dir, "pubmedqa") if args.dataset == "all" else args.output_dir
        process_pubmedqa(pubmedqa_dir)

    if args.dataset in ("bioasq", "all"):
        bioasq_dir = os.path.join(args.output_dir, "bioasq") if args.dataset == "all" else args.output_dir
        process_bioasq(bioasq_dir, bioasq_path=args.bioasq_path)


if __name__ == "__main__":
    main()
