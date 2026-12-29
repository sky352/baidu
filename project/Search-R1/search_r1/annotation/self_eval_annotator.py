"""
Self-evaluation annotation pipeline.

Runs LLM-as-a-Judge on search trajectories to label each retrieval step
as helpful, redundant, or harmful. Supports both local models (via vLLM/HF)
and API-based models.

Usage:
    python -m search_r1.annotation.self_eval_annotator \
        --trajectories experiments/diagnostic/trajectories.jsonl \
        --output data/annotations/self_eval_annotations.jsonl \
        --model_path /home/qianxiyu/models/Qwen3.5-35B-A3B \
        --batch_size 8
"""

import argparse
import json
import re
import os
import time
from pathlib import Path
from dataclasses import dataclass

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from search_r1.annotation.self_eval_prompt import (
    SELF_EVAL_SYSTEM_PROMPT,
    build_few_shot_prompt,
)


@dataclass
class StepAnnotation:
    question: str
    step_idx: int
    search_query: str
    classification: str  # helpful / redundant / harmful
    confidence: float
    score: float
    raw_response: str

    def to_dict(self):
        return {
            "question": self.question,
            "step_idx": self.step_idx,
            "search_query": self.search_query,
            "classification": self.classification,
            "confidence": self.confidence,
            "score": self.score,
            "raw_response": self.raw_response,
        }


def parse_eval_response(response: str) -> dict:
    """Parse the structured evaluation response from the judge model."""
    result = {
        "classification": "redundant",
        "confidence": 0.5,
        "score": 0.0,
        "parse_success": False,
    }

    # Extract classification
    cls_match = re.search(
        r"Classification:\s*(helpful|redundant|harmful)", response, re.IGNORECASE
    )
    if cls_match:
        result["classification"] = cls_match.group(1).lower()

    # Extract confidence
    conf_match = re.search(r"Confidence:\s*([\d.]+)", response)
    if conf_match:
        try:
            result["confidence"] = max(0.0, min(1.0, float(conf_match.group(1))))
        except ValueError:
            pass

    # Extract score
    score_match = re.search(r"Score:\s*(-?[\d.]+)", response)
    if score_match:
        try:
            result["score"] = max(-1.0, min(1.0, float(score_match.group(1))))
        except ValueError:
            pass

    result["parse_success"] = cls_match is not None
    return result


def extract_search_steps(trajectory: dict) -> list[tuple[int, dict]]:
    """Extract search steps from a trajectory, along with trajectory prefix."""
    steps = trajectory.get("steps", [])
    search_steps = []
    for i, step in enumerate(steps):
        if step.get("action") == "search" or step.get("type") == "search":
            prefix = steps[: i + 1]
            search_steps.append((i, step, prefix))
    return search_steps


class SelfEvalAnnotator:
    """Annotates search step quality using a judge LLM."""

    def __init__(self, model_path: str, max_new_tokens: int = 512, temperature: float = 0.1):
        print(f"Loading judge model from {model_path}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
        )
        self.model.eval()
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature

    @torch.no_grad()
    def evaluate_step(
        self, question: str, trajectory_prefix: list[dict], step_to_eval: dict
    ) -> dict:
        """Evaluate a single search step."""
        user_prompt = build_few_shot_prompt(question, trajectory_prefix, step_to_eval)

        messages = [
            {"role": "system", "content": SELF_EVAL_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]

        if self.tokenizer.chat_template:
            text = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            text = f"{SELF_EVAL_SYSTEM_PROMPT}\n\n{user_prompt}"

        input_ids = self.tokenizer.encode(text, return_tensors="pt").to(self.model.device)

        outputs = self.model.generate(
            input_ids,
            max_new_tokens=self.max_new_tokens,
            do_sample=self.temperature > 0,
            temperature=self.temperature if self.temperature > 0 else 1.0,
            pad_token_id=self.tokenizer.eos_token_id,
        )

        generated = outputs[0][input_ids.shape[1] :]
        response = self.tokenizer.decode(generated, skip_special_tokens=True)

        parsed = parse_eval_response(response)
        parsed["raw_response"] = response
        return parsed

    def annotate_trajectory(self, trajectory: dict) -> list[StepAnnotation]:
        """Annotate all search steps in a trajectory."""
        question = trajectory.get("question", "")
        search_steps = extract_search_steps(trajectory)
        annotations = []

        for step_idx, step, prefix in search_steps:
            parsed = self.evaluate_step(question, prefix, step)
            ann = StepAnnotation(
                question=question,
                step_idx=step_idx,
                search_query=step.get("search_query", step.get("content", "")),
                classification=parsed["classification"],
                confidence=parsed["confidence"],
                score=parsed["score"],
                raw_response=parsed["raw_response"],
            )
            annotations.append(ann)

        return annotations


def main():
    parser = argparse.ArgumentParser(description="Self-evaluation annotation for search steps")
    parser.add_argument(
        "--trajectories", type=str, required=True, help="Path to trajectories JSONL"
    )
    parser.add_argument(
        "--output", type=str, required=True, help="Output path for annotations JSONL"
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default="/home/qianxiyu/models/Qwen3.5-35B-A3B",
        help="Path to judge model",
    )
    parser.add_argument("--max_samples", type=int, default=-1, help="Max trajectories to annotate")
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.1)
    args = parser.parse_args()

    # Load trajectories
    trajectories = []
    with open(args.trajectories) as f:
        for line in f:
            if line.strip():
                trajectories.append(json.loads(line))
    if args.max_samples > 0:
        trajectories = trajectories[: args.max_samples]
    print(f"Loaded {len(trajectories)} trajectories")

    annotator = SelfEvalAnnotator(
        model_path=args.model_path,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    total_annotations = 0
    class_counts = {"helpful": 0, "redundant": 0, "harmful": 0}
    start_time = time.time()

    with open(output_path, "w") as f:
        for idx, traj in enumerate(trajectories):
            annotations = annotator.annotate_trajectory(traj)
            for ann in annotations:
                f.write(json.dumps(ann.to_dict(), ensure_ascii=False) + "\n")
                class_counts[ann.classification] += 1
                total_annotations += 1
            f.flush()

            if (idx + 1) % 10 == 0:
                elapsed = time.time() - start_time
                avg = elapsed / (idx + 1)
                eta = avg * (len(trajectories) - idx - 1)
                print(
                    f"[{idx+1}/{len(trajectories)}] "
                    f"annotations={total_annotations} | "
                    f"helpful={class_counts['helpful']} "
                    f"redundant={class_counts['redundant']} "
                    f"harmful={class_counts['harmful']} | "
                    f"ETA {eta/60:.1f}min"
                )

    print(f"\nDone. Saved {total_annotations} annotations to {output_path}")
    print(f"Distribution: {class_counts}")


if __name__ == "__main__":
    main()
