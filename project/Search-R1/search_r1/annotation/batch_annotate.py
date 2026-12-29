"""
Batch annotation pipeline: applies calibrated self-evaluation to large-scale
trajectory data to produce PRM training datasets.

Usage:
    python -m search_r1.annotation.batch_annotate \
        --trajectories data/trajectories_all.jsonl \
        --calibration_params data/annotations/calibration_params.json \
        --model_path /home/qianxiyu/models/Qwen3.5-35B-A3B \
        --output data/prm_training/prm_train.jsonl \
        --min_confidence 0.7
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from search_r1.annotation.self_eval_annotator import SelfEvalAnnotator, extract_search_steps
from search_r1.annotation.calibration import apply_calibration, LABEL_TO_IDX


def load_calibration(path: str) -> dict:
    with open(path) as f:
        params = json.load(f)
    params["correction_matrix"] = np.array(params["correction_matrix"])
    return params


def main():
    parser = argparse.ArgumentParser(description="Batch self-eval annotation with calibration")
    parser.add_argument("--trajectories", type=str, required=True)
    parser.add_argument("--calibration_params", type=str, required=True)
    parser.add_argument("--model_path", type=str, default="/home/qianxiyu/models/Qwen3.5-35B-A3B")
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--min_confidence", type=float, default=0.7, help="Min calibrated confidence to keep")
    parser.add_argument("--max_samples", type=int, default=-1)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.1)
    args = parser.parse_args()

    # Load calibration params
    cal_params = load_calibration(args.calibration_params)
    temperature = cal_params["temperature"]
    correction_matrix = cal_params["correction_matrix"]
    print(f"Loaded calibration: T={temperature:.3f}, agreement={cal_params.get('agreement_before', 'N/A')}")

    # Load trajectories
    trajectories = []
    with open(args.trajectories) as f:
        for line in f:
            if line.strip():
                trajectories.append(json.loads(line))
    if args.max_samples > 0:
        trajectories = trajectories[: args.max_samples]
    print(f"Loaded {len(trajectories)} trajectories")

    # Init annotator
    annotator = SelfEvalAnnotator(
        model_path=args.model_path,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    kept = 0
    filtered = 0
    class_counts = {"helpful": 0, "redundant": 0, "harmful": 0}
    start_time = time.time()

    with open(output_path, "w") as f:
        for idx, traj in enumerate(trajectories):
            question = traj.get("question", "")
            search_steps = extract_search_steps(traj)

            for step_idx, step, prefix in search_steps:
                # Get raw self-eval
                raw_eval = annotator.evaluate_step(question, prefix, step)

                # Apply calibration
                calibrated = apply_calibration(
                    {
                        "classification": raw_eval["classification"],
                        "confidence": raw_eval["confidence"],
                        "score": raw_eval["score"],
                    },
                    temperature=temperature,
                    correction_matrix=correction_matrix,
                )

                # Filter by confidence
                if calibrated["confidence"] < args.min_confidence:
                    filtered += 1
                    continue

                # Build PRM training sample
                sample = {
                    "question": question,
                    "trajectory_prefix": [
                        {
                            "type": s.get("type", s.get("action", "unknown")),
                            "content": s.get("content", s.get("generated_text", ""))[:1000],
                        }
                        for s in traj.get("steps", [])[: step_idx + 1]
                    ],
                    "step_idx": step_idx,
                    "search_query": step.get("search_query", step.get("content", "")),
                    "label": calibrated["classification"],
                    "score": calibrated["score"],
                    "confidence": calibrated["confidence"],
                }
                f.write(json.dumps(sample, ensure_ascii=False) + "\n")
                class_counts[calibrated["classification"]] += 1
                kept += 1

            if (idx + 1) % 20 == 0:
                elapsed = time.time() - start_time
                avg = elapsed / (idx + 1)
                eta = avg * (len(trajectories) - idx - 1)
                print(
                    f"[{idx+1}/{len(trajectories)}] kept={kept} filtered={filtered} "
                    f"dist={class_counts} | ETA {eta/60:.1f}min"
                )
            f.flush()

    print(f"\nDone. Kept {kept}, filtered {filtered} (below conf {args.min_confidence})")
    print(f"Label distribution: {class_counts}")
    print(f"Output: {output_path}")


if __name__ == "__main__":
    main()
