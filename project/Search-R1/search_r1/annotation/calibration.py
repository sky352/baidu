"""
Calibration module for aligning self-evaluation annotations with
counterfactual ground truth labels.

Computes confusion matrix between self-eval predictions and counterfactual
labels, then learns a temperature scaling or label-wise calibration to
reduce bias.

Usage:
    python -m search_r1.annotation.calibration \
        --cf_annotations experiments/diagnostic/ablation_results.jsonl \
        --self_eval_annotations data/annotations/self_eval_annotations.jsonl \
        --output data/annotations/calibration_params.json
"""

import argparse
import json
import numpy as np
from pathlib import Path
from collections import Counter
from scipy.optimize import minimize_scalar


# Thresholds for converting counterfactual marginal contribution to labels
CF_HELPFUL_THRESHOLD = 0.05
CF_HARMFUL_THRESHOLD = -0.05


def mc_to_label(marginal_contribution: float) -> str:
    """Convert marginal contribution to category label."""
    if marginal_contribution > CF_HELPFUL_THRESHOLD:
        return "helpful"
    elif marginal_contribution < CF_HARMFUL_THRESHOLD:
        return "harmful"
    else:
        return "redundant"


LABEL_TO_IDX = {"helpful": 0, "redundant": 1, "harmful": 2}
IDX_TO_LABEL = {v: k for k, v in LABEL_TO_IDX.items()}


def load_cf_labels(cf_path: str) -> dict:
    """Load counterfactual ablation results and extract per-step labels.

    Returns: dict mapping (question, step_idx) -> {"label": str, "mc": float}
    """
    labels = {}
    with open(cf_path) as f:
        for line in f:
            if not line.strip():
                continue
            result = json.loads(line)
            question = result["question"]
            for abl in result.get("step_ablations", []):
                key = (question, abl["step_idx"])
                mc = abl["marginal_contribution"]
                labels[key] = {"label": mc_to_label(mc), "mc": mc}
    return labels


def load_self_eval_labels(eval_path: str) -> dict:
    """Load self-evaluation annotations.

    Returns: dict mapping (question, step_idx) -> {"label": str, "confidence": float, "score": float}
    """
    labels = {}
    with open(eval_path) as f:
        for line in f:
            if not line.strip():
                continue
            ann = json.loads(line)
            key = (ann["question"], ann["step_idx"])
            labels[key] = {
                "label": ann["classification"],
                "confidence": ann["confidence"],
                "score": ann["score"],
            }
    return labels


def compute_confusion_matrix(cf_labels: dict, eval_labels: dict) -> np.ndarray:
    """Compute 3x3 confusion matrix: rows=CF truth, cols=self-eval prediction."""
    matrix = np.zeros((3, 3), dtype=int)
    matched = 0
    for key in cf_labels:
        if key not in eval_labels:
            continue
        true_idx = LABEL_TO_IDX[cf_labels[key]["label"]]
        pred_idx = LABEL_TO_IDX[eval_labels[key]["label"]]
        matrix[true_idx, pred_idx] += 1
        matched += 1
    return matrix, matched


def compute_agreement(matrix: np.ndarray) -> float:
    """Compute overall agreement rate from confusion matrix."""
    total = matrix.sum()
    if total == 0:
        return 0.0
    return matrix.trace() / total


def compute_ece(cf_labels: dict, eval_labels: dict, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error."""
    confidences = []
    corrects = []
    for key in cf_labels:
        if key not in eval_labels:
            continue
        conf = eval_labels[key]["confidence"]
        correct = 1.0 if cf_labels[key]["label"] == eval_labels[key]["label"] else 0.0
        confidences.append(conf)
        corrects.append(correct)

    if not confidences:
        return 0.0

    confidences = np.array(confidences)
    corrects = np.array(corrects)

    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (confidences > bin_boundaries[i]) & (confidences <= bin_boundaries[i + 1])
        if mask.sum() == 0:
            continue
        bin_conf = confidences[mask].mean()
        bin_acc = corrects[mask].mean()
        ece += mask.sum() / len(confidences) * abs(bin_acc - bin_conf)
    return ece


def learn_temperature(cf_labels: dict, eval_labels: dict) -> float:
    """Learn temperature scaling parameter via grid search on ECE."""

    def objective(T):
        # Scale confidences by temperature, recompute ECE
        scaled_labels = {}
        for key, val in eval_labels.items():
            scaled = dict(val)
            # Apply temperature scaling to confidence
            raw_conf = val["confidence"]
            # Platt-style: map through sigmoid with temperature
            scaled["confidence"] = 1.0 / (1.0 + np.exp(-np.log(raw_conf / (1 - raw_conf + 1e-8)) / T))
            scaled_labels[key] = scaled
        return compute_ece(cf_labels, scaled_labels)

    result = minimize_scalar(objective, bounds=(0.1, 5.0), method="bounded")
    return result.x


def learn_label_calibration(matrix: np.ndarray) -> np.ndarray:
    """Learn label-wise calibration mapping from confusion matrix.

    Returns a 3x3 row-normalized correction matrix.
    When we predict class j, the corrected probability of true class i is matrix[i,j] / sum(matrix[:,j]).
    """
    col_sums = matrix.sum(axis=0, keepdims=True)
    col_sums = np.maximum(col_sums, 1)  # avoid division by zero
    correction = matrix / col_sums  # P(true=i | pred=j)
    return correction


def apply_calibration(
    annotation: dict, temperature: float, correction_matrix: np.ndarray
) -> dict:
    """Apply calibration to a single self-eval annotation.

    Args:
        annotation: dict with 'classification', 'confidence', 'score'
        temperature: learned temperature parameter
        correction_matrix: 3x3 P(true|pred) matrix

    Returns:
        Calibrated annotation dict with updated classification, confidence, score.
    """
    pred_idx = LABEL_TO_IDX[annotation["classification"]]

    # Get corrected class probabilities
    corrected_probs = correction_matrix[:, pred_idx]

    # Apply temperature to confidence
    raw_conf = annotation["confidence"]
    raw_conf = max(min(raw_conf, 0.999), 0.001)
    logit = np.log(raw_conf / (1 - raw_conf))
    scaled_conf = 1.0 / (1.0 + np.exp(-logit / temperature))

    # Pick the most likely true class
    best_idx = np.argmax(corrected_probs)
    calibrated_label = IDX_TO_LABEL[best_idx]
    calibrated_confidence = scaled_conf * corrected_probs[best_idx]

    # Adjust score based on calibrated label
    if calibrated_label == "helpful":
        calibrated_score = abs(annotation["score"])
    elif calibrated_label == "harmful":
        calibrated_score = -abs(annotation["score"])
    else:
        calibrated_score = 0.0

    return {
        "classification": calibrated_label,
        "confidence": float(calibrated_confidence),
        "score": float(calibrated_score),
        "original_classification": annotation["classification"],
        "original_confidence": annotation["confidence"],
    }


def main():
    parser = argparse.ArgumentParser(description="Calibrate self-eval annotations")
    parser.add_argument("--cf_annotations", type=str, required=True, help="Counterfactual results JSONL")
    parser.add_argument("--self_eval_annotations", type=str, required=True, help="Self-eval annotations JSONL")
    parser.add_argument("--output", type=str, required=True, help="Output calibration params JSON")
    args = parser.parse_args()

    cf_labels = load_cf_labels(args.cf_annotations)
    eval_labels = load_self_eval_labels(args.self_eval_annotations)

    print(f"Counterfactual labels: {len(cf_labels)}")
    print(f"Self-eval labels: {len(eval_labels)}")

    # Compute confusion matrix
    matrix, matched = compute_confusion_matrix(cf_labels, eval_labels)
    print(f"Matched samples: {matched}")
    print(f"\nConfusion Matrix (rows=CF truth, cols=self-eval pred):")
    print(f"{'':>12} {'helpful':>10} {'redundant':>10} {'harmful':>10}")
    for i, label in enumerate(["helpful", "redundant", "harmful"]):
        print(f"{label:>12} {matrix[i,0]:>10} {matrix[i,1]:>10} {matrix[i,2]:>10}")

    # Metrics before calibration
    agreement_before = compute_agreement(matrix)
    ece_before = compute_ece(cf_labels, eval_labels)
    print(f"\nBefore calibration:")
    print(f"  Agreement: {agreement_before:.1%}")
    print(f"  ECE: {ece_before:.3f}")

    # Learn calibration parameters
    temperature = learn_temperature(cf_labels, eval_labels)
    correction_matrix = learn_label_calibration(matrix)
    print(f"\nLearned temperature: {temperature:.3f}")
    print(f"Correction matrix (P(true|pred)):")
    print(correction_matrix)

    # Save calibration params
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    params = {
        "temperature": float(temperature),
        "correction_matrix": correction_matrix.tolist(),
        "confusion_matrix": matrix.tolist(),
        "agreement_before": float(agreement_before),
        "ece_before": float(ece_before),
        "matched_samples": matched,
    }
    with open(output_path, "w") as f:
        json.dump(params, f, indent=2)
    print(f"\nSaved calibration params to {output_path}")


if __name__ == "__main__":
    main()
