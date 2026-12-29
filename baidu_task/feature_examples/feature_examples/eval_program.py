"""Training-only evolution evaluator for the feature_examples task.

This evaluator deliberately scores only the OOF artifacts produced from
tougu_raw_data. It never opens tougu_raw_data_test/label_map.json. The
independent evaluator remains a separate final-champion acceptance step.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


REQUIRED_COLUMNS = ("id", "target")


def _workflow_artifact(artifacts: dict[str, Any] | None, key: str) -> Any:
    if not isinstance(artifacts, dict):
        return None
    value = artifacts.get(key)
    if value is not None:
        return value
    workflow = artifacts.get("workflow")
    if isinstance(workflow, dict):
        return workflow.get(key)
    return None


def _failure(summary: str, artifacts: dict[str, Any] | None = None) -> dict[str, Any]:
    output_artifacts: dict[str, Any] = {"stderr": summary}
    if isinstance(artifacts, dict):
        for key in (
            "selector_manifests",
            "feature_manifests",
            "selector_manifest_path",
            "feature_manifest_path",
        ):
            value = _workflow_artifact(artifacts, key)
            if value is not None:
                output_artifacts[key] = value
        independent_path = _workflow_artifact(
            artifacts, "independent_test_submission_file_path"
        )
        if independent_path is not None:
            output_artifacts["independent_test_submission_file_path"] = str(
                independent_path
            )
    return {
        "status": "validation_failed",
        "summary": summary,
        "score": 0.0,
        "metrics": {},
        "artifacts": output_artifacts,
    }


def _read_prediction_file(path_value: Any, name: str) -> pd.DataFrame:
    if not path_value:
        raise ValueError(f"{name} is required in workflow artifacts")
    path = Path(path_value).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"{name} not found: {path}")
    frame = pd.read_csv(path)
    if list(frame.columns) != list(REQUIRED_COLUMNS):
        raise ValueError(
            f"{name} must contain exactly id,target columns; "
            f"got {list(frame.columns)}"
        )
    if frame.empty:
        raise ValueError(f"{name} is empty")
    if frame["id"].isna().any() or frame["id"].duplicated().any():
        raise ValueError(f"{name} ids must be unique and non-null")
    frame["id"] = frame["id"].astype(str)
    values = pd.to_numeric(frame["target"], errors="coerce").to_numpy(
        dtype=float
    )
    if not np.isfinite(values).all():
        raise ValueError(f"{name} predictions contain NaN or infinity")
    if float(np.ptp(values)) <= 1e-12:
        raise ValueError(f"{name} predictions are near-constant")
    frame["target"] = values
    return frame


def _manifest_payload(record: Any, name: str) -> dict[str, Any]:
    if not isinstance(record, dict):
        raise ValueError(f"{name} must be a dictionary")
    payload = record.get("manifest", record)
    if not isinstance(payload, dict):
        raise ValueError(f"{name} manifest payload must be a dictionary")
    return payload


def _validate_manifest_artifacts(
    artifacts: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    selector_manifests = _workflow_artifact(artifacts, "selector_manifests")
    feature_manifests = _workflow_artifact(artifacts, "feature_manifests")
    selector_path_value = _workflow_artifact(artifacts, "selector_manifest_path")
    feature_path_value = _workflow_artifact(artifacts, "feature_manifest_path")
    if not isinstance(selector_manifests, dict):
        raise ValueError("selector_manifests is required")
    if not isinstance(feature_manifests, dict):
        raise ValueError("feature_manifests is required")
    if not selector_path_value:
        raise ValueError("selector_manifest_path is required")
    if not feature_path_value:
        raise ValueError("feature_manifest_path is required")

    selector_path = Path(selector_path_value).expanduser()
    feature_path = Path(feature_path_value).expanduser()
    if not selector_path.is_file():
        raise FileNotFoundError(f"selector_manifest_path not found: {selector_path}")
    if not feature_path.is_file():
        raise FileNotFoundError(f"feature_manifest_path not found: {feature_path}")
    with selector_path.open("r", encoding="utf-8") as handle:
        if json.load(handle) != selector_manifests:
            raise ValueError("Persisted selector manifests differ from workflow artifacts")
    with feature_path.open("r", encoding="utf-8") as handle:
        if json.load(handle) != feature_manifests:
            raise ValueError("Persisted feature manifests differ from workflow artifacts")

    selector_folds = selector_manifests.get("folds")
    feature_folds = feature_manifests.get("folds")
    if not isinstance(selector_folds, list) or not selector_folds:
        raise ValueError("selector_manifests.folds must be non-empty")
    if not isinstance(feature_folds, list) or len(feature_folds) != len(selector_folds):
        raise ValueError("Feature and selector fold manifest counts must match")

    selectors = [
        _manifest_payload(record, f"selector fold {index}")
        for index, record in enumerate(selector_folds)
    ]
    features = [
        _manifest_payload(record, f"feature fold {index}")
        for index, record in enumerate(feature_folds)
    ]
    final_selector = _manifest_payload(
        selector_manifests.get("final_refit"),
        "final selector",
    )
    final_feature = _manifest_payload(
        feature_manifests.get("final_refit"),
        "final feature",
    )
    selectors.append(final_selector)
    features.append(final_feature)
    source_hashes = {manifest.get("source_hash") for manifest in selectors}
    policy_hashes = {manifest.get("policy_hash") for manifest in selectors}
    if len(source_hashes) != 1 or not next(iter(source_hashes), None):
        raise ValueError("All selector manifests must share one non-empty source_hash")
    if len(policy_hashes) != 1 or not next(iter(policy_hashes), None):
        raise ValueError("All selector manifests must share one non-empty policy_hash")
    for manifest, feature_manifest in zip(selectors, features):
        if manifest.get("uses_labels") is not False:
            raise ValueError("Every selector manifest must report uses_labels=False")
        selected = list(manifest.get("selected_columns", []))
        if len(selected) != int(manifest.get("selected_feature_count", -1)):
            raise ValueError("Selector selected-feature accounting is inconsistent")
        if list(feature_manifest.get("selected_feature_names", [])) != selected:
            raise ValueError(
                "Feature manifest selected_feature_names must match selector columns"
            )

    summary = {
        "fold_count": len(selector_folds),
        "source_hash": final_selector["source_hash"],
        "policy_hash": final_selector["policy_hash"],
        "input_feature_count": int(final_selector["input_feature_count"]),
        "selected_feature_count": int(final_selector["selected_feature_count"]),
        "removed_feature_count": int(final_selector["removed_feature_count"]),
        "fit_rows": int(final_selector["fit_rows"]),
    }
    return selector_manifests, feature_manifests, summary


def _score_oof(
    oof_submission: pd.DataFrame,
    oof_answer: pd.DataFrame,
) -> tuple[float, float]:
    if not oof_submission["id"].equals(oof_answer["id"].astype(str)):
        raise ValueError("OOF submission and answer ids must align row-wise")
    labels = pd.to_numeric(oof_answer["target"], errors="coerce").to_numpy(
        dtype=float
    )
    predictions = oof_submission["target"].to_numpy(dtype=float)
    if not np.isfinite(labels).all():
        raise ValueError("OOF answer contains NaN or infinity")
    if not np.isin(labels, [0.0, 1.0]).all():
        raise ValueError("OOF answer targets must be binary 0/1")
    if np.unique(labels).size < 2:
        raise ValueError("OOF answer must contain both target classes")
    score = float(roc_auc_score(labels, predictions))
    return score, float(np.std(predictions))


def evaluate(
    task_data_path: str,
    best_code_path: str,
    artifacts: dict[str, Any],
) -> dict[str, Any]:
    del task_data_path, best_code_path
    try:
        oof_submission = _read_prediction_file(
            _workflow_artifact(artifacts, "oof_submission_file_path"),
            "oof_submission_file_path",
        )
        oof_answer = _read_prediction_file(
            _workflow_artifact(artifacts, "oof_answer_file_path"),
            "oof_answer_file_path",
        )
        coverage = _workflow_artifact(artifacts, "oof_coverage")
        if isinstance(coverage, bool) or not isinstance(coverage, (int, float)):
            raise ValueError("oof_coverage must be numeric in [0,1]")
        coverage = float(coverage)
        if not 0.0 <= coverage <= 1.0:
            raise ValueError(f"oof_coverage must be in [0,1], got {coverage}")
        if coverage < 1.0:
            raise ValueError(f"OOF coverage is incomplete: {coverage:.6f}")
        if len(oof_submission) != len(oof_answer):
            raise ValueError("OOF submission and answer row counts must match")

        score, prediction_std = _score_oof(oof_submission, oof_answer)
        selector_manifests, feature_manifests, selector_summary = (
            _validate_manifest_artifacts(artifacts)
        )
        independent_path = _workflow_artifact(
            artifacts, "independent_test_submission_file_path"
        )
        result_artifacts: dict[str, Any] = {
            "oof_submission_file_path": str(
                Path(_workflow_artifact(artifacts, "oof_submission_file_path"))
            ),
            "oof_answer_file_path": str(
                Path(_workflow_artifact(artifacts, "oof_answer_file_path"))
            ),
            "evaluation_set": "training_oof",
            "independent_labels_read": False,
            "selector_manifest_path": str(
                Path(_workflow_artifact(artifacts, "selector_manifest_path"))
            ),
            "feature_manifest_path": str(
                Path(_workflow_artifact(artifacts, "feature_manifest_path"))
            ),
            "selector_manifests": selector_manifests,
            "feature_manifests": feature_manifests,
        }
        if independent_path is not None:
            result_artifacts["independent_test_submission_file_path"] = str(
                independent_path
            )
        return {
            "status": "success",
            "summary": (
                "Training-only OOF evaluation successful. "
                f"OOF ROC-AUC: {score:.8f}; prediction_std={prediction_std:.6e}"
            ),
            "score": score,
            "metrics": {
                "roc_auc": score,
                "oof_auc": score,
                "prediction_std": prediction_std,
                "evaluation_set": "training_oof",
                "oof_rows": int(len(oof_submission)),
                "independent_labels_read": False,
                "selector": selector_summary,
            },
            "artifacts": result_artifacts,
        }
    except (FileNotFoundError, ValueError, TypeError) as error:
        return _failure(str(error), artifacts)
    except Exception as error:
        return {
            "status": "execution_failed",
            "summary": f"OOF evaluation failed: {error}",
            "score": 0.0,
            "metrics": {},
            "artifacts": {"stderr": f"OOF evaluation failed: {error}"},
        }
