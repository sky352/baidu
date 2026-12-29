"""Score workflow predictions on tougu_raw_data_test.

The candidate workflow is trained from tougu_raw_data only. This evaluator is
the only component that reads tougu_raw_data_test/label_map.json.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


REQUIRED_COLUMNS = ("id", "target")
CONSTANT_PREDICTION_TOLERANCE = 1e-12


def _failure(summary: str, prediction_path: Path | None) -> dict[str, Any]:
    artifacts: dict[str, str] = {"stderr": summary}
    if prediction_path is not None:
        artifacts["independent_test_submission_file_path"] = str(prediction_path)
    return {
        "status": "validation_failed",
        "summary": summary,
        "score": 0.0,
        "metrics": {},
        "artifacts": artifacts,
    }


def _task_root(task_data_path: str | Path) -> Path:
    root = Path(task_data_path).expanduser().resolve()
    if root.name == "public":
        root = root.parent
    if not (root / "tougu_raw_data").is_dir():
        raise FileNotFoundError(f"Invalid task root: {root}")
    return root


def _workflow_artifact(artifacts: dict[str, Any], key: str) -> Any:
    if not artifacts:
        return None
    value = artifacts.get(key)
    if value is not None:
        return value
    workflow = artifacts.get("workflow")
    if isinstance(workflow, dict):
        return workflow.get(key)
    return None


def _score(prediction_path: Path, label_path: Path):
    if not prediction_path.is_file():
        raise FileNotFoundError(f"Independent prediction file not found: {prediction_path}")
    if not label_path.is_file():
        raise FileNotFoundError(f"Independent label map not found: {label_path}")

    private_answer = (label_path.parent.parent / "private" / "answer.csv").resolve()
    if prediction_path.resolve() == private_answer:
        raise ValueError("private/answer.csv cannot be used as independent predictions")

    prediction_df = pd.read_csv(prediction_path)
    missing = [column for column in REQUIRED_COLUMNS if column not in prediction_df]
    if missing:
        raise ValueError(f"Independent predictions missing columns: {missing}")
    if prediction_df["id"].isna().any() or prediction_df["id"].duplicated().any():
        raise ValueError("Independent prediction ids must be unique and non-null")

    with label_path.open("r", encoding="utf-8") as handle:
        label_map = json.load(handle)
    labels = pd.Series(label_map, dtype="int64")
    labels.index = labels.index.astype(str)
    prediction_df["id"] = prediction_df["id"].astype(str)
    prediction_by_id = prediction_df.set_index("id")["target"]
    missing_ids = labels.index.difference(prediction_by_id.index)
    if len(missing_ids):
        raise ValueError(
            f"Independent predictions are missing {len(missing_ids)} labeled test ids"
        )

    predictions = prediction_by_id.loc[labels.index].astype(float).to_numpy()
    if not np.isfinite(predictions).all():
        raise ValueError("Independent predictions contain NaN or infinity")
    prediction_std = float(np.std(predictions))
    if float(np.ptp(predictions)) <= CONSTANT_PREDICTION_TOLERANCE:
        raise ValueError("Independent predictions are near-constant")

    y_true = labels.to_numpy()
    if np.unique(y_true).size < 2:
        raise ValueError("Independent test labels must contain both classes")
    score = float(roc_auc_score(y_true, predictions))
    return score, prediction_std, int(len(y_true))


def evaluate(
    task_data_path: str,
    best_code_path: str,
    artifacts: dict[str, Any],
) -> dict[str, Any]:
    del best_code_path
    value = _workflow_artifact(
        artifacts, "independent_test_submission_file_path"
    )
    if not value:
        return _failure(
            "independent_test_submission_file_path is required in workflow artifacts",
            None,
        )

    prediction_path = Path(value)
    try:
        root = _task_root(task_data_path)
        score, prediction_std, labeled_rows = _score(
            prediction_path,
            root / "tougu_raw_data_test" / "label_map.json",
        )
        return {
            "status": "success",
            "summary": (
                "Independent test evaluation successful. "
                f"ROC-AUC: {score:.8f}; prediction_std={prediction_std:.6e}"
            ),
            "score": score,
            "metrics": {
                "roc_auc": score,
                "prediction_std": prediction_std,
                "evaluation_set": "tougu_raw_data_test",
                "labeled_rows": labeled_rows,
            },
            "artifacts": {
                "independent_test_submission_file_path": str(prediction_path)
            },
        }
    except (FileNotFoundError, ValueError) as error:
        return _failure(str(error), prediction_path)
    except Exception as error:
        return {
            "status": "execution_failed",
            "summary": f"Independent evaluation failed: {error}",
            "score": 0.0,
            "metrics": {},
            "artifacts": {
                "stderr": f"Independent evaluation failed: {error}",
                "independent_test_submission_file_path": str(prediction_path),
            },
        }
