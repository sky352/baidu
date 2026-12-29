# -*- coding: utf-8 -*-
"""End-to-end workflow: 3-fold OOF + full refit -> submission artifacts.

Contract: workflow() -> dict with keys
    submission_file_path, oof_submission_file_path, oof_answer_file_path,
    independent_test_submission_file_path, oof_coverage, prediction_stats,
    selector_manifest
"""
import json
import os

import numpy as np
import pandas as pd

import ensemble as ensemble_mod
import get_splitter as get_splitter_mod
import load_data as load_data_mod
import preprocess as preprocess_mod
import train_and_predict as tap_mod

OUTPUT_DIR = os.environ.get("WORKFLOW_OUTPUT_DIR", os.path.dirname(os.path.abspath(__file__)))


def _stats(values):
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def workflow():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    X_train, y_train, X_test, test_ids = load_data_mod.load_data(validation_mode=False)
    train_ids = list(load_data_mod._LAST_LOAD.get("train_ids", []))
    independent_ids = list(load_data_mod._LAST_LOAD.get("independent_ids", []))
    X_independent = load_data_mod._LAST_LOAD.get("independent_features")
    if X_independent is None:
        raise RuntimeError("load_data did not provide independent feature rows")
    y_train = np.asarray(y_train)

    splitter = get_splitter_mod.get_splitter(X_train, y_train)
    engines = tap_mod.PREDICTION_ENGINES

    n_rows = len(X_train)
    oof_preds = np.zeros(n_rows, dtype=float)
    covered = np.zeros(n_rows, dtype=bool)

    for train_idx, val_idx in splitter.split(X_train, y_train):
        X_tr_raw = X_train.iloc[train_idx]
        X_va_raw = X_train.iloc[val_idx]
        X_tr, y_tr, X_va, y_va, X_te = preprocess_mod.preprocess(
            X_tr_raw, y_train[train_idx], X_va_raw, y_train[val_idx], X_test
        )

        fold_val_preds = {}
        for name, train_func in engines.items():
            vp, _ = train_func(X_tr, y_tr, X_va, y_va, X_te)
            fold_val_preds[name] = np.asarray(vp)

        # Blend fold-level val predictions the same way the final test preds are blended.
        blended = ensemble_mod.ensemble(fold_val_preds, fold_val_preds, y_va)
        oof_preds[val_idx] = np.asarray(blended)
        covered[val_idx] = True

    # Full refit for the test submission.
    prediction_frame = pd.concat(
        [X_test, X_independent], axis=0, ignore_index=True, copy=False
    )
    # Refit once on all training rows and transform public and independent
    # populations with the same frozen selector/model schema.
    X_tr, y_tr, X_va, y_va, X_all_prediction = preprocess_mod.preprocess(
        X_train, y_train, X_train, y_train, prediction_frame
    )
    feature_names_path = os.path.join(OUTPUT_DIR, "feature_names.json")
    with open(feature_names_path, "w", encoding="utf-8") as handle:
        json.dump(list(X_tr.columns), handle, ensure_ascii=False, indent=2)
    feature_manifest_path = os.path.join(OUTPUT_DIR, "feature_manifest.json")
    with open(feature_manifest_path, "w", encoding="utf-8") as handle:
        json.dump(
            preprocess_mod.get_feature_manifest(),
            handle,
            ensure_ascii=False,
            indent=2,
        )
    all_val_preds, all_test_preds = {}, {}
    for name, train_func in engines.items():
        vp, tp = train_func(X_tr, y_tr, X_va, y_va, X_all_prediction)
        all_val_preds[name] = np.asarray(vp)
        all_test_preds[name] = np.asarray(tp)

    all_preds = np.asarray(ensemble_mod.ensemble(all_val_preds, all_test_preds, y_va))
    test_preds = all_preds[: len(X_test)]
    independent_preds = all_preds[len(X_test) :]

    submission_file_path = os.path.join(OUTPUT_DIR, "submission.csv")
    pd.DataFrame({"id": test_ids, "target": test_preds}).to_csv(
        submission_file_path, index=False
    )

    oof_submission_file_path = os.path.join(OUTPUT_DIR, "oof_submission.csv")
    oof_answer_file_path = os.path.join(OUTPUT_DIR, "oof_answer.csv")
    independent_test_submission_file_path = os.path.join(
        OUTPUT_DIR, "independent_test_predictions.csv"
    )
    pd.DataFrame({"id": train_ids, "target": oof_preds}).to_csv(
        oof_submission_file_path, index=False
    )
    pd.DataFrame({"id": train_ids, "target": y_train.astype(int)}).to_csv(
        oof_answer_file_path, index=False
    )
    pd.DataFrame({"id": independent_ids, "target": independent_preds}).to_csv(
        independent_test_submission_file_path, index=False
    )

    oof_coverage = float(covered.sum()) / float(n_rows) if n_rows else 0.0
    selector_manifest = preprocess_mod.get_selector_manifest()
    required_selector_manifest_fields = (
        "input_feature_count",
        "selected_feature_count",
        "removed_feature_count",
    )
    missing_selector_manifest_fields = [
        field
        for field in required_selector_manifest_fields
        if field not in selector_manifest
    ]
    if missing_selector_manifest_fields:
        raise RuntimeError(
            "Selector manifest is missing required fields: "
            + repr(missing_selector_manifest_fields)
        )
    selector_manifest["source_hash"] = os.environ.get(
        "FEATURE_SELECTOR_SOURCE_HASH",
        selector_manifest.get("source_hash", ""),
    )
    if not selector_manifest["source_hash"]:
        raise RuntimeError("FEATURE_SELECTOR_SOURCE_HASH is not configured")
    selector_manifest_path = os.path.join(
        OUTPUT_DIR, "feature_selection_manifest.json"
    )
    with open(selector_manifest_path, "w", encoding="utf-8") as handle:
        json.dump(selector_manifest, handle, ensure_ascii=False, indent=2)

    return {
        "submission_file_path": submission_file_path,
        "independent_test_submission_file_path": independent_test_submission_file_path,
        "oof_submission_file_path": oof_submission_file_path,
        "oof_answer_file_path": oof_answer_file_path,
        "oof_coverage": oof_coverage,
        "selector_manifest": selector_manifest,
        "selector_manifest_path": selector_manifest_path,
        "selector_history": preprocess_mod.get_selector_history(),
        "feature_names_path": feature_names_path,
        "feature_manifest_path": feature_manifest_path,
        "feature_count": int(len(X_tr.columns)),
        "prediction_stats": {
            "oof": _stats(oof_preds),
            "test": _stats(test_preds),
        },
    }


if __name__ == "__main__":
    import json
    from sklearn.metrics import roc_auc_score

    result = workflow()
    print(json.dumps(result, indent=2, ensure_ascii=False))

    oof_sub = pd.read_csv(result["oof_submission_file_path"])
    oof_ans = pd.read_csv(result["oof_answer_file_path"])
    print("OOF AUC:", roc_auc_score(oof_ans["target"], oof_sub["target"]))
