# -*- coding: utf-8 -*-
"""Single-engine ensemble: pass through the LightGBM predictions."""
import numpy as np


def ensemble(all_val_preds, all_test_preds, y_val):
    if not all_test_preds:
        raise ValueError("all_test_preds is empty")
    if "lightgbm" in all_test_preds:
        return np.asarray(all_test_preds["lightgbm"])
    # Fallback: simple average
    stacked = np.stack([np.asarray(v) for v in all_test_preds.values()], axis=0)
    return stacked.mean(axis=0)
