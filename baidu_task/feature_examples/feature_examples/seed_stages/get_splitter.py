# -*- coding: utf-8 -*-
"""StratifiedKFold splitter for the LightGBM Tougu pipeline."""
from sklearn.model_selection import StratifiedKFold


def get_splitter(X, y):
    return StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
