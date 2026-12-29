import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
from sklearn.metrics import roc_auc_score


FEATURE_PATH = Path(
    "/home/qianxiyu/feature_examples/feature_examples/"
    "output/tougu_raw_data_test_baseline/vec_data/chunk_00000.parquet"
)
MODEL_PATH = Path(
    "/home/qianxiyu/feature_examples/feature_examples/"
    "output/manual_baseline/models/lightgbm_model.txt"
)
LABEL_PATH = Path(
    "/home/qianxiyu/feature_examples/feature_examples/"
    "tougu_raw_data_test/label_map_check.json"
)
OUTPUT_PATH = Path(
    "/home/qianxiyu/feature_examples/feature_examples/"
    "output/tougu_raw_data_test_baseline/submission.csv"
)


def main():
    model = lgb.Booster(model_file=str(MODEL_PATH))
    feature_names = model.feature_name()
    data = pl.read_parquet(FEATURE_PATH)

    missing = [name for name in feature_names if name not in data.columns]
    if missing:
        # These are sparse one-hot columns present in training but absent in
        # this test split. Their correct inference value is zero.
        data = data.with_columns(
            [pl.lit(0.0).alias(name) for name in missing]
        )

    labels = {
        str(key): int(value)
        for key, value in json.loads(LABEL_PATH.read_text()).items()
    }
    ids = data["mobile_md5"].to_list()
    predictions = np.empty(data.height, dtype=np.float64)
    batch_size = 20000

    for start in range(0, data.height, batch_size):
        end = min(start + batch_size, data.height)
        batch = data.slice(start, end - start).select(feature_names).to_pandas()
        predictions[start:end] = model.predict(batch)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"id": ids, "target": predictions}).to_csv(
        OUTPUT_PATH, index=False
    )

    matched = np.array([user_id in labels for user_id in ids], dtype=bool)
    y_true = np.array(
        [labels[user_id] for user_id in ids if user_id in labels],
        dtype=np.int8,
    )
    y_pred = predictions[matched]
    result = {
        "model": str(MODEL_PATH),
        "feature_rows": int(data.height),
        "model_features": len(feature_names),
        "label_check_rows": len(labels),
        "matched_rows": int(matched.sum()),
        "positive_labels": int(y_true.sum()),
        "roc_auc": float(roc_auc_score(y_true, y_pred)),
        "submission": str(OUTPUT_PATH),
        "prediction_min": float(predictions.min()),
        "prediction_max": float(predictions.max()),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
