# -*- coding: utf-8 -*-
"""End-to-end LightGBM feature-iteration pipeline for the Tougu dataset.

Flow:
    1. Compute + merge raw features via process_feature.run_cal_features(...)
    2. Wire the merged parquet directory into the layout Trainer.train() expects
    3. Fit LightGBM (Trainer.train)
    4. Score labeled test users -> submission.csv (id=mobile_md5, target=prob)

Usage (baseline):
    python main.py \
      --workspace /ssd4/tangxin02/project/LoongFlow/agents/ml_agent/examples/feature_examples/output/manual_baseline \
      --task-data-path /ssd4/tangxin02/project/LoongFlow/agents/ml_agent/examples/feature_examples \
      --data-types meg,search

Design:
- The FEATURE ENGINEERING BLOCK (data_types selection and any derived-feature step) is
  the primary iteration surface for the evolve agent.
- The MODEL TRAINING BLOCK (LightGBM params, boosting rounds) is intentionally stable.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import shutil
import sys
import time
import traceback
import uuid

import pandas as pd
from loguru import logger


# Make sibling packages (features/, utils/, ...) importable when run from anywhere.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)


def parse_args():
    parser = argparse.ArgumentParser(description="Tougu LightGBM feature-iteration pipeline")
    parser.add_argument("--workspace", type=str, required=True,
                        help="Absolute workspace dir for this run (all outputs live under it)")
    parser.add_argument("--task-data-path", type=str, default=SCRIPT_DIR,
                        help="Task directory (must contain tougu_raw_data/, public/, private/)")
    parser.add_argument("--data-types", type=str, default="meg,search",
                        help="Comma-separated feature groups: meg,search,bjh,search_newcls")
    parser.add_argument("--num-boost-round", type=int, default=100,
                        help="LightGBM num_boost_round")
    parser.add_argument("--task-id", type=str, default="",
                        help="Explicit task id; auto-generated if empty")
    parser.add_argument("--default-date", type=str, default="20260115",
                        help="Fallback date used by feature processor when a row is missing 'date'")
    parser.add_argument("--data-id", type=str, default="tougu",
                        help="Logical dataset id used inside Trainer's directory layout")
    return parser.parse_args()


def _abspath(p):
    return os.path.abspath(os.path.expanduser(p))


def _force_symlink(src, dst):
    """Create/refresh symlink dst -> src. Both must be absolute paths."""
    parent = os.path.dirname(dst)
    if parent:
        os.makedirs(parent, exist_ok=True)
    if os.path.islink(dst) or os.path.exists(dst):
        try:
            if os.path.islink(dst) or os.path.isfile(dst):
                os.remove(dst)
            else:
                shutil.rmtree(dst)
        except OSError:
            pass
    os.symlink(src, dst)


def _write_fallback_submission(submission_path, test_ids, score=0.5):
    os.makedirs(os.path.dirname(submission_path), exist_ok=True)
    pd.DataFrame({"id": test_ids, "target": [score] * len(test_ids)}).to_csv(
        submission_path, index=False
    )
    logger.warning(f"Wrote fallback submission ({score}) to {submission_path}")


def build_features(task_id, workspace, task_data_path, data_types, default_date):
    """FEATURE ENGINEERING BLOCK (agent will iterate this section).

    Returns the merged parquet directory produced by FeatureProcessor.merge_feature.
    """
    from process_feature import run_cal_features

    raw_data_dir = os.path.join(task_data_path, "tougu_raw_data")
    feat_args = {
        "task_id": task_id,
        "save_root_dir": workspace,
        "data_dir": raw_data_dir,
        "id_name": "mobile_md5",
        "default_date": default_date,
        "feat_setting_file": os.path.join(raw_data_dir, "feat_settings.json"),
        "label_path": os.path.join(raw_data_dir, "user_map.json"),
        "split_path": os.path.join(raw_data_dir, "split_data.json"),
        "data_type": data_types,
        "app_classify_path": os.path.join(raw_data_dir, "app_classify_map.json"),
        "bjh_classify_path": os.path.join(raw_data_dir, "bjh_classify_map.json"),
    }
    merged_vec_dir = run_cal_features(feat_args)
    return merged_vec_dir


def train_model(task_id, workspace, merged_vec_dir, data_id, task_data_path, num_boost_round):
    """MODEL TRAINING BLOCK (keep stable across iterations).

    Wires merged_vec_dir into the directory layout Trainer.train() expects, then
    trains a LightGBM model and returns (trainer, model_save_dir, aligned_data_dir).
    """
    import trainer as trainer_mod
    from trainer import Trainer

    trainer_mod.DEBUG_OUTPUT_DIR = os.path.join(workspace, "debug")
    os.makedirs(trainer_mod.DEBUG_OUTPUT_DIR, exist_ok=True)

    raw_data_dir = os.path.join(task_data_path, "tougu_raw_data")
    aligned_data_dir = os.path.join(workspace, "data")
    os.makedirs(aligned_data_dir, exist_ok=True)
    _force_symlink(os.path.join(raw_data_dir, "label_map.json"),
                   os.path.join(aligned_data_dir, data_id, "label_map.json"))
    _force_symlink(os.path.join(raw_data_dir, "split_data.json"),
                   os.path.join(aligned_data_dir, data_id, "split_data.json"))
    _force_symlink(merged_vec_dir,
                   os.path.join(aligned_data_dir, "vec", data_id))

    model_save_dir = os.path.join(workspace, "models")
    os.makedirs(model_save_dir, exist_ok=True)

    trainer_mod.DEFAULT_NUM_BOOST_ROUND = num_boost_round
    trainer = Trainer()
    trainer.train(
        task_id=task_id,
        data_dir=aligned_data_dir,
        data_ids=[data_id],
        data_repeats=[1],
        model_save_dir=model_save_dir,
        cat_names=None,
    )
    return trainer, model_save_dir, aligned_data_dir


def make_submission(trainer, aligned_data_dir, data_id, task_data_path,
                    model_save_dir, workspace):
    """Score labeled test users and write submission.csv."""
    from utils.load_utils import load_json

    raw_data_dir = os.path.join(task_data_path, "tougu_raw_data")
    label_map = load_json(os.path.join(raw_data_dir, "label_map.json")) or {}

    test_ids_file = os.path.join(task_data_path, "public", "test_ids.json")
    with open(test_ids_file, "r", encoding="utf-8") as f:
        test_ids = json.load(f)

    submission_path = os.path.join(workspace, "submission.csv")
    vec_dir = os.path.join(aligned_data_dir, "vec", data_id)
    trainer.predict_submission(
        vec_dir=vec_dir,
        test_ids=test_ids,
        label_map=label_map,
        model_save_dir=model_save_dir,
        submission_path=submission_path,
        cat_names=None,
    )
    return submission_path, test_ids


def run(args):
    task_id = args.task_id or uuid.uuid4().hex
    workspace = _abspath(args.workspace)
    task_data_path = _abspath(args.task_data_path)
    os.makedirs(workspace, exist_ok=True)

    # Route loguru logs into the workspace so nothing lands under /.
    log_path = os.path.join(workspace, "logs", "main.log")
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    logger.add(log_path, rotation="100 MB", level="INFO")

    logger.info(f"task_id={task_id}, workspace={workspace}, task_data_path={task_data_path}")
    logger.info(f"data_types={args.data_types}, num_boost_round={args.num_boost_round}")

    # test_ids used for both submission rows and the fallback path in case of failure.
    with open(os.path.join(task_data_path, "public", "test_ids.json"), "r", encoding="utf-8") as f:
        test_ids = json.load(f)

    submission_path = os.path.join(workspace, "submission.csv")

    t0 = time.time()
    try:
        merged_vec_dir = build_features(
            task_id, workspace, task_data_path, args.data_types, args.default_date
        )
        logger.info(f"Feature building done. merged_vec_dir={merged_vec_dir}")

        trainer, model_save_dir, aligned_data_dir = train_model(
            task_id, workspace, merged_vec_dir, args.data_id, task_data_path,
            args.num_boost_round,
        )
        logger.info(f"Model training done. model_save_dir={model_save_dir}")

        make_submission(
            trainer, aligned_data_dir, args.data_id, task_data_path,
            model_save_dir, workspace,
        )
    except Exception as error:
        logger.opt(exception=True).error("Pipeline failed: {}", error)
        raise

    logger.info(f"Pipeline finished in {time.time() - t0:.2f}s. submission={submission_path}")

    # Emit a machine-readable artifact locator for downstream orchestrators (evolve executor).
    print(json.dumps({"submission_file_path": submission_path, "task_id": task_id}))
    return submission_path


if __name__ == "__main__":
    multiprocessing.set_start_method("spawn", force=True)
    run(parse_args())
