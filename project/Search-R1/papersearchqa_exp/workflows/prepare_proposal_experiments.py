#!/usr/bin/env python
"""Generate runnable experiment scripts from the proposal stages."""

from __future__ import annotations

import argparse
import json
import stat
from pathlib import Path
from textwrap import dedent


def write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def write_script(path: Path, content: str) -> None:
    write_text(path, content)
    mode = path.stat().st_mode
    path.chmod(mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare PaperSearchQA experiment scripts from the proposal")
    parser.add_argument("--run_name", type=str, required=True)
    parser.add_argument(
        "--output_root",
        type=str,
        default="/ssd3/qianxiyu/data/papersearchqa/proposal_runs",
    )
    parser.add_argument(
        "--report_path",
        type=str,
        default="/ssd3/qianxiyu/project/开题报告5_增强版.md",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    output_root = Path(args.output_root)
    run_dir = output_root / args.run_name
    scripts_dir = run_dir / "scripts"
    artifacts_dir = run_dir / "artifacts"

    manifest = {
        "run_name": args.run_name,
        "report_path": args.report_path,
        "repo_root": str(repo_root),
        "run_dir": str(run_dir),
        "artifacts_dir": str(artifacts_dir),
        "base_model": "/ssd3/qianxiyu/models/Qwen2.5-7B-Instruct",
        "baseline_checkpoint": "/ssd3/qianxiyu/verl_checkpoints/papersearchqa-baseline3-grpo-qwen25-7b-instruct/actor/global_step_50",
        "train_data": "/ssd3/qianxiyu/data/papersearchqa/search_r1_format/train.parquet",
        "test_data": "/ssd3/qianxiyu/data/papersearchqa/search_r1_format/test.parquet",
        "retriever_url": "http://127.0.0.1:8004",
        "topk": 3,
        "paths": {
            "eval_dir": str(artifacts_dir / "eval"),
            "trajectories": str(artifacts_dir / "trajectories" / "baseline3_train_trajectories.jsonl"),
            "continue_value_dir": str(artifacts_dir / "continue_value"),
            "lightgbm_dir": str(artifacts_dir / "lightgbm"),
            "value_dataset": str(artifacts_dir / "value_dataset" / "value_aware.jsonl"),
            "value_split_dir": str(artifacts_dir / "value_dataset" / "split"),
            "value_model_dir": str(artifacts_dir / "value_aware_model"),
            "value_eval_dir": str(artifacts_dir / "value_aware_eval"),
        },
    }

    env_sh = dedent(
        f"""\
        #!/usr/bin/env bash
        set -euo pipefail

        export REPO_ROOT="{repo_root}"
        export RUN_DIR="{run_dir}"
        export ARTIFACTS_DIR="{artifacts_dir}"
        export REPORT_PATH="{args.report_path}"

        export BASE_MODEL="{manifest['base_model']}"
        export BASELINE_CHECKPOINT="{manifest['baseline_checkpoint']}"
        export TRAIN_DATA="{manifest['train_data']}"
        export TEST_DATA="{manifest['test_data']}"
        export RETRIEVER_URL="{manifest['retriever_url']}"
        export RETRIEVER_TOPK="{manifest['topk']}"
        export HF_ENDPOINT="${{HF_ENDPOINT:-https://hf-mirror.com}}"
        export HF_HOME="${{HF_HOME:-/ssd3/qianxiyu/hf_cache}}"

        export EVAL_DIR="{manifest['paths']['eval_dir']}"
        export TRAJECTORIES_PATH="{manifest['paths']['trajectories']}"
        export CONTINUE_VALUE_DIR="{manifest['paths']['continue_value_dir']}"
        export LIGHTGBM_DIR="{manifest['paths']['lightgbm_dir']}"
        export VALUE_DATASET_PATH="{manifest['paths']['value_dataset']}"
        export VALUE_SPLIT_DIR="{manifest['paths']['value_split_dir']}"
        export VALUE_MODEL_DIR="{manifest['paths']['value_model_dir']}"
        export VALUE_EVAL_DIR="{manifest['paths']['value_eval_dir']}"

        export PYTHONPATH="$REPO_ROOT:${{PYTHONPATH:-}}"
        mkdir -p "$RUN_DIR" "$ARTIFACTS_DIR" "$EVAL_DIR" "$CONTINUE_VALUE_DIR" "$LIGHTGBM_DIR" "$VALUE_SPLIT_DIR" "$VALUE_MODEL_DIR" "$VALUE_EVAL_DIR"
        cd "$REPO_ROOT"
        """
    )
    write_script(scripts_dir / "_env.sh", env_sh)

    scripts = {
        "01_eval_no_retrieval.sh": dedent(
            """\
            #!/usr/bin/env bash
            set -euo pipefail
            SCRIPT_DIR="$(cd -- "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
            # shellcheck disable=SC1091
            source "$SCRIPT_DIR/_env.sh"

            python papersearchqa_exp/evaluation/evaluate_no_retrieval.py \
              --model_path "$BASE_MODEL" \
              --data_path "$TEST_DATA" \
              --output "$EVAL_DIR/no_retrieval_test.jsonl"

            python papersearchqa_exp/analysis/summarize_metrics.py \
              --input "$EVAL_DIR/no_retrieval_test.jsonl"
            """
        ),
        "02_eval_search_baseline.sh": dedent(
            """\
            #!/usr/bin/env bash
            set -euo pipefail
            SCRIPT_DIR="$(cd -- "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
            # shellcheck disable=SC1091
            source "$SCRIPT_DIR/_env.sh"

            python papersearchqa_exp/evaluation/evaluate_with_retrieval.py \
              --model_path "$BASELINE_CHECKPOINT" \
              --data_path "$TEST_DATA" \
              --retriever_url "$RETRIEVER_URL" \
              --topk "$RETRIEVER_TOPK" \
              --output "$EVAL_DIR/search_baseline_test.jsonl"

            python papersearchqa_exp/analysis/summarize_metrics.py \
              --input "$EVAL_DIR/search_baseline_test.jsonl"
            """
        ),
        "03_collect_trajectories.sh": dedent(
            """\
            #!/usr/bin/env bash
            set -euo pipefail
            SCRIPT_DIR="$(cd -- "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
            # shellcheck disable=SC1091
            source "$SCRIPT_DIR/_env.sh"

            python papersearchqa_exp/data/collect_trajectories.py \
              --model_path "$BASELINE_CHECKPOINT" \
              --data_path "$TRAIN_DATA" \
              --retriever_url "$RETRIEVER_URL" \
              --topk "$RETRIEVER_TOPK" \
              --output "$TRAJECTORIES_PATH"
            """
        ),
        "04_build_continue_value.sh": dedent(
            """\
            #!/usr/bin/env bash
            set -euo pipefail
            SCRIPT_DIR="$(cd -- "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
            # shellcheck disable=SC1091
            source "$SCRIPT_DIR/_env.sh"

            python papersearchqa_exp/data/build_continue_value_dataset.py \
              --trajectories "$TRAJECTORIES_PATH" \
              --output_dir "$CONTINUE_VALUE_DIR" \
              --model_path "$BASELINE_CHECKPOINT" \
              --counterfactual_selection stratified \
              --answer_samples 8 \
              --generation_backend auto
            """
        ),
        "05_analyze_deltaq_stability.sh": dedent(
            """\
            #!/usr/bin/env bash
            set -euo pipefail
            SCRIPT_DIR="$(cd -- "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
            # shellcheck disable=SC1091
            source "$SCRIPT_DIR/_env.sh"

            if [[ -n "${CONTINUE_VALUE_DIR_repeat:-}" && -f "${CONTINUE_VALUE_DIR_repeat}/counterfactual_results.jsonl" ]]; then
              python papersearchqa_exp/analysis/analyze_deltaq_stability.py \
                --run_a "$CONTINUE_VALUE_DIR/counterfactual_results.jsonl" \
                --run_b "${CONTINUE_VALUE_DIR_repeat}/counterfactual_results.jsonl" \
                --output_dir "$CONTINUE_VALUE_DIR/stability"
            else
              echo "Skip delta-q stability: set CONTINUE_VALUE_DIR_repeat to a second independent counterfactual run."
            fi
            """
        ),
        "07_train_lightgbm.sh": dedent(
            """\
            #!/usr/bin/env bash
            set -euo pipefail
            SCRIPT_DIR="$(cd -- "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
            # shellcheck disable=SC1091
            source "$SCRIPT_DIR/_env.sh"

            python papersearchqa_exp/training/train_continue_value_lightgbm.py \
              --input "$CONTINUE_VALUE_DIR/counterfactual_results.jsonl" \
              --output_dir "$LIGHTGBM_DIR" \
              --sample_weight_col label_confidence
            """
        ),
        "08_eval_offline_replay.sh": dedent(
            """\
            #!/usr/bin/env bash
            set -euo pipefail
            SCRIPT_DIR="$(cd -- "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
            # shellcheck disable=SC1091
            source "$SCRIPT_DIR/_env.sh"

            python papersearchqa_exp/evaluation/evaluate_offline_stopping_policy.py \
              --counterfactual "$CONTINUE_VALUE_DIR/counterfactual_results.jsonl" \
              --trajectories "$TRAJECTORIES_PATH" \
              --output_dir "$LIGHTGBM_DIR/replay_classifier" \
              --mode classifier \
              --sample_weight_col label_confidence

            python papersearchqa_exp/evaluation/evaluate_offline_stopping_policy.py \
              --counterfactual "$CONTINUE_VALUE_DIR/counterfactual_results.jsonl" \
              --trajectories "$TRAJECTORIES_PATH" \
              --output_dir "$LIGHTGBM_DIR/replay_regressor" \
              --mode regressor \
              --threshold 0.0 \
              --sample_weight_col label_confidence
            """
        ),
        "09_build_value_dataset.sh": dedent(
            """\
            #!/usr/bin/env bash
            set -euo pipefail
            SCRIPT_DIR="$(cd -- "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
            # shellcheck disable=SC1091
            source "$SCRIPT_DIR/_env.sh"

            python papersearchqa_exp/data/build_value_head_dataset.py \
              --counterfactual "$CONTINUE_VALUE_DIR/counterfactual_results.jsonl" \
              --trajectories "$TRAJECTORIES_PATH" \
              --output "$VALUE_DATASET_PATH"
            """
        ),
        "10_split_value_dataset.sh": dedent(
            """\
            #!/usr/bin/env bash
            set -euo pipefail
            SCRIPT_DIR="$(cd -- "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
            # shellcheck disable=SC1091
            source "$SCRIPT_DIR/_env.sh"

            python papersearchqa_exp/data/split_value_head_dataset.py \
              --input "$VALUE_DATASET_PATH" \
              --output_dir "$VALUE_SPLIT_DIR"
            """
        ),
        "11_train_value_aware.sh": dedent(
            """\
            #!/usr/bin/env bash
            set -euo pipefail
            SCRIPT_DIR="$(cd -- "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
            # shellcheck disable=SC1091
            source "$SCRIPT_DIR/_env.sh"

            python papersearchqa_exp/training/train_value_aware_model.py \
              --model_path "$BASE_MODEL" \
              --train_path "$VALUE_SPLIT_DIR/train.jsonl" \
              --val_path "$VALUE_SPLIT_DIR/val.jsonl" \
              --test_path "$VALUE_SPLIT_DIR/test.jsonl" \
              --output_dir "$VALUE_MODEL_DIR" \
              --use_lora \
              --gradient_checkpointing
            """
        ),
        "12_eval_value_aware.sh": dedent(
            """\
            #!/usr/bin/env bash
            set -euo pipefail
            SCRIPT_DIR="$(cd -- "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
            # shellcheck disable=SC1091
            source "$SCRIPT_DIR/_env.sh"

            python papersearchqa_exp/evaluation/evaluate_value_aware_model.py \
              --model_path "$VALUE_MODEL_DIR/best_model/model.pt" \
              --base_model_path "$BASE_MODEL" \
              --counterfactual_path "$CONTINUE_VALUE_DIR/counterfactual_results.jsonl" \
              --val_path "$VALUE_SPLIT_DIR/val.jsonl" \
              --test_path "$VALUE_SPLIT_DIR/test.jsonl" \
              --trajectories "$TRAJECTORIES_PATH" \
              --output_dir "$VALUE_EVAL_DIR" \
              --use_lora
            """
        ),
        "13_train_baseline3_grpo.sh": dedent(
            """\
            #!/usr/bin/env bash
            set -euo pipefail
            SCRIPT_DIR="$(cd -- "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
            # shellcheck disable=SC1091
            source "$SCRIPT_DIR/_env.sh"

            export BASE_MODEL="$BASE_MODEL"
            export RETRIEVER_URL="$RETRIEVER_URL/retrieve"
            export RETRIEVER_TOPK="$RETRIEVER_TOPK"
            export EXPERIMENT_NAME="${EXPERIMENT_NAME:-papersearchqa-baseline3-grpo-proposal}"

            bash papersearchqa_exp/scripts/train_baseline3_grpo.sh
            """
        ),
        "14_train_cost_aware_grpo.sh": dedent(
            """\
            #!/usr/bin/env bash
            set -euo pipefail
            SCRIPT_DIR="$(cd -- "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
            # shellcheck disable=SC1091
            source "$SCRIPT_DIR/_env.sh"

            export BASE_MODEL="$BASE_MODEL"
            export RETRIEVER_URL="$RETRIEVER_URL/retrieve"
            export RETRIEVER_TOPK="$RETRIEVER_TOPK"
            export EXPERIMENT_NAME="${EXPERIMENT_NAME:-papersearchqa-cost-aware-proposal}"

            bash papersearchqa_exp/scripts/train_cost_aware_grpo.sh
            """
        ),
    }

    for name, content in scripts.items():
        write_script(scripts_dir / name, content)

    readme = dedent(
        f"""\
        # Proposal Experiment Run: {args.run_name}

        This run directory was generated from `{args.report_path}` and the local
        `papersearchqa_exp` pipeline.

        ## Stage Mapping

        1. Baselines:
           `scripts/01_eval_no_retrieval.sh`
           `scripts/02_eval_search_baseline.sh`
        2. Trajectories and counterfactual supervision:
           `scripts/03_collect_trajectories.sh`
           `scripts/04_build_continue_value.sh`
           `scripts/05_analyze_deltaq_stability.sh`
        3. Offline decision models:
           `scripts/07_train_lightgbm.sh`
           `scripts/08_eval_offline_replay.sh`
           `scripts/09_build_value_dataset.sh`
           `scripts/10_split_value_dataset.sh`
           `scripts/11_train_value_aware.sh`
           `scripts/12_eval_value_aware.sh`
        4. Online RL baselines:
           `scripts/13_train_baseline3_grpo.sh`
           `scripts/14_train_cost_aware_grpo.sh`

        ## Output Layout

        - Eval outputs: `{manifest['paths']['eval_dir']}`
        - Trajectories: `{manifest['paths']['trajectories']}`
        - Continue-value artifacts: `{manifest['paths']['continue_value_dir']}`
        - LightGBM + replay artifacts: `{manifest['paths']['lightgbm_dir']}`
        - Value-aware dataset: `{manifest['paths']['value_dataset']}`
        - Value-aware model: `{manifest['paths']['value_model_dir']}`
        - Value-aware evaluation: `{manifest['paths']['value_eval_dir']}`

        ## Notes

        - The generated scripts are executable and all source `scripts/_env.sh`.
        - Hugging Face access is routed through the domestic mirror by default:
          `HF_ENDPOINT=https://hf-mirror.com`, cache at `/ssd3/qianxiyu/hf_cache`.
        - `train_value_aware_model.py` is the new offline shared-head trainer:
          Value Head + continue/stop classifier + Quality Head.
        - `scripts/07_train_lightgbm.sh` and `scripts/08_eval_offline_replay.sh`
          reuse the existing sklearn/lightgbm pipeline and therefore still
          require those Python packages in the runtime environment.
        - The current online RL scripts cover the existing `baseline3` and
          `cost-aware` baselines. The proposal's full `value-guided GRPO`
          reward hook still needs to be added to `verl/trainer/main_ppo_scientific.py`
          before stage 4 can exactly match the report.
        """
    )
    write_text(run_dir / "README.md", readme)
    write_text(run_dir / "manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")

    print(json.dumps({"run_dir": str(run_dir), "scripts": sorted(scripts)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
