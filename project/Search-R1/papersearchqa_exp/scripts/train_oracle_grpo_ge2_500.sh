#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1,2,3}"
IFS=',' read -r -a GPU_IDS <<< "$CUDA_VISIBLE_DEVICES"
N_GPUS="${#GPU_IDS[@]}"

export MODEL_PATH="${MODEL_PATH:-/home/qianxiyu/models/SearchR1-qwen2.5-7b-em-ppo}"
export PYTHON_BIN="${PYTHON_BIN:-/home/qianxiyu/miniforge3/envs/searchr1/bin/python}"
export DATA_DIR="${DATA_DIR:-/ssd3/qianxiyu/data/papersearchqa/complex_train_validation_20260415/fixed_eval_split_ge2full_20260415/oracle_grpo_data}"
export TRAIN_FILE="${TRAIN_FILE:-$DATA_DIR/train_ge2_500.parquet}"
export VAL_FILE="${VAL_FILE:-$DATA_DIR/val_ge2_100.parquet}"

export SEARCH_R1_PRM_PATH="${SEARCH_R1_PRM_PATH:-}"
export SEARCH_R1_PRM_BACKBONE="${SEARCH_R1_PRM_BACKBONE:-/ssd3/qianxiyu/models/Qwen2.5-7B-Instruct}"

export SEARCH_R1_ALPHA="${SEARCH_R1_ALPHA:-0.0}"
export SEARCH_R1_LAMBDA_INIT="${SEARCH_R1_LAMBDA_INIT:-0.0}"
export SEARCH_R1_LAMBDA_LR="${SEARCH_R1_LAMBDA_LR:-0.0}"
export SEARCH_R1_COST_BUDGET="${SEARCH_R1_COST_BUDGET:-9999}"

export SEARCH_R1_ORACLE_VALUE_PATH="${SEARCH_R1_ORACLE_VALUE_PATH:-/ssd3/qianxiyu/data/papersearchqa/complex_train_validation_20260415/fixed_eval_split_ge2full_20260415/train_ge2_500_counterfactual/counterfactual_results.jsonl}"
export SEARCH_R1_ORACLE_VALUE_ETA="${SEARCH_R1_ORACLE_VALUE_ETA:-0.1}"
export SEARCH_R1_ORACLE_VALUE_FIELD="${SEARCH_R1_ORACLE_VALUE_FIELD:-backup_value}"
export SEARCH_R1_ORACLE_VALUE_FALLBACK="${SEARCH_R1_ORACLE_VALUE_FALLBACK:-order_mean}"
export SEARCH_R1_ORACLE_QUERY_FUZZY_THRESHOLD="${SEARCH_R1_ORACLE_QUERY_FUZZY_THRESHOLD:-0.90}"

export RETRIEVER_URL="${RETRIEVER_URL:-http://127.0.0.1:8004/retrieve}"
export RETRIEVER_TOPK="${RETRIEVER_TOPK:-3}"
export EXPERIMENT_NAME="${EXPERIMENT_NAME:-papersearchqa-oracle-grpo-ge2-500}"
export SAVE_DIR="${SAVE_DIR:-/ssd3/qianxiyu/verl_checkpoints/$EXPERIMENT_NAME}"

mkdir -p "$SAVE_DIR"

PYTHONUNBUFFERED=1 "$PYTHON_BIN" -m verl.trainer.main_ppo_scientific \
    data.train_files="$TRAIN_FILE" \
    data.val_files="$VAL_FILE" \
    data.train_data_num=null \
    data.val_data_num=null \
    data.train_batch_size=32 \
    data.val_batch_size=64 \
    data.max_prompt_length=4096 \
    data.max_response_length=500 \
    data.max_start_length=1024 \
    data.max_obs_length=500 \
    data.shuffle_train_dataloader=True \
    data.prompt_key=prompt \
    algorithm.adv_estimator=grpo \
    algorithm.kl_ctrl.kl_coef=0.001 \
    algorithm.state_masking=True \
    algorithm.no_think_rl=false \
    actor_rollout_ref.model.path="$MODEL_PATH" \
    actor_rollout_ref.model.enable_gradient_checkpointing=true \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0.1 \
    actor_rollout_ref.actor.use_kl_loss=true \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.ppo_mini_batch_size=32 \
    actor_rollout_ref.actor.ppo_micro_batch_size=8 \
    actor_rollout_ref.actor.state_masking=true \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.grad_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.35 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.n_agent=3 \
    actor_rollout_ref.rollout.temperature=1.0 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size=32 \
    actor_rollout_ref.ref.log_prob_micro_batch_size=32 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    +trainer.val_only=false \
    +trainer.val_before_train=false \
    trainer.total_epochs=3 \
    trainer.total_training_steps=20 \
    trainer.save_freq=10 \
    trainer.test_freq=5 \
    trainer.logger=['console'] \
    trainer.project_name="PaperSearchQA" \
    trainer.experiment_name="$EXPERIMENT_NAME" \
    trainer.n_gpus_per_node="$N_GPUS" \
    trainer.nnodes=1 \
    trainer.default_hdfs_dir=null \
    trainer.default_local_dir="$SAVE_DIR" \
    max_turns=3 \
    retriever.url="$RETRIEVER_URL" \
    retriever.topk="$RETRIEVER_TOPK"
