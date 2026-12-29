#!/bin/bash
# Train Search-R1 with cost-aware reward on scientific search data
# Uses GRPO with PRM + adaptive Lagrangian cost constraint

set -euo pipefail

# --- Model ---
export MODEL_PATH=${MODEL_PATH:-"/home/qianxiyu/models/SearchR1-qwen2.5-7b-em-ppo"}

# --- Data ---
export DATA_DIR=${DATA_DIR:-"data/pubmedqa"}
export TRAIN_FILE=${TRAIN_FILE:-"$DATA_DIR/train.parquet"}
export TEST_FILE=${TEST_FILE:-"$DATA_DIR/test.parquet"}

# --- PRM (set to empty string to disable) ---
export SEARCH_R1_PRM_PATH=${SEARCH_R1_PRM_PATH:-""}
export SEARCH_R1_PRM_BACKBONE=${SEARCH_R1_PRM_BACKBONE:-"/home/qianxiyu/models/Qwen2.5-7B-Instruct"}

# --- Cost-aware params ---
export SEARCH_R1_ALPHA=${SEARCH_R1_ALPHA:-"0.3"}
export SEARCH_R1_LAMBDA_INIT=${SEARCH_R1_LAMBDA_INIT:-"0.1"}
export SEARCH_R1_LAMBDA_LR=${SEARCH_R1_LAMBDA_LR:-"0.01"}
export SEARCH_R1_COST_BUDGET=${SEARCH_R1_COST_BUDGET:-"4.0"}

# --- Retriever ---
export RETRIEVER_URL=${RETRIEVER_URL:-"http://127.0.0.1:8000/retrieve"}
export RETRIEVER_TOPK=${RETRIEVER_TOPK:-"3"}

# --- Training ---
N_GPUS=${N_GPUS:-4}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-"scientific-search-cost-aware-grpo"}

python -m verl.trainer.main_ppo_scientific \
    data.train_files=$TRAIN_FILE \
    data.val_files=$TEST_FILE \
    data.train_batch_size=256 \
    data.val_batch_size=512 \
    data.max_prompt_length=4096 \
    data.max_response_length=500 \
    actor_rollout_ref.model.path=$MODEL_PATH \
    actor_rollout_ref.actor.optim.lr=5e-7 \
    actor_rollout_ref.actor.ppo_mini_batch_size=64 \
    actor_rollout_ref.actor.ppo_micro_batch_size=8 \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.grad_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size=32 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.4 \
    actor_rollout_ref.rollout.n_agent=5 \
    actor_rollout_ref.rollout.temperature=1.0 \
    actor_rollout_ref.ref.log_prob_micro_batch_size=32 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    critic.optim.lr=1e-5 \
    critic.model.path=$MODEL_PATH \
    critic.ppo_micro_batch_size=8 \
    critic.model.enable_gradient_checkpointing=False \
    critic.fsdp_config.param_offload=False \
    critic.fsdp_config.grad_offload=False \
    critic.fsdp_config.optimizer_offload=False \
    algorithm.kl_ctrl.kl_coef=0.001 \
    algorithm.adv_estimator=grpo \
    algorithm.state_masking=True \
    trainer.total_epochs=15 \
    trainer.save_freq=100 \
    trainer.test_freq=5 \
    trainer.project_name=$EXPERIMENT_NAME \
    trainer.experiment_name=$EXPERIMENT_NAME \
    trainer.n_gpus_per_node=$N_GPUS \
    trainer.nnodes=1 \
    trainer.save_path="verl_checkpoints/$EXPERIMENT_NAME" \
    retriever.url=$RETRIEVER_URL \
    retriever.topk=$RETRIEVER_TOPK \
    max_turns=6 \
    do_search=True
