#!/usr/bin/env bash
# =================================================================
# Baseline 3: Standard GRPO training on PaperSearchQA (4-GPU fast)
# =================================================================
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

# --- GPU ---
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1,2,3,4}"
IFS=',' read -r -a GPU_IDS <<< "$CUDA_VISIBLE_DEVICES"
N_GPUS="${#GPU_IDS[@]}"

# --- Model ---
export BASE_MODEL="${BASE_MODEL:-/ssd3/qianxiyu/models/Qwen2.5-7B-Instruct}"

# --- Data ---
export DATA_DIR="/ssd3/qianxiyu/data/papersearchqa/search_r1_format"
export TRAIN_FILE="$DATA_DIR/train.parquet"
export TEST_FILE="$DATA_DIR/test.parquet"

# --- Retriever ---
export RETRIEVER_URL="${RETRIEVER_URL:-http://127.0.0.1:8004/retrieve}"
export RETRIEVER_TOPK="${RETRIEVER_TOPK:-3}"

# --- Experiment ---
export EXPERIMENT_NAME="${EXPERIMENT_NAME:-papersearchqa-baseline3-grpo-qwen25-7b-instruct}"
export SAVE_DIR="/ssd3/qianxiyu/verl_checkpoints/$EXPERIMENT_NAME"

export VLLM_ATTENTION_BACKEND=XFORMERS

mkdir -p "$SAVE_DIR"

echo "============================================"
echo "Baseline 3: Standard GRPO on PaperSearchQA"
echo "Model: $BASE_MODEL"
echo "GPUs:  $CUDA_VISIBLE_DEVICES ($N_GPUS GPUs)"
echo "Retriever: $RETRIEVER_URL (topk=$RETRIEVER_TOPK)"
echo "============================================"

PYTHONUNBUFFERED=1 python3 -m verl.trainer.main_ppo \
    data.train_files=$TRAIN_FILE \
    data.val_files=$TEST_FILE \
    data.train_data_num=null \
    data.val_data_num=null \
    data.train_batch_size=64 \
    data.val_batch_size=128 \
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
    actor_rollout_ref.model.path=$BASE_MODEL \
    actor_rollout_ref.model.enable_gradient_checkpointing=true \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0.285 \
    actor_rollout_ref.actor.use_kl_loss=true \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.ppo_mini_batch_size=64 \
    actor_rollout_ref.actor.ppo_micro_batch_size=8 \
    actor_rollout_ref.actor.state_masking=true \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.grad_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.4 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.n_agent=3 \
    actor_rollout_ref.rollout.temperature=1.0 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size=32 \
    actor_rollout_ref.ref.log_prob_micro_batch_size=32 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    +trainer.val_only=false \
    +trainer.val_before_train=false \
    trainer.total_epochs=15 \
    trainer.total_training_steps=100 \
    trainer.save_freq=50 \
    trainer.test_freq=10 \
    trainer.logger=['console'] \
    trainer.project_name="PaperSearchQA" \
    trainer.experiment_name=$EXPERIMENT_NAME \
    trainer.n_gpus_per_node=$N_GPUS \
    trainer.nnodes=1 \
    trainer.default_hdfs_dir=null \
    trainer.default_local_dir=$SAVE_DIR \
    max_turns=3 \
    retriever.url=$RETRIEVER_URL \
    retriever.topk=$RETRIEVER_TOPK \
    2>&1 | tee "/ssd3/qianxiyu/logs/$EXPERIMENT_NAME.log"
