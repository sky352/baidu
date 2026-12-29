"""
GRPO 训练主脚本
使用 trl GRPOTrainer 对 Qwen3-30B-A3B 做强化学习微调

运行示例：
CUDA_VISIBLE_DEVICES=0 python train_grpo.py \
    --model_path /home/qianxiyu/Qwen3-30B-A3B-Instruct-2507 \
    --train_data /home/qianxiyu/task/call_analyse_task/rl_intent/train.json \
    --val_data /home/qianxiyu/task/call_analyse_task/rl_intent/val.json \
    --output_dir /home/qianxiyu/task/call_analyse_task/rl_intent/checkpoints \
    --num_train_epochs 3 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 4 \
    --num_generations 2 \
    --use_vllm \
    --vllm_mode server \
    --vllm_server_base_url http://127.0.0.1:8000 \
    --vllm_gpu_memory_utilization 0.8
"""
import os
import json
import argparse
import inspect
import logging
from pathlib import Path

import torch
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, TaskType
from trl import GRPOConfig, GRPOTrainer

from reward import reward_fn


# ===========================
# 抑制 vLLM server 高频 access log（/update_named_param/ 等）
# ===========================
class _FrequentEndpointFilter(logging.Filter):
    """只显示前 max_show 次匹配的 access log 行，后续静默。"""
    def __init__(self, keywords: list, max_show: int = 2):
        super().__init__()
        self._keywords = keywords
        self._max_show = max_show
        self._counts: dict = {}

    def filter(self, record: logging.LogRecord) -> bool:
        msg = record.getMessage()
        for kw in self._keywords:
            if kw in msg:
                cnt = self._counts.get(kw, 0) + 1
                self._counts[kw] = cnt
                return cnt <= self._max_show
        return True

_frequent_filter = _FrequentEndpointFilter(
    keywords=["/update_named_param/", "/reset_prefix_cache/"],
    max_show=2,
)
for _logger_name in ("uvicorn.access", "uvicorn", "fastapi"):
    logging.getLogger(_logger_name).addFilter(_frequent_filter)


# ===========================
# 数据加载
# ===========================
def load_dataset_from_json(path: str) -> Dataset:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return Dataset.from_list(data)


# ===========================
# Reward wrapper（适配 trl 接口）
# ===========================
def make_reward_fn(tokenizer):
    """
    trl GRPOTrainer 的 reward_funcs 接受:
      completions: list[str]  (模型生成的文本，已解码)
      **kwargs: 包含 dataset 中其他字段，如 label
    """
    def _reward(completions, label, **kwargs):
        return reward_fn(completions, label)
    return _reward


# ===========================
# GRPO 配置兼容层
# ===========================
def build_grpo_config(**kwargs):
    """仅传入当前 trl 版本支持的字段，避免版本差异直接报错。"""
    signature = inspect.signature(GRPOConfig.__init__)
    supported_fields = set(signature.parameters.keys()) - {"self"}

    alias_map = {
        "eval_strategy": ["evaluation_strategy"],
    }

    normalized_kwargs = {}
    ignored_fields = []

    for key, value in kwargs.items():
        if key in supported_fields:
            normalized_kwargs[key] = value
            continue

        matched_alias = next(
            (alias for alias in alias_map.get(key, []) if alias in supported_fields),
            None,
        )
        if matched_alias is not None:
            normalized_kwargs[matched_alias] = value
        else:
            ignored_fields.append(key)

    if ignored_fields:
        print(
            "Ignoring unsupported GRPOConfig fields for this trl version: "
            + ", ".join(sorted(ignored_fields))
        )

    return GRPOConfig(**normalized_kwargs)


# ===========================
# 主训练流程
# ===========================
def main():
    project_dir = os.environ.get("PROJECT_DIR", "/home/qianxiyu/task/call_analyse_task/rl_intent")
    default_model_path = os.environ.get("MODEL_DIR", "/home/qianxiyu/Qwen3-30B-A3B-Instruct-2507")
    default_train_data = os.environ.get("TRAIN_DATA", str(Path(project_dir) / "train.json"))
    default_val_data = os.environ.get("VAL_DATA", str(Path(project_dir) / "val.json"))
    default_output_dir = os.environ.get("OUTPUT_DIR", str(Path(project_dir) / "checkpoints"))

    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default=default_model_path)
    parser.add_argument("--train_data", default=default_train_data)
    parser.add_argument("--val_data", default=default_val_data)
    parser.add_argument("--output_dir", default=default_output_dir)
    parser.add_argument("--num_train_epochs", type=int, default=3)
    parser.add_argument("--per_device_train_batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4)
    parser.add_argument("--num_generations", type=int, default=2,
                        help="GRPO每个prompt生成的候选数量（G值）")
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--max_steps", type=int, default=-1)
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--use_4bit", action="store_true", default=False,
                        help="使用4bit量化（显存不足时开启）")
    parser.add_argument("--disable_gradient_checkpointing", action="store_true", default=False,
                        help="禁用gradient checkpointing，用于排查CheckpointError")
    parser.add_argument("--use_vllm", action="store_true", default=False,
                        help="启用 TRL 的 vLLM rollout 生成")
    parser.add_argument("--vllm_mode", default="server",
                        help="vLLM 模式，如 server")
    parser.add_argument("--vllm_tensor_parallel_size", type=int, default=1,
                        help="vLLM rollout 的 tensor parallel 大小")
    parser.add_argument("--vllm_gpu_memory_utilization", type=float, default=0.8,
                        help="vLLM 显存利用率")
    parser.add_argument("--vllm_max_model_length", type=int, default=None,
                        help="vLLM 最大模型长度")
    parser.add_argument("--vllm_server_host", default=os.environ.get("VLLM_HOST", "127.0.0.1"),
                        help="vLLM server host")
    parser.add_argument("--vllm_server_port", type=int, default=int(os.environ.get("VLLM_PORT", "8000")),
                        help="vLLM server port")
    parser.add_argument("--vllm_server_base_url", default=os.environ.get("VLLM_BASE_URL", "http://127.0.0.1:8000"),
                        help="vLLM server base url")
    parser.add_argument("--torch_empty_cache_steps", type=int, default=1,
                        help="每隔多少步主动 empty_cache，减轻显存碎片")
    parser.add_argument("--max_prompt_length", type=int, default=512,
                        help="prompt 最大长度，超出截断，减少显存占用")
    args = parser.parse_args()

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    # ===========================
    # 加载 tokenizer
    # ===========================
    print(f"Loading tokenizer from {args.model_path}")
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        padding_side="left",
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # ===========================
    # 加载模型（LoRA + 可选4bit）
    # ===========================
    print(f"Loading model from {args.model_path}")
    if args.use_4bit:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            args.model_path,
            quantization_config=bnb_config,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            args.model_path,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
        )

    model.config.use_cache = False
    if hasattr(model, "generation_config") and model.generation_config is not None:
        model.generation_config.use_cache = False

    # LoRA 配置（针对 MoE 模型，只训练 attention 层）
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        bias="none",
    )
    model = get_peft_model(model, lora_config, autocast_adapter_dtype=False)
    model = model.to(dtype=torch.bfloat16)

    if args.disable_gradient_checkpointing:
        model.gradient_checkpointing_disable()
        print("Gradient checkpointing disabled for debugging.")
    else:
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        print("Gradient checkpointing enabled.")

    model.print_trainable_parameters()

    # ===========================
    # 加载数据集
    # ===========================
    train_dataset = load_dataset_from_json(args.train_data)
    val_dataset = load_dataset_from_json(args.val_data)
    print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}")

    # ===========================
    # GRPO 配置
    # ===========================
    grpo_config = build_grpo_config(
        output_dir=args.output_dir,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        max_steps=args.max_steps,
        num_generations=args.num_generations,
        max_completion_length=args.max_new_tokens,
        temperature=0.7,          # 生成多样性
        top_p=0.9,
        logging_steps=5,
        save_steps=20,
        eval_steps=20,
        eval_strategy="steps",
        bf16=True,
        gradient_checkpointing=(not args.disable_gradient_checkpointing),
        remove_unused_columns=False,
        report_to="none",
        use_vllm=args.use_vllm,
        vllm_mode=args.vllm_mode,
        vllm_tensor_parallel_size=args.vllm_tensor_parallel_size,
        vllm_gpu_memory_utilization=args.vllm_gpu_memory_utilization,
        vllm_max_model_length=args.vllm_max_model_length,
        vllm_server_host=args.vllm_server_host,
        vllm_server_port=args.vllm_server_port,
        vllm_server_base_url=args.vllm_server_base_url,
        torch_empty_cache_steps=args.torch_empty_cache_steps,
        max_prompt_length=args.max_prompt_length,
        # GRPO 特有参数
        beta=0.04,                 # KL 散度系数，防止偏离太远
        epsilon=0.2,               # clip 范围
    )

    # ===========================
    # 启动训练
    # ===========================
    reward_function = make_reward_fn(tokenizer)

    trainer = GRPOTrainer(
        model=model,
        args=grpo_config,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        reward_funcs=reward_function,
        processing_class=tokenizer,
    )

    print("Starting GRPO training...")
    trainer.train()

    # 保存最终模型
    final_path = Path(args.output_dir) / "final"
    trainer.save_model(str(final_path))
    tokenizer.save_pretrained(str(final_path))
    print(f"Model saved to {final_path}")


if __name__ == "__main__":
    main()
