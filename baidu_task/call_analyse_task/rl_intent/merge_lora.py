"""
合并 LoRA 权重到基础模型，生成可直接用 vllm 推理的完整模型
"""
import os
import argparse
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel


def merge_lora(base_model_path: str, lora_path: str, output_path: str):
    print(f"Loading base model: {base_model_path}")
    model = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        torch_dtype=torch.bfloat16,
        device_map="cpu",
        trust_remote_code=True,
    )

    print(f"Loading LoRA adapter: {lora_path}")
    model = PeftModel.from_pretrained(model, lora_path)

    print("Merging LoRA weights...")
    model = model.merge_and_unload()

    Path(output_path).mkdir(parents=True, exist_ok=True)
    print(f"Saving merged model to: {output_path}")
    model.save_pretrained(output_path, safe_serialization=True)

    tokenizer = AutoTokenizer.from_pretrained(base_model_path, trust_remote_code=True)
    tokenizer.save_pretrained(output_path)
    print("Done.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model", default=os.environ.get("MODEL_DIR", "/home/qianxiyu/Qwen3-30B-A3B-Instruct-2507"))
    parser.add_argument("--lora_path", required=True,
                        help="LoRA checkpoint 路径，如 checkpoints/checkpoint-60")
    parser.add_argument("--output", required=True,
                        help="合并后模型保存路径")
    args = parser.parse_args()
    merge_lora(args.base_model, args.lora_path, args.output)
