import os
from datasets import load_dataset

from llmcompressor import oneshot
from llmcompressor.modifiers.smoothquant import SmoothQuantModifier

# 关键：加这个
from llmcompressor.modifiers.quantization import QuantizationModifier, GPTQModifier


# =========================
# 配置
# =========================
model_name = "/ssd3/qianxiyu/models/Qwen3-8B"
save_dir = "/ssd3/qianxiyu/models/qwen3-8b-w8a8-gptq-llmcompressor"

calib_dataset_name = "llamafactory/alpaca_gpt4_zh"
calib_split = "train"

num_calib_samples = 512
max_length = 1024
seed = 42


def build_prompt(ex: dict) -> str:
    ins = (ex.get("instruction") or "").strip()
    inp = (ex.get("input") or "").strip()
    out = (ex.get("output") or "").strip()
    if inp:
        return f"### 指令：\n{ins}\n\n### 输入：\n{inp}\n\n### 回复：\n{out}"
    return f"### 指令：\n{ins}\n\n### 回复：\n{out}"


def make_calib_dataset():
    ds = load_dataset(calib_dataset_name, split=calib_split)
    ds = ds.shuffle(seed=seed).select(range(min(num_calib_samples, len(ds))))

    def _map(ex):
        return {"text": build_prompt(ex)}

    ds = ds.map(_map, remove_columns=ds.column_names)
    return ds


def main():
    os.makedirs(save_dir, exist_ok=True)
    calib_ds = make_calib_dataset()

    recipe = [
        # ① 先做 SmoothQuant（为 A8 做准备）
        SmoothQuantModifier(),

        # ② 定义量化配置：W8A8（权重8bit + 激活8bit）
        QuantizationModifier(
            targets="Linear",
            scheme="w8a8",
            weights={
                "num_bits": 8,
                "type": "int",
                "strategy": "channel",   # 权重常用 per-channel
            },
            activations={
                "num_bits": 8,
                "type": "int",
                "strategy": "tensor",    # 激活常用 per-tensor
            },
        ),

        # ③ GPTQ 在“已定义的权重量化配置”之上做误差优化
        GPTQModifier(
            targets="Linear",
            group_size=128,
            damp_percent=0.01,
            desc_act=False,
        ),
    ]

    oneshot(
        model=model_name,
        dataset=calib_ds,
        output_dir=save_dir,
        recipe=recipe,
        max_seq_length=max_length,
    )

    print("Done. Saved to:", save_dir)


if __name__ == "__main__":
    main()
