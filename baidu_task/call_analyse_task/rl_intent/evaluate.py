"""
评估脚本：对比 RL 微调前后的意图识别效果
使用 vllm 加速推理

运行示例：
# 评估原始模型
CUDA_VISIBLE_DEVICES=2,3 python evaluate.py \
    --model_path /home/qianxiyu/Qwen3-30B-A3B-Instruct-2507 \
    --val_data /home/qianxiyu/task/call_analyse_task/rl_intent/val.json \
    --output /home/qianxiyu/task/call_analyse_task/rl_intent/eval_base.json

# 评估 RL 微调后的模型（需先合并 LoRA）
CUDA_VISIBLE_DEVICES=2,3 python evaluate.py \
    --model_path /home/qianxiyu/task/call_analyse_task/rl_intent/checkpoints/final_merged \
    --val_data /home/qianxiyu/task/call_analyse_task/rl_intent/val.json \
    --output /home/qianxiyu/task/call_analyse_task/rl_intent/eval_rl.json
"""
import json
import argparse
from vllm import LLM, SamplingParams
from reward import parse_model_output, normalize_bool

SYSTEM_PROMPT = """你是专业的电话营销质检分析师。根据通话记录，判断用户意图。

请严格按以下JSON格式输出，不要输出任何其他内容：
{"感兴趣": "是/否", "愿意加微信": "是/否", "理由": "简短说明"}

判断标准：
- 感兴趣=是：用户主动询问产品信息、表达积极意向、配合操作、持续对话超2分钟未明确拒绝
- 感兴趣=否：明确拒绝、无有效回应、中途挂断
- 愿意加微信=是：用户明确同意添加微信
- 愿意加微信=否：未提及、明确拒绝、无相关回应"""


def build_prompt(context: str, tokenizer=None) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"通话记录：\n{context}"},
    ]
    if tokenizer:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    # fallback 格式
    return f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n通话记录：\n{context}<|im_end|>\n<|im_start|>assistant\n"


def compute_metrics(results: list) -> dict:
    tp_i = fp_i = fn_i = tn_i = 0
    tp_w = fp_w = fn_w = tn_w = 0
    format_errors = 0

    for r in results:
        pred = r.get("pred", {})
        label = r.get("label", {})

        if pred is None:
            format_errors += 1
            pred = {}

        pi = normalize_bool(pred.get("感兴趣", ""))
        ti = normalize_bool(label.get("感兴趣", ""))
        pw = normalize_bool(pred.get("愿意加微信", ""))
        tw = normalize_bool(label.get("愿意加微信", ""))

        # 感兴趣混淆矩阵
        if ti is True:
            if pi is True: tp_i += 1
            else: fn_i += 1
        else:
            if pi is True: fp_i += 1
            else: tn_i += 1

        # 愿意加微信混淆矩阵
        if tw is True:
            if pw is True: tp_w += 1
            else: fn_w += 1
        else:
            if pw is True: fp_w += 1
            else: tn_w += 1

    def prf(tp, fp, fn):
        p = tp / (tp + fp) if (tp + fp) > 0 else 0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0
        return round(p, 4), round(r, 4), round(f1, 4)

    p_i, r_i, f1_i = prf(tp_i, fp_i, fn_i)
    p_w, r_w, f1_w = prf(tp_w, fp_w, fn_w)

    return {
        "total": len(results),
        "format_errors": format_errors,
        "感兴趣": {"precision": p_i, "recall": r_i, "f1": f1_i,
                   "TP": tp_i, "FP": fp_i, "FN": fn_i, "TN": tn_i},
        "愿意加微信": {"precision": p_w, "recall": r_w, "f1": f1_w,
                      "TP": tp_w, "FP": fp_w, "FN": fn_w, "TN": tn_w},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--val_data", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--tp_size", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    parser.add_argument(
        "--disable_custom_all_reduce",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    args = parser.parse_args()

    with open(args.val_data, "r", encoding="utf-8") as f:
        val_data = json.load(f)

    print(f"Loading model: {args.model_path}")
    llm = LLM(
        model=args.model_path,
        trust_remote_code=True,
        dtype="bfloat16",
        tensor_parallel_size=args.tp_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=4096,
        disable_custom_all_reduce=args.disable_custom_all_reduce,
    )
    tokenizer = llm.get_tokenizer()

    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=256,
    )

    # 构建 prompts
    prompts = []
    for item in val_data:
        # prompt 字段是 messages list
        if isinstance(item.get("prompt"), list):
            messages = item["prompt"]
            # 从 messages 中提取 context
            user_content = next((m["content"] for m in messages if m["role"] == "user"), "")
            context = user_content.replace("通话记录：\n", "")
        else:
            context = str(item.get("prompt", ""))
        prompts.append(build_prompt(context, tokenizer))

    print(f"Running inference on {len(prompts)} samples...")
    outputs = llm.generate(prompts, sampling_params)

    results = []
    for i, output in enumerate(outputs):
        text = output.outputs[0].text if output.outputs else ""
        parsed = parse_model_output(text)
        results.append({
            "session_id": val_data[i].get("session_id", ""),
            "sop_node": val_data[i].get("sop_node", ""),
            "label": val_data[i].get("label", {}),
            "raw_output": text,
            "pred": parsed,
        })

    metrics = compute_metrics(results)
    print("\n===== 评估结果 =====")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump({"metrics": metrics, "results": results}, f, ensure_ascii=False, indent=2)
    print(f"\n结果保存到: {args.output}")


if __name__ == "__main__":
    main()
