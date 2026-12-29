from awq import AutoAWQForCausalLM
from transformers import AutoTokenizer
import torch

# 路径配置
model_path = "/ssd3/qianxiyu/Qwen3-30B-A3B-Instruct-2507" # 你现在的模型
save_path = "/ssd3/qianxiyu/Qwen3-30B-AWQ-Final"

# 1. 加载模型（如果 W8A16 直接加载有问题，建议加载 FP16 原版）
# 如果你只有量化版，AutoAWQ 尝试加载时可能会报错，通常建议从原始 FP16 权重转换
model = AutoAWQForCausalLM.from_pretrained(model_path, device_map="auto", trust_remote_code=True)
tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

# 2. 配置量化参数
# 对于 A800，我们通常选择 4-bit 量化，这能让推理速度起飞
quant_config = { 
    "zero_point": True, 
    "q_group_size": 128, 
    "w_bit": 4, 
    "version": "GEMM" 
}

# 3. 执行量化 (这一步在 A800 上大约需要 10-20 分钟)
print("开始量化...")
model.quantize(tokenizer, quant_config=quant_config,max_calib_samples=1024, 
    max_calib_seq_len=512)

# 4. 保存转换后的模型
print(f"量化完成，正在保存至 {save_path}")
model.save_quantized(save_path)
tokenizer.save_pretrained(save_path)