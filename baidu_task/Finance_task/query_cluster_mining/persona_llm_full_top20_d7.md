# 完整画像 prompt 逐用户正向人群判断评估

## 评估配置
- 输入样本：`/ssd3/qianxiyu/task/Finance_task/test_sample.json`
- 用户近期 query：最近 `7` 天、最多 `20` 条金融 query
- 模型：`/ssd3/qianxiyu/Qwen3-30B-A3B-Instruct-2507`
- batch_size=128, tp_size=2, max_model_len=8192

## Prompt 内容来源
- 正向 7 类画像：overall_summary_based_analysis.md
- 负向 7 类画像：negative_overall_analysis.md
- 强信号、易混淆边界、误判预防机制：positive_negative_persona_compare.md

## 效果指标
- 总样本：4746，正样本：226，负样本：4520
- Accuracy：0.8542
- Precision：0.0733
- Recall：0.177
- F1：0.1036
- 混淆矩阵：TP=40，FP=506，FN=186，TN=4014

## 推理性能
- 推理耗时：152.2261 秒
- 平均 QPS：31.1773 用户/秒
- 平均耗时：0.032075 秒/用户
- 输入 tokens：6791614，输出 tokens：102585
- 输入 tok/s：44615.3
- 输出 tok/s：673.9
