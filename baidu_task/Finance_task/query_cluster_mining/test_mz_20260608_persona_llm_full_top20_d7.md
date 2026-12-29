# 完整画像 prompt 逐用户正向人群判断评估

## 评估配置
- 输入样本：`/ssd3/qianxiyu/task/Finance_task/test_mz_20260608_for_persona.json`
- 用户近期 query：最近 `7` 天、最多 `20` 条金融 query
- 模型：`/ssd3/qianxiyu/Qwen3-30B-A3B-Instruct-2507`
- batch_size=1024, tp_size=2, max_model_len=8192

## Prompt 内容来源
- 正向 7 类画像：overall_summary_based_analysis.md
- 负向 7 类画像：negative_overall_analysis.md
- 强信号、易混淆边界、误判预防机制：positive_negative_persona_compare.md

## 效果指标
- 总样本：107932，正样本：0，负样本：107932
- Accuracy：0.8892
- Precision：0.0
- Recall：0.0
- F1：0.0
- 混淆矩阵：TP=0，FP=11959，FN=0，TN=95973

## 推理性能
- 推理耗时：1081.8303 秒
- 平均 QPS：99.768 用户/秒
- 平均耗时：0.010023 秒/用户
- 输入 tokens：154176889，输出 tokens：2288201
- 输入 tok/s：142514.86
- 输出 tok/s：2115.12
