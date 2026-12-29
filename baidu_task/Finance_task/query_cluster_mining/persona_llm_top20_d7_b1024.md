# 大模型逐用户正向人群判断评估

## 评估配置
- 输入样本：`/ssd3/qianxiyu/task/Finance_task/test_sample.json`
- 用户近期 query：最近 `7` 天、最多 `20` 条金融 query
- 模型：`/ssd3/qianxiyu/Qwen3-30B-A3B-Instruct-2507`
- batch_size=1024, tp_size=2, max_model_len=8192

## 效果指标
- 总样本：4746，正样本：226，负样本：4520
- Accuracy：0.4071
- Precision：0.0559
- Recall：0.7212
- F1：0.1038
- 混淆矩阵：TP=163，FP=2751，FN=63，TN=1769

## 推理性能
- 推理耗时：34.2583 秒
- 平均 QPS：138.5357 用户/秒
- 平均耗时：0.007218 秒/用户
- 输入 tokens：2696035，输出 tokens：101711
- 输入 tok/s：78697.23
- 输出 tok/s：2968.94
