# 大模型逐用户正向人群判断评估

## 评估配置
- 输入样本：`/ssd3/qianxiyu/task/Finance_task/test_sample.json`
- 用户近期 query：最近 `7` 天、最多 `20` 条金融 query
- 模型：`/ssd3/qianxiyu/Qwen3-30B-A3B-Instruct-2507`
- batch_size=64, tp_size=2, max_model_len=8192

## 效果指标
- 总样本：4746，正样本：226，负样本：4520
- Accuracy：0.4149
- Precision：0.0491
- Recall：0.615
- F1：0.091
- 混淆矩阵：TP=139，FP=2690，FN=87，TN=1830

## 推理性能
- 推理耗时：415.4755 秒
- 平均 QPS：11.4231 用户/秒
- 平均耗时：0.087542 秒/用户
- 输入 tokens：2696035，输出 tokens：307685
- 输入 tok/s：6489.04
- 输出 tok/s：740.56
