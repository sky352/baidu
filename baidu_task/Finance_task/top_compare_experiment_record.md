# top_compare 实验记录整理

整理范围：`/ssd3/qianxiyu/task/Finance_task/top_compare*` 下的历史实验产物。

整理时间：2026-06-04

## 1. 实验背景

本批实验围绕金融意图/投顾服务潜在人群识别任务展开，目标是在 4746 个用户样本上，通过不同的候选 query 截断、时间窗口、prompt 策略、二阶段校验与召回补偿策略，比较模型对正例用户的识别效果。

统一评估样本规模：

- 总用户数：4746
- 正样本数：226
- 负样本数：4520
- 主要指标：Accuracy、Precision、Recall、F1、TP/FP/FN/TN

主要模型与运行环境从日志看为：

- 模型：`/ssd3/qianxiyu/Qwen3-30B-A3B-Instruct-2507`
- 推理框架：vLLM
- 常见配置：`batch_size=64`，`top_n=20`，`top_days=7/15/30`，tensor parallel 通常为 2

## 2. 实验目录说明

| 目录 | 主要内容 | 说明 |
| --- | --- | --- |
| `top_compare_20260407_llm` | 基础 LLM topN 对比 | all/se、top10/top20/top50、dual prompt、当前 prompt 高召回版本 |
| `top_compare_20260408_precision` | precision/conservative prompt 对比 | 重点比较 top_days 与 precision/conservative 策略 |
| `top_compare_20260409_advisor` | advisor 策略 | 偏投顾服务关键词/方案检索，精度较高但召回极低 |
| `top_compare_20260409_rerank` | rerank/sequence/stage2/recover FN | 尝试排序、序列软判断、二阶段校验、离线补召回 |
| `top_compare_20260410_service_balanced` | service balanced | 服务意图 balanced 策略 |
| `top_compare_20260410_service_guard` | service recall guard | recall 策略加保护 |
| `top_compare_20260410_service_precision` | service precision | 高精度服务意图策略 |
| `top_compare_20260410_service_precision_v2` | service precision v2 | 高精度版本迭代 |
| `top_compare_20260410_service_precision_v3` | service precision v3 | 当前 precision 最高版本 |
| `top_compare_20260410_service_recall` | service recall | 服务意图召回版本 |
| `top_compare_20260410_service_recover` | service balanced recover | balanced 策略后的召回补偿版本 |

## 3. 2026-04-07：基础 LLM topN 对比

### 3.1 实验目的

验证基础 LLM 判断策略在不同候选范围下的表现：

- `all`：使用全部金融相关 query 候选。
- `se`：疑似只使用证券业或更窄范围候选。
- `top10/top20/top50`：控制输入 query 数量。
- `dual`：使用 dual prompt/双口径判断版本。
- `current_prompt`：当前 prompt 的高召回版本。

### 3.2 实验结果

| 实验 | Accuracy | Precision | Recall | F1 | TP | FP | FN | TN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `all_top10_dual` | 0.7381 | 0.0628 | 0.3230 | 0.1051 | 73 | 1090 | 153 | 3430 |
| `all_top20_dual` | 0.7059 | 0.0660 | 0.3938 | 0.1131 | 89 | 1259 | 137 | 3261 |
| `all_top50_dual` | 0.6827 | 0.0628 | 0.4071 | 0.1089 | 92 | 1372 | 134 | 3148 |
| `se_top10_dual` | 0.7408 | 0.0542 | 0.2699 | 0.0902 | 61 | 1065 | 165 | 3455 |
| `se_top20_dual` | 0.7183 | 0.0567 | 0.3142 | 0.0960 | 71 | 1182 | 155 | 3338 |
| `se_top50_dual` | 0.7099 | 0.0590 | 0.3407 | 0.1006 | 77 | 1228 | 149 | 3292 |
| `all_top20_d15_current_prompt` | 0.3883 | 0.0552 | 0.7345 | 0.1026 | 166 | 2843 | 60 | 1677 |

### 3.3 结论

- `all_top20_dual` 是该轮中 F1 最好的基础版本，F1 为 0.1131。
- `all_top50_dual` 召回略高于 top20，但 FP 增加较多，F1 下降。
- `se_*` 整体低于 `all_*`，说明过窄的候选范围会损失有效信号。
- `all_top20_d15_current_prompt` 召回最高，达到 0.7345，但 FP 达到 2843，Precision 仅 0.0552，不适合作为高精度方案，可作为召回候选池参考。

## 4. 2026-04-08：precision/conservative prompt 对比

### 4.1 实验目的

在基础 `top20` 思路上，通过调整时间窗口和 prompt 风格，比较 precision 与 conservative 策略：

- `top20_d7_precision`
- `top20_d15_precision`
- `top20_d30_precision`
- `top10_d30_conservative`
- `top20_d30_conservative`

### 4.2 实验结果

| 实验 | Accuracy | Precision | Recall | F1 | TP | FP | FN | TN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `top20_d7_precision` | 0.7929 | 0.0723 | 0.2832 | 0.1152 | 64 | 821 | 162 | 3699 |
| `top20_d15_precision` | 0.7724 | 0.0721 | 0.3186 | 0.1176 | 72 | 926 | 154 | 3594 |
| `top20_d30_precision` | 0.7560 | 0.0677 | 0.3230 | 0.1120 | 73 | 1005 | 153 | 3515 |
| `top10_d30_conservative` | 0.5860 | 0.0628 | 0.5531 | 0.1129 | 125 | 1864 | 101 | 2656 |
| `top20_d30_conservative` | 0.5320 | 0.0596 | 0.5973 | 0.1084 | 135 | 2130 | 91 | 2390 |

### 4.3 结论

- `top20_d15_precision` 是该轮 F1 最优，F1 为 0.1176。
- `top20_d7_precision` 是 precision subject to recall >= 0.2 条件下最优精度版本，Precision 为 0.0723，Recall 为 0.2832。
- `conservative` 系列显著提高召回，但 FP 增幅很大，Precision 没有同步提升。
- `d7/d15/d30` 对比看，扩大时间窗口可以提升召回，但会牺牲准确率并引入更多 FP。

## 5. 2026-04-09：advisor 策略

### 5.1 实验目的

尝试更偏“投顾服务/投顾方案/直播间/服务检索”的判断策略，希望提高预测为正的可信度。

### 5.2 实验结果

| 实验 | Accuracy | Precision | Recall | F1 | TP | FP | FN | TN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `top20_d7_advisor` | 0.9463 | 0.1463 | 0.0265 | 0.0449 | 6 | 35 | 220 | 4485 |

### 5.3 结论

- advisor 策略 Precision 明显高于前两轮基础实验，但 Recall 极低，仅 0.0265。
- 该策略适合做“高置信度命中”或精排补充特征，不适合作为主召回策略。

## 6. 2026-04-09：rerank / sequence / stage2 / recover FN 实验

### 6.1 实验目的

在 `top20_d7_precision` 基线基础上，探索多种后处理与二阶段策略：

- `scored`：打分式 rerank。
- `sequence` / `sequence_soft`：考虑 query 序列行为。
- `stage2_verify`：对一阶段正例候选做二阶段验证。
- `recover_fn_offline`：离线补召回，尝试找回 FN。

其中 `stage2` 日志显示：一阶段正例候选为 885 / 4746。

### 6.2 rerank / sequence / stage2 结果

| 实验 | Accuracy | Precision | Recall | F1 | TP | FP | FN | TN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `top20_d7_precision_scored` | 0.9250 | 0.0548 | 0.0354 | 0.0430 | 8 | 138 | 218 | 4382 |
| `top20_d7_precision_sequence` | 0.9008 | 0.0702 | 0.0885 | 0.0783 | 20 | 265 | 206 | 4255 |
| `top20_d7_precision_sequence_soft` | 0.8150 | 0.0711 | 0.2389 | 0.1095 | 54 | 706 | 172 | 3814 |
| `top20_d7_precision_stage2_verify` | 0.8685 | 0.0748 | 0.1549 | 0.1009 | 35 | 433 | 191 | 4087 |
| `top20_d7_precision_stage2_verify_balanced` | 0.8013 | 0.0727 | 0.2699 | 0.1146 | 61 | 778 | 165 | 3742 |
| `top20_d7_precision_stage2_verify_funnel` | 0.9469 | 0.0667 | 0.0088 | 0.0156 | 2 | 28 | 224 | 4492 |

### 6.3 recover FN 离线结果

| 实验 | Accuracy | Precision | Recall | F1 | TP | FP | FN | TN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `top20_d7_precision_recover_fn_offline` | 0.7676 | 0.0755 | 0.3451 | 0.1239 | 78 | 955 | 148 | 3565 |
| `top20_d7_precision_recover_fn_v2_offline` | 0.7217 | 0.0699 | 0.3938 | 0.1187 | 89 | 1184 | 137 | 3336 |
| `top20_d7_precision_recover_fn_v3_offline` | 0.7217 | 0.0699 | 0.3938 | 0.1187 | 89 | 1184 | 137 | 3336 |
| `top20_d7_precision_recover_fn_v4_offline` | 0.7398 | 0.0728 | 0.3805 | 0.1222 | 86 | 1095 | 140 | 3425 |
| `top20_d7_precision_recover_fn_v5_offline` | 0.7946 | 0.0806 | 0.3186 | 0.1287 | 72 | 821 | 154 | 3699 |
| `top20_d7_precision_recover_fn_v6_offline` | 0.7627 | 0.0763 | 0.3584 | 0.1258 | 81 | 981 | 145 | 3539 |

### 6.4 结论

- `recover_fn_v5_offline` 是全批实验中 F1 最高版本，F1 为 0.1287，同时 Precision 也达到 0.0806。
- `recover_fn_v2/v3` 召回最高，达到 0.3938，但 FP 较多，F1 低于 v5。
- `stage2_verify_balanced` 接近原始 `top20_d7_precision` 基线，但没有明显超过 recover FN 系列。
- `funnel` 过于严格，虽然 Accuracy 高，但 Recall 只有 0.0088，基本不可用作主策略。
- `scored` rerank 明显压低召回，不适合当前正样本稀疏场景。

## 7. 2026-04-10：service 系列实验

### 7.1 实验目的

围绕“投顾服务/金融服务意向”进一步拆分为高精度、召回、均衡、保护与补偿策略。

### 7.2 service precision / recall / balanced 结果

| 实验 | Accuracy | Precision | Recall | F1 | TP | FP | FN | TN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `top20_d7_service_balanced` | 0.9334 | 0.1121 | 0.0575 | 0.0760 | 13 | 103 | 213 | 4417 |
| `top20_d7_service_recall_guard_v1` | 0.9005 | 0.0729 | 0.0929 | 0.0817 | 21 | 267 | 205 | 4253 |
| `top20_d7_service_precision` | 0.9482 | 0.2059 | 0.0310 | 0.0538 | 7 | 27 | 219 | 4493 |
| `top20_d7_service_precision_v2` | 0.9490 | 0.2143 | 0.0265 | 0.0472 | 6 | 22 | 220 | 4498 |
| `top20_d7_service_precision_v3` | 0.9490 | 0.2333 | 0.0310 | 0.0547 | 7 | 23 | 219 | 4497 |
| `top20_d7_service_recall` | 0.8232 | 0.0652 | 0.2035 | 0.0988 | 46 | 659 | 180 | 3861 |

### 7.3 service recover 结果

| 实验 | Accuracy | Precision | Recall | F1 | TP | FP | FN | TN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `top20_d7_service_balanced_recover_v1` | 0.9328 | 0.1280 | 0.0708 | 0.0912 | 16 | 109 | 210 | 4411 |
| `top20_d7_service_balanced_recover_v2` | 0.9174 | 0.0971 | 0.0885 | 0.0926 | 20 | 186 | 206 | 4334 |
| `top20_d7_service_balanced_recover_v3` | 0.9109 | 0.0947 | 0.1018 | 0.0981 | 23 | 220 | 203 | 4300 |

### 7.4 结论

- `service_precision_v3` 是全批实验中 Precision 最高版本，Precision 为 0.2333，但 Recall 仅 0.0310。
- `service_recall` 将 Recall 提升到 0.2035，但 Precision 降至 0.0652，整体 F1 为 0.0988。
- `service_balanced_recover_v3` 在 service 系列中 F1 最高，F1 为 0.0981，但仍低于 2026-04-09 的 `recover_fn_v5_offline`。
- service 系列更适合作为“高置信服务意向”标签或精筛策略，而不是追求整体 F1 的主策略。

## 8. 横向最佳版本

| 目标 | 推荐实验 | 指标表现 | 说明 |
| --- | --- | --- | --- |
| 综合 F1 最优 | `top20_d7_precision_recover_fn_v5_offline` | F1 0.1287，Precision 0.0806，Recall 0.3186 | 当前综合最优 |
| Precision 最优 | `top20_d7_service_precision_v3` | Precision 0.2333，Recall 0.0310 | 适合高置信命中 |
| Recall 最优 | `all_top20_d15_current_prompt` | Recall 0.7345，Precision 0.0552 | 适合做宽召回候选池 |
| 较稳基线 | `top20_d15_precision` | F1 0.1176，Recall 0.3186 | 作为 precision prompt 基线 |
| 高召回但较低精度 | `top20_d30_conservative` | Recall 0.5973，Precision 0.0596 | FP 较多，需后续过滤 |

## 9. 阶段性结论

1. 单纯扩大输入范围可以提高召回，但 FP 增长很快，Precision 难以提升。
2. `all` 候选整体优于 `se` 候选，说明有效信号不限于窄证券业 query。
3. 高精度 service/advisor 策略能够显著提高 Precision，但因为判定过严，Recall 极低。
4. 二阶段 verify 如果过强，会把正例一起过滤掉；balanced 模式相对更可用。
5. recover FN 系列是当前最有效的方向，其中 `recover_fn_v5_offline` 在 Precision、Recall、F1 之间最均衡。
6. 如果线上需要分层策略，可以采用“宽召回 + 高精度标签 + recover 补偿”的组合，而不是单一 prompt。

## 10. 建议下一步

### 10.1 如果目标是整体效果

优先以 `top20_d7_precision_recover_fn_v5_offline` 为主版本继续迭代，重点分析：

- v5 比 v1/v4/v6 多保留下来的 TP 类型。
- v5 相比基线新增或减少的 FP 类型。
- 是否能在不增加 FP 的前提下，再补回 v6 中多出的部分 TP。

### 10.2 如果目标是高精度投放

优先以 `top20_d7_service_precision_v3` 做高置信正例池：

- 适合低量高质场景。
- 可作为强正例特征，而非唯一召回来源。
- 需要补充人工复核或与业务规则结合扩大覆盖。

### 10.3 如果目标是召回候选池

可以使用 `all_top20_d15_current_prompt` 或 `top20_d30_conservative` 作为宽召回入口：

- 宽召回后必须接二阶段过滤。
- 当前宽召回 Precision 偏低，不建议直接作为最终结果。

### 10.4 推荐组合策略

建议后续构造三层输出：

1. 高置信层：`service_precision_v3` / advisor 类规则。
2. 均衡层：`recover_fn_v5_offline`。
3. 召回候选层：`all_top20_d15_current_prompt` 或 conservative 类 prompt。

最终可根据业务容忍度选择不同阈值：

- 要少误伤：用高置信层。
- 要综合效果：用均衡层。
- 要尽量捞人：用召回候选层，再人工或模型二审。

## 11. 文件索引

关键汇总文件：

- `top_compare_20260407_llm/summary_dual_final.json`
- `top_compare_20260408_precision/summary_precision_compare.json`

关键最佳结果文件：

- `top_compare_20260409_rerank/top20_d7_precision_recover_fn_v5_offline.json`
- `top_compare_20260410_service_precision_v3/top20_d7_service_precision_v3.json`
- `top_compare_20260407_llm/all_top20_d15_current_prompt.json`

可视化文件：

- `top_compare_20260407_llm/overall_effect.svg`
- `top_compare_20260408_precision/summary_precision_compare.svg`
- `top_compare_20260408_precision/summary_precision_compare_v2.png`
