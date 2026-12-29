# 正负画像规则 Top20 Day7 回测结果

## 任务说明

基于前面大模型总结得到的两类人群信息：

- 正向人群画像：投资决策者、选股/持仓/目标价/被套求助/主力行为/热点机会等。
- 负向人群画像：信息查询者、工具使用者、贷款信用卡、金价汇率、官网下载安装到、概念解释、K线图/走势图等。

将这些画像转成可执行规则，对每个用户的近期 query 做用户级判断：该用户是否属于正向人群。

## 评估口径

- 样本文件：`/ssd3/qianxiyu/task/Finance_task/test_sample.json`
- 总用户数：4746
- 正样本用户：226
- 负样本用户：4520
- Query 口径：每个用户最近 7 天、最多 20 条金融 query
- 判断粒度：用户级，不是单条 query 级
- 真实标签：使用样本中的用户级 `label`
- 规则脚本：`/ssd3/qianxiyu/task/Finance_task/persona_rule_eval.py`
- 详细结果：`/ssd3/qianxiyu/task/Finance_task/query_cluster_mining/persona_rule_eval_top20_d7.json`

## 回测指标

| 指标 | 数值 |
|------|------|
| Accuracy | 0.8744 |
| Precision | 0.0776 |
| Recall | 0.1504 |
| F1 | 0.1024 |
| TP | 34 |
| FP | 404 |
| FN | 192 |
| TN | 4116 |

## 与历史版本对比

对比历史版本：

`/ssd3/qianxiyu/task/Finance_task/top_compare_20260410_service_recover/top20_d7_service_balanced_recover_v3.json`

| 版本 | Precision | Recall | F1 | TP | FP | FN | TN |
|------|-----------|--------|----|----|----|----|----|
| service_balanced_recover_v3 | 0.0947 | 0.1018 | 0.0981 | 23 | 220 | 203 | 4300 |
| 正负画像规则 top20/day7 | 0.0776 | 0.1504 | 0.1024 | 34 | 404 | 192 | 4116 |

## 结论

正负画像规则相比 `service_balanced_recover_v3`：

- Recall 更高：0.1504 > 0.1018
- F1 略高：0.1024 > 0.0981
- Precision 更低：0.0776 < 0.0947
- TP 多召回 11 个：34 vs 23
- FP 增加 184 个：404 vs 220

整体看，基于正负人群画像生成的规则能够额外召回一部分正向人群，F1 有小幅提升，但 precision 下降，误伤更多。因此它更适合作为“补召回规则”或“候选特征”，不建议直接单独作为最终线上规则。

## 规则命中分布

### 正向规则

- `stock_pool`：1550
- `community`：1216
- `target_valuation`：692
- `buy_hold_decision`：183
- `explicit_recommend`：64
- `main_force_technical`：16
- `anxiety_help`：15

### 负向规则

- `loan_credit_bank`：1382
- `gold_fx_price`：1152
- `knowledge`：1018
- `static_info`：885
- `tool_platform`：796
- `chart_data`：609

## 可对 mentor 说明的话术

这版不是让大模型逐个用户判断，而是先用大模型总结正负人群画像，再把画像转成规则，对每个用户最近 7 天 top20 金融 query 做用户级正向判断。回测显示，这版规则相比 `top20_d7_service_balanced_recover_v3` 召回更高、F1 略高，但 precision 下降，说明画像规则对补召回有帮助，但需要继续压 FP 或作为组合特征使用。
