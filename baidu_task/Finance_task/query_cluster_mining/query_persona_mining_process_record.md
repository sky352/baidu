# 检索 Query 人群画像自动挖掘过程记录

## 1. 任务目标

本次任务想验证：是否可以不完全依赖人工经验规则，而是从正负样本用户的检索 query 中，通过“文本聚类 + 正负富集度计算 + 大模型总结”的方式，自动挖掘出正向人群画像、典型 query 特征和可用于后续判断的规则方向。

原始设想：

```text
样本中全量 query
正样本用户的 query 作为正向 query
负样本用户的 query 作为负向 query
        ↓
文本聚类得到 query 文本簇
        ↓
计算每个簇内 pos/neg 比例
        ↓
和全局 pos/neg 比例对比，得到 lift
        ↓
lift > 1 的簇认为是正向富集簇
        ↓
把正向富集簇 query 丢给大模型
        ↓
总结人群特点、判断规则、是否能挖出“股民/散户”画像
```

## 2. 数据与样本

样本文件：

`/ssd3/qianxiyu/task/Finance_task/test_sample.json`

样本结构：

- 用户级样本数：4746
- 正样本用户：226，`label=1`
- 负样本用户：4520，`label=0`
- 每个用户包含：`user_info`、`query_info`、`label`
- 每条 query 包含：`query`、`query_type`、`date`、`du`、`log_source`、`num` 等字段

有效 query 过滤口径：

- 只保留 `du >= 0`
- 只保留 `query_type` 一级类目为 `金融` 的 query
- 正样本用户产生的有效金融 query 记作 `pos query`
- 负样本用户产生的有效金融 query 记作 `neg query`

## 3. 文本聚类方法

聚类脚本：

`/ssd3/qianxiyu/task/Finance_task/query_cluster_mining.py`

聚类输出：

- 结构化结果：`/ssd3/qianxiyu/task/Finance_task/query_cluster_mining/query_cluster_summary.json`
- 可读报告：`/ssd3/qianxiyu/task/Finance_task/query_cluster_mining/query_cluster_report.md`
- 给大模型的正向簇 prompt：`/ssd3/qianxiyu/task/Finance_task/query_cluster_mining/positive_cluster_llm_prompt.md`

聚类实现：

- 中文分词：`jieba`
- 特征：分词 token + 2/3/4 字符 ngram
- 向量化：`TF-IDF`
- 聚类：`MiniBatchKMeans`
- 聚类数：120

聚类统计：

| 指标 | 数值 |
|------|------|
| raw_query_records | 96009 |
| unique_queries | 67213 |
| cluster_count | 120 |
| global_pos_query_count | 5664 |
| global_neg_query_count | 90345 |
| global_pos_neg_ratio | 0.062693 |
| positive_cluster_count | 53 |

## 4. lift 计算方式

每个簇里统计：

- `pos`：簇内来自正样本用户的 query 次数
- `neg`：簇内来自负样本用户的 query 次数
- `pos_users`：簇内涉及的正样本用户数
- `neg_users`：簇内涉及的负样本用户数

全局正负比例：

```text
global_pos_neg_ratio = global_pos_query_count / global_neg_query_count
                     = 5664 / 90345
                     = 0.062693
```

每个簇的正向富集度：

```text
cluster_pos_neg_ratio = cluster_pos / cluster_neg
lift = cluster_pos_neg_ratio / global_pos_neg_ratio
```

含义：

- `lift > 1`：该簇中正样本 query 的占比高于全局平均，可以认为是正向富集簇
- `lift = 1`：该簇正负比例接近全局平均
- `lift < 1`：该簇更偏负向或普通信息查询

## 5. 正向富集簇示例

可读报告：

`/ssd3/qianxiyu/task/Finance_task/query_cluster_mining/query_cluster_report.md`

部分正向簇示例：

| cluster | lift | pos | neg | 主题倾向 |
|---------|------|-----|-----|----------|
| cluster_60 | 2.0132 | 26 | 206 | 还有希望、会涨吗、怎么办 |
| cluster_23 | 1.9080 | 50 | 418 | 目标价、2026目标价 |
| cluster_113 | 1.7428 | 46 | 421 | 估值、合理估值 |
| cluster_42 | 1.6232 | 52 | 511 | 股票股吧 |
| cluster_28 | 1.6085 | 24 | 238 | 重大利好 |

这些簇不是绝对正样本簇，因为负样本 query 数仍然更多；它们的意义是“相对全局更偏正向”。

## 6. 大模型逐簇总结

逐簇总结脚本：

`/ssd3/qianxiyu/task/Finance_task/summarize_query_clusters_llm.py`

使用模型：

`/ssd3/qianxiyu/Qwen3-30B-A3B-Instruct-2507`

逐簇总结输出：

- JSON：`/ssd3/qianxiyu/task/Finance_task/query_cluster_mining/cluster_llm_summaries.json`
- Markdown：`/ssd3/qianxiyu/task/Finance_task/query_cluster_mining/cluster_llm_summaries.md`

每个正向簇给大模型的输入包括：

- cluster_id
- lift、pos、neg、pos_users、neg_users 等指标
- top terms
- 正样本 query 示例
- 高频 query 示例

要求大模型输出：

- 簇主题
- 人群画像
- 正向信号
- 负向/噪声信号
- 判断规则
- 是否能泛化到“股民/散户”特征
- 置信度说明

## 7. 正向整体画像总结

由于逐簇总结偏具体，后续又做了整体归纳。

整体总结脚本：

`/ssd3/qianxiyu/task/Finance_task/summarize_cluster_overall_llm.py`

输出文件：

- 基于多个簇 query 的整体分析：`/ssd3/qianxiyu/task/Finance_task/query_cluster_mining/overall_query_based_analysis.md`
- 基于逐簇总结再整体归纳：`/ssd3/qianxiyu/task/Finance_task/query_cluster_mining/overall_summary_based_analysis.md`
- 两种方式对比：`/ssd3/qianxiyu/task/Finance_task/query_cluster_mining/overall_cluster_analysis_compare.md`

推荐主交付文件：

`/ssd3/qianxiyu/task/Finance_task/query_cluster_mining/overall_summary_based_analysis.md`

大模型归纳出的 7 类正向画像：

1. 焦虑型散户：持仓被套，情绪主导决策
2. 价值焦虑型投资者：长期持有者，反复验证决策合理性
3. 技术依赖型散户：迷信主力行为与技术指标，寻求“抄作业”路径
4. 信息整合型用户：主动筛选龙头股与概念股，构建投资清单
5. 未来预期型投资者：关注长期目标价与估值，依赖外部预测
6. 事件驱动型投机者：追逐“最受益”“重大利好”等短期机会
7. 社区互动型用户：深度参与股吧讨论，关注情绪与动态

## 8. “股民”关键词专项检查

专项检查文件：

`/ssd3/qianxiyu/task/Finance_task/query_cluster_mining/stockholder_keyword_check.md`

检查结论：

| 关键词 | pos_q | neg_q | lift | 结论 |
|--------|-------|-------|------|------|
| 股民 | 4 | 94 | 0.679 | 字面词不强，不是正向富集关键词 |
| 散户 | 27 | 210 | 2.051 | 明显正向富集 |
| 跌停 | 35 | 201 | 2.777 | 明显正向富集 |

结论：

- 没有直接自动挖出“股民”这个字面关键词
- 但挖出了更泛化的“散户/股民型用户画像”
- 典型特征包括：被套焦虑、跌停怎么办、主力行为、目标价、长期持有、概念股/龙头股筛选等

## 9. 负向画像与正负差异

为了验证正向人群是否和负向人群有明显差异，又对负向富集簇做了总结。

负向总结脚本：

`/ssd3/qianxiyu/task/Finance_task/summarize_negative_clusters_llm.py`

输出文件：

- 负向画像：`/ssd3/qianxiyu/task/Finance_task/query_cluster_mining/negative_overall_analysis.md`
- 正负差异：`/ssd3/qianxiyu/task/Finance_task/query_cluster_mining/positive_negative_persona_compare.md`
- 合并版：`/ssd3/qianxiyu/task/Finance_task/query_cluster_mining/negative_and_compare_analysis.md`

负向 7 类画像：

1. 信息查询型用户
2. 金融工具与服务使用者
3. 基础金融知识学习者
4. 市场情绪与热点追踪者
5. 数据与图表查看者
6. 长期价值观察者
7. 平台与工具使用者

核心差异：

```text
正向人群：投资决策者
- 关注买不买、持不持、目标价、被套怎么办、主力行为、利好机会
- 有明显决策动作、情绪焦虑、收益诉求

负向人群：信息消费者 / 工具使用者
- 关注金价、汇率、基金净值、贷款、信用卡、K线图、官网、下载、概念解释
- 更多是查信息、用工具、学概念，不直接暴露投资决策需求
```

## 10. 后续用户级回测结果

在画像挖掘后，尝试了两种用户级判断：

1. 画像转规则：把正负画像转成规则，对用户近期 query 做判断
2. 大模型逐用户判断：把用户近期 query 丢给 Qwen，让模型直接判断是否正向

### 10.1 画像规则版

脚本：

`/ssd3/qianxiyu/task/Finance_task/persona_rule_eval.py`

结果文件：

- 详细 JSON：`/ssd3/qianxiyu/task/Finance_task/query_cluster_mining/persona_rule_eval_top20_d7.json`
- 报告：`/ssd3/qianxiyu/task/Finance_task/query_cluster_mining/persona_rule_eval_top20_d7.md`
- 汇总：`/ssd3/qianxiyu/task/Finance_task/query_cluster_mining/persona_rule_top20_d7_result_summary.md`

评估口径：

- 最近 7 天
- 最多 20 条金融 query
- 用户级判断

指标：

| 指标 | 数值 |
|------|------|
| Precision | 0.0776 |
| Recall | 0.1504 |
| F1 | 0.1024 |
| TP | 34 |
| FP | 404 |
| FN | 192 |
| TN | 4116 |
| QPS | 508.14 用户/秒 |

### 10.2 大模型逐用户判断版

简化 prompt 脚本：

`/ssd3/qianxiyu/task/Finance_task/persona_llm_judge.py`

完整画像 prompt 脚本：

`/ssd3/qianxiyu/task/Finance_task/persona_llm_full_prompt_judge.py`

结果文件：

- 简化 prompt，batch=1024：`/ssd3/qianxiyu/task/Finance_task/query_cluster_mining/persona_llm_top20_d7_b1024.json`
- 简化 prompt 报告：`/ssd3/qianxiyu/task/Finance_task/query_cluster_mining/persona_llm_top20_d7_b1024.md`
- 完整 prompt：`/ssd3/qianxiyu/task/Finance_task/query_cluster_mining/persona_llm_full_top20_d7.json`
- 完整 prompt 报告：`/ssd3/qianxiyu/task/Finance_task/query_cluster_mining/persona_llm_full_top20_d7.md`

指标对比：

| 版本 | QPS | Precision | Recall | F1 | TP | FP | FN | TN |
|------|-----|-----------|--------|----|----|----|----|----|
| LLM 简化 prompt batch=64 | 11.42 | 0.0491 | 0.6150 | 0.0910 | 139 | 2690 | 87 | 1830 |
| LLM 简化 prompt batch=1024 | 138.54 | 0.0559 | 0.7212 | 0.1038 | 163 | 2751 | 63 | 1769 |
| LLM 完整画像 prompt batch=128 | 31.18 | 0.0733 | 0.1770 | 0.1036 | 40 | 506 | 186 | 4014 |
| 画像规则版 top20/day7 | 508.14 | 0.0776 | 0.1504 | 0.1024 | 34 | 404 | 192 | 4116 |

## 11. 阶段性结论

1. 聚类 + lift 能找到相对正向富集的 query 簇。
   - 正向簇不是“全是正样本”，而是正样本 query 相对全局更集中。
   - 这些簇能覆盖目标价、估值、被套、跌停、股吧、重大利好、龙头股等投资决策相关语义。

2. 大模型能基于正向簇总结出泛化人群画像。
   - 没有直接挖出“股民”字面关键词。
   - 但挖出了“散户/股民型用户”的泛化画像。

3. 正负画像差异明显。
   - 正向更偏投资决策、动作、情绪、求助。
   - 负向更偏查信息、看数据、用工具、学概念。

4. 画像用于用户级判断时有一定效果，但还不能直接作为最终规则。
   - 规则版 precision 相对更高，误伤少，但 recall 低。
   - LLM 简化 prompt recall 高，但 FP 多。
   - 完整 prompt precision 更好，recall 降低。

5. 后续更合理的方向是把画像作为候选特征或补召回链路。
   - 规则版可作为高置信过滤。
   - LLM 版可用于补召回或离线分析。
   - 若要上线，需要继续做 FP/FN 分析和人工标注验证。

## 12. 交付文件索引

### 聚类与正向簇

- `/ssd3/qianxiyu/task/Finance_task/query_cluster_mining.py`
- `/ssd3/qianxiyu/task/Finance_task/query_cluster_mining/query_cluster_summary.json`
- `/ssd3/qianxiyu/task/Finance_task/query_cluster_mining/query_cluster_report.md`
- `/ssd3/qianxiyu/task/Finance_task/query_cluster_mining/positive_cluster_llm_prompt.md`

### 大模型逐簇总结

- `/ssd3/qianxiyu/task/Finance_task/summarize_query_clusters_llm.py`
- `/ssd3/qianxiyu/task/Finance_task/query_cluster_mining/cluster_llm_summaries.json`
- `/ssd3/qianxiyu/task/Finance_task/query_cluster_mining/cluster_llm_summaries.md`

### 整体正向画像

- `/ssd3/qianxiyu/task/Finance_task/summarize_cluster_overall_llm.py`
- `/ssd3/qianxiyu/task/Finance_task/query_cluster_mining/overall_query_based_analysis.md`
- `/ssd3/qianxiyu/task/Finance_task/query_cluster_mining/overall_summary_based_analysis.md`
- `/ssd3/qianxiyu/task/Finance_task/query_cluster_mining/overall_cluster_analysis_compare.md`

### 股民专项

- `/ssd3/qianxiyu/task/Finance_task/query_cluster_mining/stockholder_keyword_check.md`

### 负向画像与正负对比

- `/ssd3/qianxiyu/task/Finance_task/summarize_negative_clusters_llm.py`
- `/ssd3/qianxiyu/task/Finance_task/query_cluster_mining/negative_overall_analysis.md`
- `/ssd3/qianxiyu/task/Finance_task/query_cluster_mining/positive_negative_persona_compare.md`
- `/ssd3/qianxiyu/task/Finance_task/query_cluster_mining/negative_and_compare_analysis.md`

### 用户级回测

- `/ssd3/qianxiyu/task/Finance_task/persona_rule_eval.py`
- `/ssd3/qianxiyu/task/Finance_task/query_cluster_mining/persona_rule_eval_top20_d7.json`
- `/ssd3/qianxiyu/task/Finance_task/query_cluster_mining/persona_rule_eval_top20_d7.md`
- `/ssd3/qianxiyu/task/Finance_task/query_cluster_mining/persona_rule_top20_d7_result_summary.md`
- `/ssd3/qianxiyu/task/Finance_task/persona_llm_judge.py`
- `/ssd3/qianxiyu/task/Finance_task/persona_llm_full_prompt_judge.py`
- `/ssd3/qianxiyu/task/Finance_task/query_cluster_mining/persona_llm_top20_d7_b1024.json`
- `/ssd3/qianxiyu/task/Finance_task/query_cluster_mining/persona_llm_top20_d7_b1024.md`
- `/ssd3/qianxiyu/task/Finance_task/query_cluster_mining/persona_llm_full_top20_d7.json`
- `/ssd3/qianxiyu/task/Finance_task/query_cluster_mining/persona_llm_full_top20_d7.md`
