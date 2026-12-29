# 大模型人群分层挖掘任务汇总

## 任务目标

给定一个金融检索 query 二分类样本：

- 正样本：用户级 `label=1`，共 226 个用户；
- 负样本：用户级 `label=0`，共 4520 个用户。

不依赖人工经验规则，尝试用大模型（`Qwen3-30B-A3B-Instruct-2507`）自动挖掘两类人群画像，并回测画像生成的规则和大模型本身对用户级正向人群的判别能力。

## 整体方法

整个任务分三段：

```text
第一段：聚类挖掘
- 取每个用户全量金融 query
- jieba + 字符 ngram + TF-IDF + MiniBatchKMeans 聚类
- 计算每簇相对全局正负比的 lift，筛选正向/负向富集簇

第二段：单簇大模型总结
- 把正向富集簇的代表 query 丢给 Qwen3-30B-A3B
- 逐簇总结人群画像、判断规则、典型信号

第三段：整体画像与负向对照
- 多簇整体归纳为高阶画像
- 用同样方式总结负向富集簇
- 比较正负画像差异
- 把画像转成可执行规则，做用户级回测
- 用大模型直接逐用户判断，做用户级回测
```

## 第一段：聚类挖掘

文件：

- 脚本：`/ssd3/qianxiyu/task/Finance_task/query_cluster_mining.py`
- 聚类结果：`/ssd3/qianxiyu/task/Finance_task/query_cluster_mining/query_cluster_summary.json`
- 簇报告：`/ssd3/qianxiyu/task/Finance_task/query_cluster_mining/query_cluster_report.md`
- 大模型输入 prompt：`/ssd3/qianxiyu/task/Finance_task/query_cluster_mining/positive_cluster_llm_prompt.md`

关键统计：

- raw_query_records：`96009`
- unique_queries：`67213`
- 簇数：`120`
- global_pos_query_count：`5664`
- global_neg_query_count：`90345`
- global_pos_neg_ratio：`0.062693`
- positive_cluster_count：`53`

## 第二段：单簇大模型总结

文件：

- 脚本：`/ssd3/qianxiyu/task/Finance_task/summarize_query_clusters_llm.py`
- 单簇结构化结果：`/ssd3/qianxiyu/task/Finance_task/query_cluster_mining/cluster_llm_summaries.json`
- 单簇可读报告：`/ssd3/qianxiyu/task/Finance_task/query_cluster_mining/cluster_llm_summaries.md`

每簇输出：

- `cluster_id`
- `theme`：主题
- `crowd_profile`：人群画像
- `positive_signals`：正向信号词
- `negative_or_noise_signals`：负向/噪声词
- `rules`：判断规则
- `stockholder_feature`：是否对应“股民/散户”泛化画像
- `confidence_comment`：置信度说明

## 第三段：整体画像与负向对照

### 1. 正向整体画像

文件：

- 方式一（按簇 query 整体分析）：`/ssd3/qianxiyu/task/Finance_task/query_cluster_mining/overall_query_based_analysis.md`
- 方式二（按单簇总结再整体归纳）：`/ssd3/qianxiyu/task/Finance_task/query_cluster_mining/overall_summary_based_analysis.md`（推荐主交付）
- 两种方式对比：`/ssd3/qianxiyu/task/Finance_task/query_cluster_mining/overall_cluster_analysis_compare.md`
- 脚本：`/ssd3/qianxiyu/task/Finance_task/summarize_cluster_overall_llm.py`

7 类高阶正向画像：

1. 焦虑型散户：持仓被套，情绪主导决策
2. 价值焦虑型投资者：长期持有者，反复验证决策合理性
3. 技术依赖型散户：迷信主力行为与技术指标
4. 信息整合型用户：主动筛选龙头股与概念股
5. 未来预期型投资者：关注长期目标价与估值
6. 事件驱动型投机者：追逐“最受益”“重大利好”
7. 社区互动型用户：深度参与股吧讨论

### 2. “股民”专项检查

文件：`/ssd3/qianxiyu/task/Finance_task/query_cluster_mining/stockholder_keyword_check.md`

- 字面“股民”不强：pos_q=4, neg_q=94, lift=0.679
- 泛化“散户”：pos_q=27, neg_q=210, lift=2.051
- 跌停：pos_q=35, neg_q=201, lift=2.777

### 3. 负向人群画像

文件：

- 负向报告：`/ssd3/qianxiyu/task/Finance_task/query_cluster_mining/negative_overall_analysis.md`
- 正负差异对比：`/ssd3/qianxiyu/task/Finance_task/query_cluster_mining/positive_negative_persona_compare.md`
- 合并版：`/ssd3/qianxiyu/task/Finance_task/query_cluster_mining/negative_and_compare_analysis.md`
- 脚本：`/ssd3/qianxiyu/task/Finance_task/summarize_negative_clusters_llm.py`

7 类高阶负向画像：

1. 信息查询型用户
2. 金融工具与服务使用者
3. 基础金融知识学习者
4. 市场情绪与热点追踪者
5. 数据与图表查看者
6. 长期价值观察者
7. 平台与工具使用者

核心差异：负向是“信息消费者/工具使用者”，正向是“投资决策者”。

## 第四段：用户级回测

两种方式：规则版和大模型版。

### 方式 A：画像转规则

- 脚本：`/ssd3/qianxiyu/task/Finance_task/persona_rule_eval.py`
- 详细结果：`/ssd3/qianxiyu/task/Finance_task/query_cluster_mining/persona_rule_eval_top20_d7.json`
- 评估报告：`/ssd3/qianxiyu/task/Finance_task/query_cluster_mining/persona_rule_eval_top20_d7.md`
- 汇总说明：`/ssd3/qianxiyu/task/Finance_task/query_cluster_mining/persona_rule_top20_d7_result_summary.md`
- 原始版本：`/ssd3/qianxiyu/task/Finance_task/query_cluster_mining/persona_rule_eval.json`

`top20/day7` 指标：

```text
Precision = 0.0776
Recall    = 0.1504
F1        = 0.1024
TP=34 FP=404 FN=192 TN=4116
QPS（纯规则）= 508.14 用户/秒
```

### 方式 B：大模型逐用户判断

- 脚本：`/ssd3/qianxiyu/task/Finance_task/persona_llm_judge.py`
- batch=64 结果：`/ssd3/qianxiyu/task/Finance_task/query_cluster_mining/persona_llm_top20_d7.json`
- batch=1024 结果：`/ssd3/qianxiyu/task/Finance_task/query_cluster_mining/persona_llm_top20_d7_b1024.json`
- 报告：
  - `persona_llm_top20_d7.md`
  - `persona_llm_top20_d7_b1024.md`

`top20/day7` 指标：

| 配置 | QPS | Precision | Recall | F1 |
|------|-----|-----------|--------|----|
| LLM batch=64 | 11.42 | 0.0491 | 0.6150 | 0.0910 |
| LLM batch=1024 | 138.54 | 0.0559 | 0.7212 | 0.1038 |

## 结论

- 大模型能挖出泛化“股民/散户”画像（不是字面“股民”）
- 规则化后是低成本方案（QPS 高，FP 少）
- 大模型直接判断是高召回方案（Recall 0.72，QPS 提升至 138.5）
- 两者都不建议单独作为最终规则；建议：
  - 规则版做高置信过滤
  - LLM 版做补召回
  - 最终结合上线规则 / 二次精排

## 交付物索引

- 任务记录与早期实验：`/ssd3/qianxiyu/task/Finance_task/top_compare_experiment_record.md`
- 聚类明细：`/ssd3/qianxiyu/task/Finance_task/query_cluster_mining/query_cluster_report.md`
- 单簇大模型总结：`/ssd3/qianxiyu/task/Finance_task/query_cluster_mining/cluster_llm_summaries.md`
- 正向整体画像主交付：`/ssd3/qianxiyu/task/Finance_task/query_cluster_mining/overall_summary_based_analysis.md`
- 负向人群与正负差异：`/ssd3/qianxiyu/task/Finance_task/query_cluster_mining/negative_and_compare_analysis.md`
- 规则回测：`/ssd3/qianxiyu/task/Finance_task/query_cluster_mining/persona_rule_eval_top20_d7.md`
- 大模型回测 batch=1024：`/ssd3/qianxiyu/task/Finance_task/query_cluster_mining/persona_llm_top20_d7_b1024.md`
- 规则版 top20/day7 汇总：`/ssd3/qianxiyu/task/Finance_task/query_cluster_mining/persona_rule_top20_d7_result_summary.md`
