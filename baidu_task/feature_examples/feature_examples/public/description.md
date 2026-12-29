# LightGBM 特征工程迭代 — 投顾用户转化预测

## 概述

给定来自多个数据源的原始用户行为数据（meg(用户属性)、search(搜索行为)、bjh(百家号关注作者)）。你的任务是**迭代设计并改进特征工程**，使 **LightGBM** 分类器在held-out测试集上针对**用户转化预测**取得尽可能高的 **ROC-AUC**。

本挑战的重点是**特征工程**，而非模型调参。改进的主要方向应该是你从原始 parquet 数据中构造的特征集合。

### 业务说明

业务为智能外呼场景下的投顾营销，通过电话外呼的方式，对客户进行投顾服务的营销，引导客户添加企业微信，并提供投顾服务。

股票投顾服务是指持牌机构及其专业人员，在充分了解用户的情况后，为用户提供有针对性的股票买卖或资产配置建议，并以此收费。


## 数据

原始数据存放在 `tougu_raw_data/` 目录下，结构如下：

- `tougu_raw_data/meg/*.parquet` — 用户画像(特征)
- `tougu_raw_data/search/*.parquet` — 用户搜索行为
- `tougu_raw_data/bjh/*.parquet` — 用户关注百家号作者
- `tougu_raw_data/label_map.json` — 用户标签：`{mobile_md5: 0/1}`
- `tougu_raw_data/user_map.json` — 用户信息：`{mobile_md5: {mobile_md5, date, label}}`
- `tougu_raw_data/split_data.json` — 预先划分好的数据：`{train: [...], val: [...], test: [...]}`
- `tougu_raw_data/feat_settings.json` — 原始处理器使用的特征枚举和计算定义
- `tougu_raw_data/app_classify_map.json` — App 分类映射
- `tougu_raw_data/bjh_classify_map.json` — 百家号作者分类映射

特征处理流水线位于 `features/feature_processor.py`（`FeatureProcessor` 类），支持 `meg`、`search`、`bjh` 数据类型。

## 训练集与独立测试集协议

本任务使用两套数据，必须严格区分：

### 训练集

训练、EDA、内部交叉验证、特征选择和模型训练只能使用：

```text
/home/qianxiyu/task/feature_examples/feature_examples/tougu_raw_data
```

训练集包含：

- `meg/*.parquet`
- `search/*.parquet`
- `label_map.json`
- `user_map.json`
- `split_data.json`
- 其他训练特征处理所需的配置和映射文件

### 独立测试集与进化评分

每个候选模型完成训练后，使用以下目录生成独立测试集预测：

```text
/home/qianxiyu/task/feature_examples/feature_examples/tougu_raw_data_test
```

独立测试集包含与训练集对应的 MEG、Search 数据。候选 workflow 只能读取
其特征、`user_map.json` 和特征处理配置，生成
`independent_test_predictions.csv`；不得读取其 `label_map.json`。

LoongFlow 的独立测试 evaluator 是唯一可以读取
`tougu_raw_data_test/label_map.json` 的组件。候选进化阶段只使用训练集
OOF ROC-AUC 作为候选分数；独立测试标签和 Independent ROC-AUC 仅在最终
champion 验收阶段计算。不要使用 `private/answer.csv` 进行评分或候选排序。

独立测试标签严禁在候选代码中用于：

- EDA 或任何探索性分析
- workflow、Planner 或 Summary 中的方向选择
- 特征选择和特征筛选
- target encoding、频率编码或其他标签统计
- 模型训练
- 超参数、阈值或模型选择
- 读取、复制、导出或写入任何候选产物

### 一致性要求

训练集和独立测试集必须使用完全相同的特征处理代码、字段路径、
缺失值处理方式和聚合语义。不能因为两套数据的文件数、外层 Parquet
行数或样本数量不同而改变特征定义。

内部验证 ROC-AUC 与 evaluator 计算的独立测试 ROC-AUC 必须分开报告。
候选代码只负责输出独立测试预测；测试标签和最终 ROC-AUC 必须始终由
evaluator 在 workflow 成功后单独计算。

## 嵌套 Search 数据契约

`search` 不是普通字符串列，而是：

```yaml
search:
  storage_type: list<struct>
  row_key: mobile_md5
  row_unit: user_record
  event_unit: search_event
  event_path: search[]
  event_fields:
    query: search[].query
    timestamp: search[].ts
    query_level_1: search[].query_level_1
    du: search[].du
```

需要构造 Search 行为特征时，必须按嵌套事件统计：

```yaml
features:
  search_event_count:
    unit: nested_event
    definition: sum(length(search[]) per user)

  search_unique_query:
    unit: nested_event
    definition: nunique(explode(search[].query) per user)

  search_last_timestamp:
    unit: nested_event
    definition: max(explode(search[].ts) per user)
```

禁止以下实现：

- 将整个 `list[struct]` cast 为 `Utf8`
- 使用 `list.first()` 代替完整的 Search 事件聚合
- 使用外层 Parquet 行数作为 Search 事件数
- 直接对 list/array/ndarray 调用 `nunique` 或 `value_counts`
- 未展开 `search[]` 或未使用等价的 `list.len`/`list.eval` 就进行用户级聚合

`list.first()` 只能用于明确命名的“首个 Search 事件”特征，不能用于
搜索次数、去重查询数或最近搜索时间等全量聚合特征。

## 任务

`load_data.py` 只能读取原始 MEG 与 Search 记录，不能直接生成模型特征。
`preprocess.py` 必须先调用 solution-local
`process_feature.run_cal_features(...)`，由其中的
`FeatureProcessor.process_feature(...)` 与 `FeatureProcessor.merge_feature(...)`
生成完整 baseline。baseline 的 2346 个特征必须以相同名称和顺序完整进入
selector 输入；新特征只能追加在其后，不能用少量新特征替换或在 selector 前
删除 baseline。每个候选都必须通过 feature manifest 证明这一点。

1. 调用 `process_feature.run_cal_features(...)` 从 parquet 数据中计算原始特征。
2. 保留 `FeatureProcessor.merge_feature(...)` 的统一 parquet 合并输出。
3. 在完整 baseline 后工程化更多衍生特征（交叉特征、比率特征、时序特征、聚合特征等）。
4. 在工程化后的训练特征上训练一个 **LightGBM** 二分类器。
5. 在任务提供的公开测试用户上预测正类概率，并生成 `submission.csv`。
6. 使用同一份训练后冻结的特征与模型，在 `tougu_raw_data_test` 的全部
   可用特征行上预测正类概率，并写入
   `independent_test_predictions.csv`。
7. workflow 返回 `independent_test_submission_file_path`，指向上述 CSV。
   CSV 必须有唯一的 `id,target` 两列；不能读取独立测试 `label_map.json`。
8. evolution evaluator 以训练集 OOF ROC-AUC 作为迭代 score；独立测试
   标签和 ROC-AUC 仅由最终验收 evaluator 使用，`private/answer.csv`
   不参与本任务。

## 约束条件

- 最终模型**必须**是 LightGBM 分类器。
- 训练阶段不能读取 `tougu_raw_data_test` 的标签。
- 独立测试标签只能被 evaluator 读取；候选代码不得读取。
- 建议在训练集上进行交叉验证以指导特征工程决策。

## 提交格式

一个包含恰好两列的 CSV 文件 `submission.csv`：

```
id,target
a3a52c827dc9ab9b73014f06d03e0586,0.73
24eac38be2241d1da61cb9b03fa0fb72,0.12
...
```

- `id` — mobile_md5 哈希值，须与相应预测人群的用户 ID 匹配。
- `target` — 预测为类别 1 的概率，取值范围为 [0, 1] 的浮点数，不能有 NaN 或 infinity。

## 评估指标

由 evaluator 在 `tougu_raw_data_test/label_map.json` 上计算的
**ROC-AUC**。数值越高越好，理论最大值为 1.0。

## 迭代建议

- 从基线开始：选择 data_types（例如 `meg,search`）→ 使用当前代码计算特征 → 默认 LightGBM → 测量 AUC。
- 根据原始数据meg，search的数据，结合当前业务场景、已经有的特征计算过程，利用专业的特征工程方案，挖掘更多(更好)的行业特征。
- 通过 LightGBM 特征重要性剪枝特征并重新迭代。
