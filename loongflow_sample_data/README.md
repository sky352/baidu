# LoongFlow feature_examples 数据集小样本

从 LoongFlow `feature_examples` 任务的投顾用户转化预测数据中抽取的一小部分样本，仅用于查看数据结构 / 调试，不是完整数据集。

## 抽样方式

- 随机种子：`20261230`
- 训练集：从 `tougu_raw_data/label_map.json` 的 53,913 个有标签用户中随机抽 500 个（其中正样本 21 个）
- 测试集：从 `tougu_raw_data_test/user_map.json` 的 202,483 个用户中随机抽 500 个（其中正样本 1 个）
- 按抽到的 `mobile_md5` 过滤 meg / search / bjh 的 parquet 原始行，保留原始列结构与嵌套 `search[]` / `baijiahao[]` 字段

## 目录内容

```text
loongflow_sample_data/
├── train/
│   ├── meg/part-0.parquet          # 500 行，用户画像特征（50 列）
│   ├── search/part-0.parquet       # 500 行，嵌套 search[] 事件（large_list<struct>）
│   ├── bjh/part-0.parquet          # 505 行，百家号关注作者
│   ├── label_map.json              # 500 个用户的标签 {mobile_md5: 0/1}
│   ├── user_map.json               # 500 个用户的信息
│   ├── split_data.json             # 这 500 个用户在预划分 train/val/test 中的归属（train 497 / val 33 / test 25，去重后 491 个用户，有重复）
│   ├── feat_settings.json          # 原始特征枚举与计算定义
│   ├── app_classify_map.json       # App 分类映射
│   └── bjh_classify_map.json       # 百家号作者分类映射
└── test/
    ├── meg/part-0.parquet          # 500 行
    ├── search/part-0.parquet       # 828 行（一个用户可能多行嵌套事件）
    ├── label_map.json              # 500 个用户的标签
    ├── user_map.json               # 500 个用户的信息
    └── feat_settings.json
```

## 说明

- 完整数据：训练集 `/home/qianxiyu/task/feature_examples/feature_examples/tougu_raw_data/`（约 1.6GB），独立测试集 `tougu_raw_data_test/`（约 1.6GB）
- 完整训练集有 53,913 个有标签用户（正样本 2,771，约 5.1%）；独立测试集有 202,457 个有标签用户（正样本 285，约 0.14%）
- 测试集原始目录还有 `bjh/`（空）和 `label_map_check.json`（7,870 条、766 正，与 `label_map.json` 不一致，不参与评分）
- 任务协议：训练只用 `tougu_raw_data`，候选代码禁止读取 `tougu_raw_data_test/label_map.json`；独立测试标签只由 `independent_eval.py` 在最终验收时使用
