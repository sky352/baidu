# Paper Intent Review Workflow

这份文档用于说明 `hard_120` 和 `holdout_100` 的人工复核流程。

## 1. 数据角色

- `paper_intent_eval_dataset.hard_120_template.jsonl`
  初始模板，包含 `candidate_*` 字段，不是最终 gold。
- `paper_intent_eval_dataset.hard_120_review_packet.jsonl`
  模板和当前模型预测合并后的审核包，用于人工复核。
- `paper_intent_eval_dataset.hard_120_gold.jsonl`
  审核完成后的正式 gold 数据集。
- `paper_intent_eval_dataset.holdout_100_template.jsonl`
  独立 holdout 模板，后续用于最终泛化评测，不应用于规则调优。

## 2. 推荐流程

1. 使用 `prepare_paper_intent_hard_review.py` 生成 review packet。
2. 标注员打开 review packet，优先处理 `review_priority=high` 的样本。
3. 根据 `query / history / system_memory` 人工填写：
   - `gold_primary_intent`
   - `gold_intents`
   - `gold_agent_schedule`
   - `gold_should_clarify`
4. 将 `annotation_status` 更新为：
   - `annotated`：初次审核完成
   - `reviewed`：二次复核完成
5. 使用 `finalize_paper_intent_review.py` 导出正式 gold 数据集。

## 3. 字段解释

- `candidate_*`
  这是预标注建议，不应直接作为最终 gold。
- `model_*`
  这是当前模型/规则的预测结果，用于辅助审核。
- `review_focus`
  指示候选标签与模型预测的差异点，例如：
  - `primary_intent`
  - `intent_set`
  - `agent_schedule`
  - `clarification`
- `review_priority`
  审核优先级：
  - `high`
  - `medium`
  - `low`

## 4. 标注原则

### 4.1 主意图

主意图应选择“用户当前最想立即完成的动作”。

例如：

- “先找几篇论文，再总结第一篇”
  主意图通常是 `paper_search`
- “把这篇下载下来，再给我 BibTeX”
  若用户重点是先下载，可标 `paper_download`

### 4.2 多意图集合

只要一句话中明确包含多个可分离动作，就应标多个意图。

例如：

- `paper_search + paper_summary`
- `paper_search + citation_export`
- `paper_implementation + paper_qa`

### 4.3 调度计划

`gold_agent_schedule` 主要比较：

- `agent_name`
- `priority`
- `depends_on`

不需要比较解释性字段。

### 4.4 追问

当目标论文或研究主题缺失时，应标记：

- `gold_should_clarify = true`

若上下文中已经能唯一定位目标，则不应追问。

## 5. 审核建议

- 先审 `high`
- 再审 `medium`
- 最后抽查 `low`

尤其关注以下场景：

- `multi_intent`
- `ambiguous_clarification`
- `adversarial_overlap`
- `memory_based`

## 6. 常用命令

生成 review packet：

```bash
/home/qianxiyu/miniforge3/envs/myenv/bin/python \
  scripts/prepare_paper_intent_hard_review.py \
  --dataset data/eval/paper_intent_eval_dataset.hard_120_template.jsonl \
  --output data/eval/paper_intent_eval_dataset.hard_120_review_packet.jsonl
```

查看审核进度：

```bash
/home/qianxiyu/miniforge3/envs/myenv/bin/python \
  scripts/summarize_paper_intent_review.py \
  --input data/eval/paper_intent_eval_dataset.hard_120_review_packet.jsonl
```

导出正式 gold：

```bash
/home/qianxiyu/miniforge3/envs/myenv/bin/python \
  scripts/finalize_paper_intent_review.py \
  --input data/eval/paper_intent_eval_dataset.hard_120_review_packet.jsonl \
  --output data/eval/paper_intent_eval_dataset.hard_120_gold.jsonl
```
