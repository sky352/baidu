# Evaluation Workflow

这份文档统一说明当前项目三条主要评测线：

- `paper_intent`
- `paper_implementation`
- `paper_reproduction`

目标是把“功能开发”“自动评测”“人工复核”“最终 gold 数据集导出”放到同一份说明里，便于后续答辩、论文和团队协作。

## 1. 评测分层

### 1.1 路由层

路由层主要看系统是否把用户请求分给正确的 Agent，并生成正确的执行计划。

对应能力：

- `IntentionAgent`
- `OrchestrationAgent`

重点指标：

- `Primary Intent Accuracy`
- `Intent Set Exact Match`
- `Schedule Exact Match`
- `Clarification Accuracy`
- `Micro / Macro F1`

### 1.2 实现导航层

实现导航层主要看系统是否能定位到正确的实现文档、源码、中文讲解和本地 PDF，并能否返回实现片段。

对应能力：

- `paper_implementation`

重点指标：

- `Paper Match Accuracy`
- `Status Accuracy`
- `Doc Path Recall`
- `Code Path Recall`
- `ZH Doc Path Recall`
- `PDF Path Recall`
- `Snippet Presence Accuracy`

### 1.3 复现指导层

复现指导层主要看系统是否能给出正确的实验入口、运行命令、Notebook、配置类、依赖包和数据集线索。

对应能力：

- `paper_reproduction`

重点指标：

- `Paper Match Accuracy`
- `Status Accuracy`
- `Run Command Recall`
- `Entry Module Recall`
- `Config Class Recall`
- `Dataset Recall`
- `Dependency Recall`
- `Notebook Accuracy`

## 2. 数据角色

每条评测线都建议区分以下几类数据：

- `sample`
  只用于快速验证功能链路能否跑通。
- `formal_template`
  用于后续人工标注或人工复核。
- `holdout_template`
  独立测试模板，不应用于规则或能力调优。
- `review_packet`
  将 `candidate_*` 与当前模型输出合并后的审核包。
- `gold`
  经人工确认后的正式标准答案。

## 3. 当前数据与脚本总览

### 3.1 paper_intent

数据：

- `data/eval/paper_intent_eval_dataset.sample.jsonl`
- `data/eval/paper_intent_eval_dataset.dev60.jsonl`
- `data/eval/paper_intent_eval_dataset.hard_120_template.jsonl`
- `data/eval/paper_intent_eval_dataset.hard_120_review_packet.jsonl`
- `data/eval/paper_intent_eval_dataset.holdout_100_template.jsonl`
- `data/eval/paper_intent_eval_dataset.holdout_100_review_packet.jsonl`

脚本：

- `scripts/eval_paper_intent.py`
- `scripts/build_paper_intent_hard_120.py`
- `scripts/build_paper_intent_holdout_100.py`
- `scripts/prepare_paper_intent_hard_review.py`
- `scripts/summarize_paper_intent_review.py`
- `scripts/finalize_paper_intent_review.py`

### 3.2 paper_implementation

数据：

- `data/eval/paper_implementation_eval_dataset.sample.jsonl`
- `data/eval/paper_implementation_eval_dataset.formal_template.jsonl`
- `data/eval/paper_implementation_eval_dataset.holdout_40_template.jsonl`
- `data/eval/paper_implementation_eval_dataset.holdout_40_review_packet.jsonl`

脚本：

- `scripts/eval_paper_implementation.py`
- `scripts/build_paper_implementation_holdout_40.py`
- `scripts/prepare_paper_implementation_review.py`
- `scripts/summarize_paper_implementation_review.py`
- `scripts/finalize_paper_implementation_review.py`

### 3.3 paper_reproduction

数据：

- `data/eval/paper_reproduction_eval_dataset.sample.jsonl`
- `data/eval/paper_reproduction_eval_dataset.formal_template.jsonl`
- `data/eval/paper_reproduction_eval_dataset.holdout_40_template.jsonl`
- `data/eval/paper_reproduction_eval_dataset.holdout_40_review_packet.jsonl`

脚本：

- `scripts/eval_paper_reproduction.py`
- `scripts/build_paper_reproduction_holdout_40.py`
- `scripts/prepare_paper_reproduction_review.py`
- `scripts/summarize_paper_reproduction_review.py`
- `scripts/finalize_paper_reproduction_review.py`

## 4. 标准工作流

### 4.1 开发验证

先用 `sample` 数据跑通链路：

```bash
/home/qianxiyu/miniforge3/envs/myenv/bin/python scripts/eval_paper_intent.py run \
  --dataset data/eval/paper_intent_eval_dataset.sample.jsonl \
  --report-out /tmp/paper_intent_report.sample.json
```

```bash
/home/qianxiyu/miniforge3/envs/myenv/bin/python scripts/eval_paper_implementation.py run \
  --dataset data/eval/paper_implementation_eval_dataset.sample.jsonl \
  --report-out /tmp/paper_implementation_report.sample.json
```

```bash
/home/qianxiyu/miniforge3/envs/myenv/bin/python scripts/eval_paper_reproduction.py run \
  --dataset data/eval/paper_reproduction_eval_dataset.sample.jsonl \
  --report-out /tmp/paper_reproduction_report.sample.json
```

### 4.2 生成 holdout 模板

```bash
/home/qianxiyu/miniforge3/envs/myenv/bin/python scripts/build_paper_intent_holdout_100.py
```

```bash
/home/qianxiyu/miniforge3/envs/myenv/bin/python scripts/build_paper_implementation_holdout_40.py
```

```bash
/home/qianxiyu/miniforge3/envs/myenv/bin/python scripts/build_paper_reproduction_holdout_40.py
```

### 4.3 生成 review packet

```bash
/home/qianxiyu/miniforge3/envs/myenv/bin/python \
  scripts/prepare_paper_intent_hard_review.py \
  --dataset data/eval/paper_intent_eval_dataset.holdout_100_template.jsonl \
  --output data/eval/paper_intent_eval_dataset.holdout_100_review_packet.jsonl
```

```bash
/home/qianxiyu/miniforge3/envs/myenv/bin/python \
  scripts/prepare_paper_implementation_review.py \
  --dataset data/eval/paper_implementation_eval_dataset.holdout_40_template.jsonl \
  --output data/eval/paper_implementation_eval_dataset.holdout_40_review_packet.jsonl
```

```bash
/home/qianxiyu/miniforge3/envs/myenv/bin/python \
  scripts/prepare_paper_reproduction_review.py \
  --dataset data/eval/paper_reproduction_eval_dataset.holdout_40_template.jsonl \
  --output data/eval/paper_reproduction_eval_dataset.holdout_40_review_packet.jsonl
```

### 4.4 人工复核

优先进入：

- `data/eval/manual_review_queue/`

这里已经集中放好了高优先级审核文件和说明：

- `paper_intent_holdout100_review_high.jsonl`
- `paper_intent_holdout100_review_notes.txt`
- `paper_implementation_holdout40_review_high.jsonl`
- `paper_implementation_holdout40_review_notes.txt`
- `paper_reproduction_holdout40_review_high.jsonl`
- `paper_reproduction_holdout40_review_notes.txt`

推荐审核状态：

- `pending`
- `annotated`
- `reviewed`

### 4.5 导出正式 gold

```bash
/home/qianxiyu/miniforge3/envs/myenv/bin/python \
  scripts/finalize_paper_intent_review.py \
  --input data/eval/paper_intent_eval_dataset.holdout_100_review_packet.jsonl \
  --output data/eval/paper_intent_eval_dataset.holdout_100_gold.jsonl
```

```bash
/home/qianxiyu/miniforge3/envs/myenv/bin/python \
  scripts/finalize_paper_implementation_review.py \
  --input data/eval/paper_implementation_eval_dataset.holdout_40_review_packet.jsonl \
  --output data/eval/paper_implementation_eval_dataset.holdout_40_gold.jsonl
```

```bash
/home/qianxiyu/miniforge3/envs/myenv/bin/python \
  scripts/finalize_paper_reproduction_review.py \
  --input data/eval/paper_reproduction_eval_dataset.holdout_40_review_packet.jsonl \
  --output data/eval/paper_reproduction_eval_dataset.holdout_40_gold.jsonl
```

## 5. 数据用途边界

为了避免“把测试集做成开发集”，建议严格区分用途：

- `sample`
  功能链路验证
- `dev60 / hard_120_seed`
  开发 / 回归测试
- `reviewed_test`
  人工复核后的正式测试集
- `holdout_test`
  独立、未参与调优的最终泛化测试集

不要再使用：

- `hard_120_seed`
- `holdout template`

直接作为最终论文结果。

最终论文和答辩中优先引用：

- `*_gold.jsonl`

上的结果。

## 6. 当前状态建议

当前系统最值得先做的不是继续加功能，而是：

1. 审完 `manual_review_queue/` 里的高优先级样本
2. 导出 `paper_intent / implementation / reproduction` 三条线的 gold 数据集
3. 基于这些 gold 集跑正式 reviewed test 与 holdout test

这三步完成后，系统就不仅是“能跑”，而且具备了可复现、可汇报、可答辩的完整评测闭环。
