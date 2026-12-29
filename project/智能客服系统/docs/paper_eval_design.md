# Paper Assistant 评测设计

这份文档给当前论文助手补一套可执行的评测方案。目标不是只证明“能跑”，而是把论文助手拆成几个可复现、可汇报的指标层次。

建议分两层做：

1. `意图与路由评测`
   评估 `IntentionAgent` 是否把用户问题正确路由到 `paper_search / paper_qa / paper_summary / paper_download / citation_export / library_manager`。
2. `任务结果评测`
   评估检索结果、摘要结果、问答结果、下载结果本身好不好。

## 1. 当前最适合先做的评测层

对你这个项目来说，最先应该做的是 `意图与路由评测`。原因很简单：

- 路由错了，后面所有能力都会错。
- 这层最容易做成标准化数据集。
- 最适合答辩和阶段汇报，因为结果直观。

项目里已经新增：

- [eval_paper_intent.py](/home/qianxiyu/project/智能客服系统/scripts/eval_paper_intent.py)
- [eval_paper_search.py](/home/qianxiyu/project/智能客服系统/scripts/eval_paper_search.py)
- [eval_paper_qa.py](/home/qianxiyu/project/智能客服系统/scripts/eval_paper_qa.py)
- [eval_paper_summary.py](/home/qianxiyu/project/智能客服系统/scripts/eval_paper_summary.py)
- [eval_paper_download.py](/home/qianxiyu/project/智能客服系统/scripts/eval_paper_download.py)
- [paper_intent_eval_dataset.sample.jsonl](/home/qianxiyu/project/智能客服系统/data/eval/paper_intent_eval_dataset.sample.jsonl)
- [paper_intent_eval_dataset.formal_template.jsonl](/home/qianxiyu/project/智能客服系统/data/eval/paper_intent_eval_dataset.formal_template.jsonl)
- [paper_search_eval_dataset.sample.jsonl](/home/qianxiyu/project/智能客服系统/data/eval/paper_search_eval_dataset.sample.jsonl)
- [paper_search_eval_dataset.formal_template.jsonl](/home/qianxiyu/project/智能客服系统/data/eval/paper_search_eval_dataset.formal_template.jsonl)
- [paper_qa_eval_dataset.sample.jsonl](/home/qianxiyu/project/智能客服系统/data/eval/paper_qa_eval_dataset.sample.jsonl)
- [paper_qa_eval_dataset.formal_template.jsonl](/home/qianxiyu/project/智能客服系统/data/eval/paper_qa_eval_dataset.formal_template.jsonl)
- [paper_summary_eval_dataset.sample.jsonl](/home/qianxiyu/project/智能客服系统/data/eval/paper_summary_eval_dataset.sample.jsonl)
- [paper_summary_eval_dataset.formal_template.jsonl](/home/qianxiyu/project/智能客服系统/data/eval/paper_summary_eval_dataset.formal_template.jsonl)
- [paper_download_eval_dataset.sample.jsonl](/home/qianxiyu/project/智能客服系统/data/eval/paper_download_eval_dataset.sample.jsonl)
- [paper_download_eval_dataset.formal_template.jsonl](/home/qianxiyu/project/智能客服系统/data/eval/paper_download_eval_dataset.formal_template.jsonl)

## 2. 论文助手的意图标签

当前项目以 [intention_agent.py](/home/qianxiyu/project/智能客服系统/agents/intention_agent.py:19) 为准，主要意图包括：

- `paper_search`
- `paper_qa`
- `paper_implementation`
- `paper_summary`
- `paper_download`
- `citation_export`
- `library_manager`

## 3. 意图评测数据集结构

每条样本至少包含：

```json
{
  "id": "paper_case_001",
  "query": "帮我找 RAG 相关论文",
  "history": [],
  "system_memory": "",
  "gold_primary_intent": "paper_search",
  "gold_intents": ["paper_search"],
  "gold_agent_schedule": [
    {
      "agent_name": "paper_search",
      "priority": 1,
      "depends_on": []
    }
  ],
  "gold_should_clarify": false,
  "notes": "标准论文检索"
}
```

字段说明：

- `id`: 唯一样本标识
- `query`: 当前轮用户问题
- `history`: 历史对话，用于测上下文追问
- `system_memory`: 长期记忆摘要，用于测“这篇论文”“我的文库”等跨轮依赖
- `gold_primary_intent`: 主意图，只能有一个
- `gold_intents`: 多意图集合，至少一个
- `gold_agent_schedule`: 期望调度结果，重点看 `agent_name / priority / depends_on`
- `gold_should_clarify`: 当前输入是否应该先追问
- `notes`: 标注说明

## 4. 标注规则

### 4.1 主意图怎么定

主意图选“用户当前最想立即完成的动作”。

示例：

- “帮我找 RAG 相关论文” -> `paper_search`
- “总结《Attention Is All You Need》” -> `paper_summary`
- “这篇论文的方法亮点是什么？” -> `paper_qa`
- “这篇论文有本地实现吗？” -> `paper_implementation`
- “帮我下载 LoRA 那篇论文” -> `paper_download`

### 4.2 多意图怎么定

一句话里出现多个独立目标，就标成多意图。

示例：

- “帮我找 LoRA 论文，并导出第一篇的 BibTeX”
  `gold_intents = ["paper_search", "citation_export"]`

- “先帮我找 RAG 论文，再总结第一篇”
  `gold_intents = ["paper_search", "paper_summary"]`

### 4.3 `paper_qa` 什么时候算

用户在问论文细节，而不是泛泛要求总结时，标 `paper_qa`。

典型触发词：

- 方法
- 实验
- 结论
- 创新点
- 贡献
- 局限
- 为什么有效

示例：

- “这篇论文的方法亮点是什么？” -> `paper_qa`
- “它和传统 Transformer 有什么区别？” -> `paper_qa`

### 4.4 `paper_implementation` 什么时候算

用户在问论文有没有本地实现、源码在哪、中文讲解在哪、怎么复现时，标 `paper_implementation`。

典型触发词：

- 实现
- 源码
- 代码
- 复现
- 中文讲解

示例：

- “《LoRA》有本地实现吗？” -> `paper_implementation`
- “这篇论文的源码在哪？” -> `paper_implementation`

### 4.5 调度怎么标

如果问题已经明确指向某篇论文，可以直接问答或总结：

```json
[
  {"agent_name": "paper_qa", "priority": 1, "depends_on": []}
]
```

如果问题还没明确到具体论文，应该先检索再继续：

```json
[
  {"agent_name": "paper_search", "priority": 1, "depends_on": []},
  {"agent_name": "paper_summary", "priority": 2, "depends_on": ["paper_search"]}
]
```

同理，下载和引用导出也经常依赖先检索。

## 5. 推荐指标

### 5.1 Primary Intent Accuracy

定义：

`Primary Intent Accuracy = 主意图预测正确样本数 / 总样本数`

这是最直观的指标，答辩时一定要报。

### 5.2 Intent Set Exact Match

定义：

`Intent Set Exact Match = 预测意图集合与 gold_intents 完全一致的样本数 / 总样本数`

适合衡量多意图问题。

### 5.3 Multi-label Precision / Recall / F1

对 `gold_intents` 和预测意图集合做多标签计算：

- `micro F1`
- `macro F1`

`micro F1` 看整体表现，`macro F1` 看各类意图是否均衡。

### 5.4 Schedule Exact Match

定义：

`Schedule Exact Match = 预测 agent_schedule 与 gold_agent_schedule 完全一致的样本数 / 总样本数`

比较项只看：

- `agent_name`
- `priority`
- `depends_on`

### 5.5 Clarification Rate

定义：

`Clarification Rate = 需要追问的样本数 / 总样本数`

这个指标不代表越低越好，而是看系统是否在模糊输入上做了合理追问。

### 5.6 Clarification Accuracy

定义：

`Clarification Accuracy = 系统是否正确决定“该追问/不该追问”的准确率`

这个指标对论文助手很重要，因为“帮我总结一下”“它的方法有什么不同”这类输入很多，如果不追问，后续结果会明显跑偏。

## 6. 数据集怎么构建

建议按下面 5 类组织：

1. `single_intent`
   纯检索、纯摘要、纯问答、纯下载、纯引用、纯文库
2. `multi_intent`
   检索+摘要、检索+下载、检索+引用
3. `contextual_followup`
   上一轮已经提到论文，这一轮只说“这篇”“第一篇”“那篇”
4. `memory_based`
   问我的文库、我保存过哪篇、我之前看过哪类论文
5. `ambiguous_or_clarification`
   表达不完整，系统应该追问

### 最低规模建议

课程项目或答辩的最低标准：

- `dev`: 60 到 100 条
- `test`: 100 到 180 条

建议至少覆盖：

- 每个单意图类别 15 到 25 条
- 每种主要多意图组合 8 到 15 条
- 上下文追问样本 20 条左右
- 需要澄清样本 15 条左右

### 推荐分布

- `paper_search`: 20%
- `paper_qa`: 20%
- `paper_summary`: 15%
- `paper_download`: 15%
- `citation_export`: 10%
- `library_manager`: 10%
- 多意图和上下文样本混入其余 10%

## 7. 任务结果评测怎么做

除了路由层，建议再补四类任务结果评测。

### 7.1 检索评测

目标：用户 query 对应的目标论文是否被排到前面。

建议字段：

- `query`
- `gold_relevant_paper_ids`
- `gold_primary_paper_id`

样例结构：

```json
{
  "id": "search_case_001",
  "query": "RAG 相关论文",
  "gold_primary_paper_id": "PAPER-0004",
  "gold_relevant_paper_ids": ["PAPER-0004"],
  "notes": "RAG 主题检索"
}
```

推荐指标：

- `Recall@1 / Recall@3 / Recall@5`
- `MRR`
- `nDCG@5`
- `Top1 Accuracy`

### 7.2 摘要评测

目标：摘要是否覆盖核心问题、方法、结论，是否胡说。

建议字段：

- `paper_id`
- `gold_summary_points`
- `gold_keywords`

样例结构：

```json
{
  "id": "summary_case_001",
  "paper_id": "PAPER-0001",
  "paper_title": "Attention Is All You Need",
  "query": "总结《Attention Is All You Need》",
  "history": [],
  "paper_pdf_path": "/home/qianxiyu/annotated_deep_learning_paper_implementations/papers/1706.03762.pdf",
  "gold_summary_keywords": ["transformer", "attention", "machine translation"],
  "gold_evidence_keywords": ["abstract", "attention", "transformer"],
  "gold_expected_basis": "pdf_excerpt"
}
```

推荐指标：

- `Coverage Score`
  是否覆盖 gold points
- `Hallucination Rate`
  是否出现原文无依据内容
- `Human Rubric`
  从 1 到 5 分评估

如果你是课程项目，摘要这部分直接做人工 rubric 就够了。

如果你现在想先做自动评测，项目里已经实现了：

- `Paper Match Accuracy`
- `Avg Summary Keyword Recall`
- `Avg Evidence Keyword Recall`
- `Basis Accuracy`
- `Avg Summary Points`

### 7.3 问答评测

目标：对论文细节问题回答得对不对，证据够不够。

建议字段：

- `paper_id`
- `question`
- `gold_answer`
- `gold_evidence_keywords` 或 `gold_evidence_span`

样例结构：

```json
{
  "id": "qa_case_001",
  "paper_id": "PAPER-0001",
  "paper_title": "Attention Is All You Need",
  "question": "这篇论文的核心方法是什么？",
  "history": [],
  "gold_answer_keywords": ["transformer", "attention", "sequence modeling"],
  "gold_evidence_keywords": ["attention", "transformer"],
  "gold_expected_basis": "metadata",
  "notes": "元数据级问答"
}
```

推荐指标：

- `Answer Exact Match`
  适合事实型问题
- `Token F1`
  适合短答案
- `Evidence Hit@k`
  检索片段里是否命中 gold evidence
- `Human Correctness`
  对开放问答更实用

如果你现在想先快速做自动评测，建议先用项目里已经实现的这几个可自动统计指标：

- `Paper Match Accuracy`
- `Avg Answer Keyword Recall`
- `Avg Evidence Keyword Recall`
- `Basis Accuracy`

### 7.4 下载评测

目标：系统能否正确找到并下载 PDF。

样例结构：

```json
{
  "id": "download_case_001",
  "paper_id": "PAPER-0001",
  "paper_title": "Attention Is All You Need",
  "query": "帮我下载《Attention Is All You Need》",
  "history": [],
  "gold_expected_final_status": "completed",
  "gold_expected_source_names": ["arxiv", "paper_db"],
  "gold_should_have_candidates": true,
  "gold_require_pdf_exists": true,
  "gold_require_db_pdf_available": true
}
```

推荐指标：

- `Candidate Resolution Rate`
  能否找到候选 PDF
- `Download Success Rate`
  下载任务成功比例
- `Valid PDF Rate`
  下载文件是否真的是 PDF
- `Metadata Update Success Rate`
  `papers.db` 和 `download_tasks.db` 是否正确更新

项目里已经实现的自动指标包括：

- `Final Status Accuracy`
- `Candidate Resolution Accuracy`
- `PDF Exists Accuracy`
- `DB PDF Flag Accuracy`
- `Completion Rate`
- `Source Match Accuracy`

## 8. 推荐工作流

### 8.1 先做路由评测

```bash
cd /home/qianxiyu/project/智能客服系统
/home/qianxiyu/miniforge3/envs/myenv/bin/python scripts/eval_paper_intent.py run \
  --dataset data/eval/paper_intent_eval_dataset.sample.jsonl \
  --predictions-out data/eval/paper_intent_predictions.sample.jsonl \
  --report-out data/eval/paper_intent_report.sample.json
```

### 8.2 对已有预测文件打分

```bash
cd /home/qianxiyu/project/智能客服系统
/home/qianxiyu/miniforge3/envs/myenv/bin/python scripts/eval_paper_intent.py score \
  --dataset data/eval/paper_intent_eval_dataset.sample.jsonl \
  --predictions-in data/eval/paper_intent_predictions.sample.jsonl \
  --report-out data/eval/paper_intent_report.sample.json
```

### 8.3 跑检索评测

```bash
cd /home/qianxiyu/project/智能客服系统
/home/qianxiyu/miniforge3/envs/myenv/bin/python scripts/eval_paper_search.py run \
  --dataset data/eval/paper_search_eval_dataset.sample.jsonl \
  --predictions-out /tmp/paper_search_predictions.sample.jsonl \
  --report-out /tmp/paper_search_report.sample.json \
  --disable-external-search
```

### 8.4 跑论文问答评测

```bash
cd /home/qianxiyu/project/智能客服系统
/home/qianxiyu/miniforge3/envs/myenv/bin/python scripts/eval_paper_qa.py run \
  --dataset data/eval/paper_qa_eval_dataset.sample.jsonl \
  --predictions-out /tmp/paper_qa_predictions.sample.jsonl \
  --report-out /tmp/paper_qa_report.sample.json
```

### 8.5 跑论文摘要评测

```bash
cd /home/qianxiyu/project/智能客服系统
/home/qianxiyu/miniforge3/envs/myenv/bin/python scripts/eval_paper_summary.py run \
  --dataset data/eval/paper_summary_eval_dataset.sample.jsonl \
  --predictions-out /tmp/paper_summary_predictions.sample.jsonl \
  --report-out /tmp/paper_summary_report.sample.json
```

### 8.6 跑论文下载评测

```bash
cd /home/qianxiyu/project/智能客服系统
/home/qianxiyu/miniforge3/envs/myenv/bin/python scripts/eval_paper_download.py run \
  --dataset data/eval/paper_download_eval_dataset.sample.jsonl \
  --predictions-out /tmp/paper_download_predictions.sample.jsonl \
  --report-out /tmp/paper_download_report.sample.json
```

## 9. 答辩时怎么讲

你可以直接说：

“我们把论文助手评测分成路由层和任务层。路由层主要评估主意图准确率、多意图 F1 和 Agent 路由准确率，保证系统先选对工具；任务层再分别评估检索召回、摘要覆盖、问答正确性和 PDF 下载成功率，保证系统不只是能调用流程，而是能产出有质量的结果。”
