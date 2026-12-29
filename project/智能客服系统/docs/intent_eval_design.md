# SmartCS 意图评测设计

这份文档给当前项目补齐一套可执行的意图评测方案，目标不是“主观感觉识别得还行”，而是把 `IntentionAgent` 的效果变成可以复现实验结果的指标。

## 1. 评测对象

当前项目里的意图标签以 [intention_agent.py](/home/qianxiyu/project/智能客服系统/agents/intention_agent.py#L101) 和 [intention_agent.py](/home/qianxiyu/project/智能客服系统/agents/intention_agent.py#L182) 为准：

- `product_inquiry`
- `order_query`
- `complaint_handling`
- `faq_knowledge`
- `feedback_collection`
- `user_profile`

状态机触发逻辑以 [service.py](/home/qianxiyu/project/智能客服系统/service.py#L285) 和 [state_machine.py](/home/qianxiyu/project/智能客服系统/engine/state_machine.py#L82) 为准。当前主流程里，稳定会触发的流程主要是：

- `complaint_handling -> complaint_flow`

## 2. Gold Dataset 结构

每一条评测样本建议至少包含以下字段：

```json
{
  "id": "case_001",
  "query": "我的订单到哪了？",
  "history": [],
  "system_memory": "",
  "gold_primary_intent": "order_query",
  "gold_intents": ["order_query"],
  "gold_agent_schedule": [
    {
      "agent_name": "order_query",
      "priority": 1,
      "depends_on": []
    }
  ],
  "gold_should_trigger_flow": false,
  "gold_flow_name": null,
  "notes": "标准订单查询"
}
```

字段说明：

- `id`: 样本唯一标识。
- `query`: 当前轮用户输入。
- `history`: 历史对话，格式为 `[{role, content}]`。
- `system_memory`: 长期记忆摘要，可为空。
- `gold_primary_intent`: 主意图，必须只有一个。
- `gold_intents`: 多意图集合，至少一个。
- `gold_agent_schedule`: 期望调度结果，重点比较 `agent_name / priority / depends_on`。
- `gold_should_trigger_flow`: 是否应进入状态机流程。
- `gold_flow_name`: 应触发的流程名，不触发则为 `null`。
- `notes`: 标注备注，可选。

## 3. 标注规则

### 3.1 主意图怎么定

主意图选“用户最核心、最需要立即解决的诉求”。

示例：

- “我的订单到哪了？” -> `order_query`
- “你们退货政策是什么？” -> `faq_knowledge`
- “我的订单到了但屏幕碎了，我要投诉” -> `complaint_handling`

### 3.2 多意图怎么定

只要用户一句话里明确提出多个独立目标，就标成多意图。

示例：

- “帮我查订单，顺便告诉我退款政策”  
  `gold_intents = ["order_query", "faq_knowledge"]`

- “我想投诉这个订单的问题，并查一下订单详情”  
  `gold_intents = ["order_query", "complaint_handling"]`

### 3.3 user_profile 什么时候算

只有当用户明确问“我的历史”“我的偏好”“我之前投诉过什么”“我买过什么”这类自我信息时，才标 `user_profile`。

不要因为句子里出现“我”就机械标成 `user_profile`。

### 3.4 complaint_handling 的路由规则

当投诉依赖订单信息时，`gold_agent_schedule` 应体现：

```json
[
  {"agent_name": "order_query", "priority": 1, "depends_on": []},
  {"agent_name": "complaint_handling", "priority": 2, "depends_on": ["order_query"]}
]
```

### 3.5 状态机触发规则

评测时严格对齐现有运行逻辑：

- 先看预测意图列表顺序
- 找第一个可触发流程的意图
- 同时要求 `confidence > 0.7`

也就是说，`flow` 指标评的是“系统最终会不会真的进状态机”，不是只看模型有没有提到某个意图。

## 4. 推荐指标

### 4.1 主意图准确率

定义：

`Primary Intent Accuracy = 主意图预测正确的样本数 / 总样本数`

适合答辩展示，因为最直观。

### 4.2 多意图集合 Exact Match

定义：

`Intent Set Exact Match = 预测意图集合与 gold_intents 完全一致的样本数 / 总样本数`

这个指标比主意图准确率更严格。

### 4.3 多标签 Precision / Recall / F1

对 `gold_intents` 和预测意图集合做多标签计算：

- `Precision = TP / (TP + FP)`
- `Recall = TP / (TP + FN)`
- `F1 = 2PR / (P + R)`

建议同时汇报：

- `micro F1`
- `macro F1`

### 4.4 路由准确率

定义：

`Schedule Exact Match = 预测 agent_schedule 与 gold_agent_schedule 完全一致的样本数 / 总样本数`

比较项只看：

- `agent_name`
- `priority`
- `depends_on`

不比较：

- `reason`
- `expected_output`

### 4.5 状态机触发准确率

建议拆成两个指标：

- `Flow Trigger Accuracy`
  只比较该不该触发流程
- `Flow Exact Match`
  同时比较是否触发和触发的是不是正确流程名

## 5. 阈值建议

为了避免“模型识别结果”和“系统执行决策”混在一起，建议分两个阈值：

- 意图集合阈值：`confidence >= 0.5`
- 状态机触发阈值：`confidence > 0.7`

第二个阈值是按当前实现来的，见 [service.py](/home/qianxiyu/project/智能客服系统/service.py#L285)。

## 6. 数据集规模建议

如果是课程项目或答辩，建议至少准备：

- 开发集 `dev`: 80 到 150 条
- 测试集 `test`: 120 到 300 条

最低标准：

- 每个单意图类别至少 20 条
- 每种主要多意图组合至少 10 条
- 含上下文消歧样本至少 20 条
- 含状态机触发样本至少 20 条

## 7. 本项目附带脚本

项目里新增了：

- [eval_intent.py](/home/qianxiyu/project/智能客服系统/scripts/eval_intent.py)
- [intent_eval_dataset.sample.jsonl](/home/qianxiyu/project/智能客服系统/data/eval/intent_eval_dataset.sample.jsonl)
- [intent_eval_dataset.formal_template.jsonl](/home/qianxiyu/project/智能客服系统/data/eval/intent_eval_dataset.formal_template.jsonl)

### 7.1 直接跑当前模型

```bash
python scripts/eval_intent.py run \
  --dataset data/eval/intent_eval_dataset.sample.jsonl \
  --predictions-out data/eval/predictions.jsonl
```

### 7.2 对已有预测文件打分

```bash
python scripts/eval_intent.py score \
  --dataset data/eval/intent_eval_dataset.sample.jsonl \
  --predictions-in data/eval/predictions.jsonl
```

### 7.3 正式标注模板怎么用

正式模板文件是 [intent_eval_dataset.formal_template.jsonl](/home/qianxiyu/project/智能客服系统/data/eval/intent_eval_dataset.formal_template.jsonl#L1)。

这个文件里有两组字段：

- `gold_*`
  这是最终人工确认后的标准答案，初始保持空值或 `null`。
- `candidate_*`
  这是预标注建议，用来加快人工标注，不应直接当作最终 gold label 使用。

推荐工作流：

1. 标注员先根据 `query / history / system_memory` 阅读样本。
2. 参考 `candidate_*`，填写 `gold_primary_intent / gold_intents / gold_agent_schedule / gold_should_trigger_flow / gold_flow_name`。
3. 将 `annotation_status` 改为 `annotated`。
4. 第二位审核人复核并填写 `reviewer / review_comment`，确认后改为 `reviewed`。

## 8. 答辩时怎么讲

可以直接用下面这句：

“我们采用人工标注的 gold dataset 评测意图识别效果。除了主意图准确率，还评估多意图 F1、Agent 路由准确率和状态机触发准确率，从而保证指标既能反映模型理解能力，也能反映系统级决策效果。”
