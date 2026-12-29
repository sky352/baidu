# `yangsheng_prompt_opt.py` 项目流程说明（v5）

## 1. 项目目标

该脚本不是训练或微调模型参数，而是自动优化中医养生意图识别 Prompt 中的 `rules_text`。

同一个 vLLM 模型在流程中承担两类工作：

1. 分类器：根据当前规则预测每条 query 的一级、二级标签。
2. 规则优化器：分析错误样本，生成局部修改后的候选规则。

每条候选规则都必须经过小集合预筛、验证集评估、anchor 稳定性检查、回归检查和复杂度惩罚。只有整体收益满足接受条件，才会替换当前最优规则。

## 2. 标签体系

### 2.1 一级标签（L1）

- `养生`
- `泛健康`
- `非养生`

评估时还会把一级标签折叠成二分类：

- 正类：`养生`、`泛健康`
- 负类：`非养生`

因此代码中的 `binary_accuracy` 指正负二分类准确率，不是二级标签准确率。

### 2.2 二级标签（L2）

`养生`下有 7 类：

- 中成药/方剂咨询
- 中医体质调理
- 药食同源/食疗
- 经络穴位/典籍
- 四季时令养生
- 养生动作/方法
- 品牌评价

`泛健康`下有 6 类：

- 医美/注射类
- 抗衰保健品(非传统)
- 疾病管理/治疗
- 医疗检查/手术相关
- 医疗机构/商业信息
- 药品相关

一级为`非养生`时，二级标签为空。

## 3. 输入数据

主数据是 JSON 数组，每条记录主要读取以下字段：

```json
{
  "query": "用户查询",
  "人工确认": "养生",
  "人工确认二级": "中医体质调理"
}
```

兼容逻辑：

- 一级标签也可来自`人工确认一级`。
- 旧标签`泛健康非养生`会被归一化为`泛健康`。
- 无 query 的记录会被跳过。
- 无一级人工标签的样本会被读入，但不参加训练集/验证集评估闭环。

可选的 `--prior-errors` 文件应是包含 `errors` 数组的 JSON 对象。有效历史错例会在优化开始前写入 memory bank。

## 4. 总体流程

```mermaid
flowchart TD
    A[读取标注数据和历史错例] --> B[按一级标签分层切分 train/valid]
    B --> C[加载 vLLM 模型]
    C --> D[选择初始 rules_text]
    D --> E[构建 anchor set 和 memory bank]
    E --> F[用当前规则跑 baseline]
    F --> G{进入优化轮次}
    G --> H[收集 train/valid badcase]
    H --> I[提取 persistent、regression 和 anchor badcase]
    I --> J[构建错误簇、混合 badcase、prescreen set]
    J --> K[Step A: LLM 错误归因]
    K --> L[Step B: LLM 局部改写规则]
    L --> M[结构校验和 prescreen]
    M --> N[完整评估 train/valid/anchor]
    N --> O{acceptance 是否通过}
    O -- 是 --> P[更新 best_rules]
    O -- 否 --> Q[保留当前规则]
    P --> R[记录本轮结果]
    Q --> R
    R --> G
    G -->|轮次结束或无 badcase| S[保存最终规则和汇总]
```

## 5. 启动阶段

### 5.1 参数解析

核心参数：

- `--input`：主数据文件。
- `--model-path`：vLLM 模型路径，必填。
- `--rounds`：最多优化轮数，默认 5。
- `--batch-size`：分类评估批大小，默认 128。
- `--tp-size`：tensor parallel 数量。
- `--gpu-mem`：vLLM 显存使用比例。
- `--valid-ratio`：验证集比例，默认 0.3。
- `--n-candidates`：每轮探索候选数，默认 6。
- `--out-dir`：输出目录。
- `--prior-errors`：历史错例文件。
- `--debug`：打印规则生成和接受判断细节。

### 5.2 数据切分

`split_train_valid()`先按一级标签分桶，再在各桶内部随机打乱和切分，因此 train/valid 大致保持类别分布。随机过程由 `--seed` 控制。

验证集为空时，脚本会退化为使用训练集选规则。这能继续运行，但更容易过拟合。

### 5.3 模型初始化

脚本通过 vLLM 加载一次模型，主要配置包括：

- `dtype="bfloat16"`
- tensor parallel
- prefix caching
- 最大上下文长度
- GPU 显存利用率

后续分类、错误归因和规则改写都复用该模型。

### 5.4 初始规则选择

规则起点按以下优先级查找：

1. 当前 `out_dir/best_rules.txt`
2. 同级 `yangsheng_prompt_opt_out_v5/best_rules.txt`
3. 同级 `yangsheng_prompt_opt_out_v4/best_rules.txt`
4. 代码中的 `DEFAULT_RULES_TEXT`

因此重复运行同一输出目录时，默认会从上次最优规则继续优化。

## 6. 分类推理与缓存

### 6.1 Prompt 构造

`build_prompt()`把当前 `rules_text` 和 query 注入 `PROMPT_TEMPLATE`，要求模型只输出：

```json
{"一级":"养生","二级":"中医体质调理"}
```

分类推理固定使用 `temperature=0`、`top_p=1`，尽量保证评估可复现。

### 6.2 批量生成

`safe_generate_batch()`调用 `llm.generate()`。如果输出因 token 长度被截断，会把该条重新生成，并逐次将 `max_tokens` 翻倍，直到达到上限。

### 6.3 输出解析

解析顺序为：

1. 直接 `json.loads()`。
2. 尝试 `json_repair`。
3. 从输出中扫描完整 `{...}` 片段后再次解析。
4. 对缺少一个右花括号的输出做简单补全。

解析后会校验一级、二级标签是否合法，并兼容旧一级字段 `label`。

### 6.4 预测缓存

缓存键由“规则文本 MD5 + query”组成。相同规则下重复评估同一 query 时直接复用结果；规则发生变化后会自动使用新的缓存键。

缓存只存在于当前 Python 进程内，不会落盘。

## 7. 评估与 badcase 生成

`evaluate()`同时计算三组目标：

1. L1 三分类：精确匹配准确率、macro F1、各类别 precision/recall/F1、混淆分布。
2. 正负二分类：accuracy、precision、recall、F1、TP/FP/FN/TN。
3. L2 分类：只在有`人工确认二级`的样本上计算 accuracy 和各 L2 类别指标。

错误会按以下类型收集：

- `正类内部混淆`
- `漏判(正→负)`
- `误判(负→正)`
- `三分类错分`
- `L2错分`
- `回归错误`
- `L2回归错误`

每条错误还会通过关键词规则附加 trigger tags，例如中医信号、就医机构、商业购买、联用副作用、医美注射等，供后续聚类和采样使用。

综合评分为：

```text
score = 0.35 * L1三分类准确率
      + 0.20 * 正负二分类准确率
      + 0.45 * L2准确率
```

如果数据没有 L2 标注，0.45 的权重会按原 0.35:0.20 的比例重新分配给前两项。

## 8. 三类稳定性机制

### 8.1 Memory bank

memory bank 最多保存 300 个不同错误签名。错误签名包含 query、L1 gold/pred 和 L2 gold/pred。

每轮更新出现次数和最近出现轮次，超过容量时优先保留：

1. 重复出现次数多的错误。
2. 最近仍然出现的错误。

出现至少两次的错误被视为 persistent badcase。

### 8.2 Anchor set

训练集按三个一级标签分别抽取最多 24 条 anchor。优先选择 trigger 较多、query 较长的代表样本。

候选规则在 anchor 上比当前规则少答对超过 1 条，就不能通过 acceptance。

### 8.3 Regression 检测

候选规则与当前规则的验证集预测逐条比较：

- 当前 L1 正确、候选 L1 错误，记为 L1 回归。
- 当前 L2 正确、候选 L2 错误，记为 L2 回归。

候选允许的回归数量必须同时满足：

- 绝对数不超过 6。
- 不超过评估集的 8%。

## 9. 每轮如何准备优化素材

每轮会收集四类错误来源：

- 当前 train/valid 错误。
- memory bank 中的 persistent 错误。
- 相比上一版规则新增的 regression 错误。
- 当前规则在 anchor set 上的错误。

### 9.1 混合 badcase

最多向规则诊断模型提供 48 条 badcase。其中约 40% 配额优先留给正负二分类错误，其余按近期错误、持续错误、回归错误和 anchor 错误分配，并按 gold/pred/trigger 分桶采样，避免只看到单一错误类型。

### 9.2 Prescreen set

从近期、持续、回归和 anchor 样本中抽取并去重，最多 160 条。它用于快速淘汰明显退化的候选，减少完整评估成本。

### 9.3 错误簇

错误按“错误类型 + gold + pred + 主 trigger + gold L2”聚类。验证集、persistent、regression 来源具有不同权重，L2 错误和负类误判也有额外优先级。

排名靠前的错误簇会转换成明确的 `candidate_goal`，例如收紧“非养生→养生”误判，或修复“体质调理 vs 方剂咨询”的 L2 边界。

## 10. 两步式规则生成

### Step A：错误归因

`llm_error_analysis()`向模型提供：

- 当前规则
- 当前验证指标
- 本候选的定向目标
- 混合 badcase

模型只能返回结构化 JSON，包括错误桶、主要冲突、文本梯度、不可改动边界、优先级和风险。

“文本梯度”不是数值梯度，而是自然语言形式的修改方向：哪些规则过宽、哪些覆盖不足、哪些边界冲突、本轮只应改哪 1 到 2 个边界。

Step A 结构不合法时，该候选直接放弃。

### Step B：局部改写

优先调用 `llm_rewrite_rules_by_sections()`：

- 把当前规则拆成 1 至 7 号章节。
- 最多允许更新 3 个章节。
- 每个更新章节必须返回完整章节。
- 单章节不能超过原长度的 1.5 倍。
- 其余章节由程序原样合并，不交给模型重写。

如果章节级改写失败，再调用 `llm_rewrite_rules_minimal()`，让模型返回完整规则，但仍要求保留七章结构、只做最小修改，且总长度不超过当前规则的 2.1 倍。

生成后，`validate_rules_text_candidate()`还会检查标题、七个章节、关键标签、行数、尾部完整性和结构变化幅度。

## 11. 两阶段候选搜索

每轮不是只生成一份规则，而是执行“先探索、后精炼”：

### 11.1 Explore

- 候选数为 `n_candidates`。
- 规则改写温度为 0.7。
- 不同候选使用不同错误采样和不同定向目标。
- 目标是获得有差异的局部修复方案。

### 11.2 Refine

- 候选数为 `max(2, n_candidates // 3)`。
- 规则改写温度为 0.2。
- 如果探索阶段已有被接受的更优规则，就从该规则继续精炼；否则从当前基础规则精炼。

注意：代码称其为 beam search，但实现上保留的是单个阶段最优规则，不是传统的多节点 beam。

## 12. 候选评估与接受条件

每个候选依次经过：

1. 规则结构校验。
2. Prescreen：综合分比基线低超过 0.01，直接淘汰。
3. 完整 train 评估。
4. 完整 valid 评估。
5. Anchor 评估。
6. Regression 统计。
7. Acceptance 判断。

候选有效收益为：

```text
effective_margin
= 候选综合分 - 当前综合分
- 规则复杂度惩罚
- 新增 false positive 惩罚
```

候选必须满足回归限制、anchor 限制、`effective_margin > 0`，且不能触发 L1 硬保护：验证集 L1 三分类退化超过 3 条时无条件拒绝。

满足保护条件后，有三条接受路径：

### 12.1 基础路径

- 正负二分类不下降。
- L1 三分类提高；或者 L1 近似持平且正负二分类提高。

### 12.2 正负二分类主导路径

- `binary_accuracy` 至少提高 0.5%。
- L1 三分类最多退化 2 条样本。

### 12.3 L2 主导路径

- L2 accuracy 至少提高 0.5%。
- L1 三分类最多退化 2 条样本。

同一轮有多个候选通过时，选择惩罚后综合分最高者；同分时优先 anchor 表现更好的候选。

## 13. 主优化循环

`optimize_rules()`的执行顺序如下：

1. 创建输出目录、anchor set 和 memory bank。
2. 用历史错误预热 memory bank。
3. 用初始规则评估 train、valid、anchor，得到 round 0 baseline。
4. 保存 `rules_round_0.txt` 和初始 `best_rules.txt`。
5. 每轮重新评估当前最优规则。
6. 更新 memory bank，计算 persistent 和 regression badcase。
7. 如果 train 已无 badcase，提前停止。
8. 调用 `improve_rules_one_round()`生成和评估候选。
9. 如果某个候选通过，更新 `best_rules`；否则保留原规则。
10. 写入本轮规则和 `history_log.json`。
11. 所有轮次结束后保存最终规则、anchor 集和汇总信息。

## 14. 输出文件

`out_dir` 中会生成：

- `rules_round_0.txt`：初始规则。
- `rules_round_N.txt`：第 N 轮最终返回的候选或保留规则。
- `best_rules.txt`：当前全局最优规则，可作为下次运行起点。
- `history_log.json`：各轮指标、错误数量、是否接受、接受原因。
- `anchor_set.json`：本次运行实际使用的 anchor 样本。
- `final_summary.json`：最终 train/valid 指标、耗时、规则路径和复杂度。

脚本只负责优化规则，不会输出一份全量业务数据预测文件。

## 15. 推荐运行方式

```bash
CUDA_VISIBLE_DEVICES=2,3 python3 yangsheng_prompt_opt.py \
  --input /ssd3/qianxiyu/task/yangsheng_task/中医养生_多标签_intention_dataset.json \
  --prior-errors /home/qianxiyu/task/yangsheng_task/output_mtk_yangsheng_intention_dataset.json \
  --model-path /ssd3/qianxiyu/Qwen3-30B-A3B-Instruct-2507 \
  --rounds 5 \
  --batch-size 128 \
  --tp-size 2 \
  --valid-ratio 0.3 \
  --n-candidates 6 \
  --out-dir ./yangsheng_prompt_opt_out_v5 \
  --debug
```

## 16. 一句话总结

该项目是一个“固定模型、自动优化分类规则”的闭环系统：用当前规则产生预测和错例，让模型针对高价值错误做最小规则修改，再用验证集、anchor、回归和复杂度约束决定是否接纳，最终输出经过多轮筛选的最优 `rules_text`。
