# Marketing Agent Swarm — 营销数据分析多智能体协作系统

基于 **Skills-Agent 两层架构** 的多智能体协作营销数据分析系统，融合 Agent Loop、Agent Swarm、记忆管理和 Milvus 知识库。

## 项目概述

本项目采用创新的 **Skills-Agent 两层架构**，通过 10 个自包含的原子 Skills 和 3 个专业 Agent 协同工作，提供智能、专业的数据分析服务。

### 核心特性

- **Skills 直达架构**: 10 个原子 Skills 自包含，直接转换为 OpenAI function calling 格式
- **Agent Loop**: LLM 驱动的 Skill 调用循环，Agent 自主规划、调用 Skills 并完成任务
- **Agent Swarm**: 真正的群体智能（去中心化协作，自主任务认领，并行执行）
- **记忆系统**: 短期记忆（会话级对话历史）+ 长期记忆（Mem0 跨会话记忆）+ 多轮对话上下文利用
- **Milvus 知识库**: 统一知识管理，语义检索（"DAU怎么算" → "日活跃用户数定义"）
- **Harness Engineering**: 约束驱动 + 熵管理 + 自动修复，保证数据安全、输出合规
- **建模能力**: 特征工程 → 模型训练 → 评估报告 → 预测解释 全流程

## 架构设计

```
用户问题
   ↓
【简单查询】→ 直接调用 Skills → Milvus/SQL
   │                ↓
   │         OpenAI Format
   │
   └─【复杂问题】
          ↓
      SwarmCoordinator（智能路由）
          ↓
      LeadAgent（分解任务）
          ↓
    发布到 SharedContext
          ↓
    ┌─────┴─────┬────────┐
    ↓           ↓        ↓
DataQuery  Analysis  Modeling
(数据查询)  (数据分析) (建模)
    │           │        │
    └───────────┴────────┘
          ↓
    LeadAgent（汇总结果）
          ↓
   SessionSummary（学习）
```

## 3 个专业 Agent

| Agent | 职责 | 常用 Skills |
|-------|------|-------------|
| **DataQueryAgent** | SQL 拉数、表探查、指标检索 | `search_metrics`, `sql_query`, `explore_table` |
| **AnalysisAgent** | 漏斗/留存/分群/归因分析 | `funnel_analysis`, `retention_analysis`, `cohort_analysis` |
| **ModelingAgent** | 特征工程、模型训练、评估 | `feature_engineering`, `train_model`, `evaluate_model` |

## 10 个原子 Skills

| Skill | 功能 | 数据源 |
|-------|------|--------|
| `search_metrics` | 语义搜索指标定义/口径 | Milvus 知识库 |
| `sql_query` | 执行 SQL 查询 | SQLite/Hive/ClickHouse |
| `explore_table` | 探查表结构和数据分布 | 数据库 |
| `funnel_analysis` | 漏斗分析（转化率/流失点） | 规则引擎 |
| `retention_analysis` | 留存分析（Cohort 留存曲线） | 规则引擎 |
| `cohort_analysis` | RFM 分群 / 用户分层 | 规则引擎 |
| `feature_engineering` | 特征工程（编码/标准化/筛选） | Pandas/sklearn |
| `train_model` | 模型训练（XGBoost/LR） | sklearn/xgboost |
| `evaluate_model` | 模型评估（AUC/KS/Lift/PSI） | 评估器 |
| `deep_research` | 深度研究（知识库+案例检索） | Milvus + Mem0 |
| `search_history` | 搜索会话历史（短期记忆） | ShortTermMemory |
| `search_similar_cases` | 搜索相似历史案例（长期记忆） | Mem0 |

## 约束系统（Harness Engineering）

### 数据安全约束

```yaml
# DataQueryAgent
forbidden_actions:
  - execute_write_sql       # 禁止写操作
  - access_sensitive_fields # 未脱敏禁止查隐私字段
  - export_full_table       # 必须带 LIMIT

# AnalysisAgent
forbidden_actions:
  - fabricate_conclusions   # 禁止编造结论
  - ignore_sample_size      # 小样本必须标注警告

# ModelingAgent
forbidden_actions:
  - deploy_without_evaluation # 未评估禁止建议上线
  - use_pii_as_feature       # 禁止用隐私字段做特征
```

### 自动修复

- 缺少数据来源说明 → 自动补全
- 小样本结果 → 自动加警告标签
- 涉及敏感字段 → 自动添加合规提示

## 知识库内容

| 类型 | 内容示例 | 数量 |
|------|---------|------|
| `metric_definition` | DAU/MAU/留存率/转化率/ARPU/ROI/CTR/NPS/GMV 定义 | 10 条 |
| `table_schema` | dwd_user_active_log/dwd_order_detail/dws_user_profile 等 | 6 条 |
| `event_dict` | App启动/页面浏览/Banner点击/加购/下单/支付等埋点定义 | 8 条 |
| `tag_rule` | 高价值用户/价格敏感型/流失预警/RFM分群规则 | 4 条 |
| `analysis_template` | 活动效果分析/用户增长分析/归因分析模板 | 3 条 |
| `historical_case` | 双11归因/流失召回AB测试/购物意向预测模型 | 3 条 |

## 快速开始

### 1. 环境准备

```bash
conda create -n marketing-swarm python=3.12 -y
conda activate marketing-swarm
cd marketing-agent-swarm
```

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

### 3. 配置 API

编辑 `config.py`：

```python
LLM_CONFIG = {
    "api_key": "your-api-key",
    "model_name": "doubao-seed-1-6-flash-250828",
    "base_url": "https://ark.cn-beijing.volces.com/api/v3",
}

MEM0_CONFIG = {"api_key": "m0-your-key"}  # 可选
```

### 4. 初始化知识库

```bash
python knowledge/scripts/import_marketing_data.py
```

### 5. 生成示例业务数据

```bash
python examples/init_demo_data.py
```

该脚本会创建 `data/marketing.db`，包含用户画像、订单、活跃日志、留存、渠道效果和埋点字典 6 张示例表。

### 6. 运行测试

```bash
python main.py
```

### 使用示例

```
>>> DAU 是怎么算的？
[系统] 正在分析... (第 1 次咨询)
[*] 单Agent模式
[时间] 执行耗时：2.15 秒

[结果]
DAU（日活跃用户数）：统计周期内启动过应用的去重设备数。
计算公式：COUNT(DISTINCT device_id) WHERE date = 当前日期
数据来源：dwd_user_active_log
...

>>> 帮我分析一下上月的用户留存情况
[*] 群体智能模式：2 个Agent协作
[时间] 执行耗时：8.32 秒

[结果]
【数据概览】
- 日均活跃用户: 125,430
- 次日留存率: 42.3%
- 7日留存率: 28.1%
...

>>> 建一个购物意向预测模型
[*] 群体智能模式：2 个Agent协作
[结果]
【模型评估】
- AUC: 0.8234
- KS: 0.58
- Lift(Top10%): 3.2x
- 上线建议: 可以上线
...
```

## 目录结构

```
marketing-agent-swarm/
├── agents/                          # 3个 Agent 实现
│   ├── base_agent.py                # Agent 基类
│   ├── data_query_agent.py          # 数据查询 Agent
│   ├── analysis_agent.py            # 数据分析 Agent
│   ├── modeling_agent.py            # 建模 Agent
│   └── skill_registry_mixin.py      # Skill 注册混入
├── core/                            # 核心引擎
│   ├── agent_loop.py                # Agent Loop（LLM驱动Skill调用）
│   ├── llm_client.py                # LLM 客户端（OpenAI兼容）
│   ├── skill_registry.py            # Skill 注册表
│   ├── skill_loader.py              # 动态加载 Skills
│   └── state_manager.py             # 状态管理
├── swarm/                           # Swarm 协调器
│   ├── events.py                    # 事件定义
│   ├── lead_agent.py                # 任务分解和汇总
│   ├── shared_context.py            # 共享环境（信息素）
│   └── swarm_coordinator.py         # 智能路由入口
├── memory/                          # 记忆管理
│   ├── short_term.py                # 短期记忆（会话级）
│   ├── long_term.py                 # 长期记忆（Mem0跨会话）
│   ├── session_summary.py           # 会话总结
│   ├── agent_identity.py            # Agent 身份
│   └── entropy_manager.py           # 熵管理（去重+压缩）
├── constraints/                     # 约束系统（Harness）
│   ├── agent_constraints.yaml       # Agent 能力边界
│   └── swarm_constraints.yaml       # Swarm 协作规则
├── validation/                      # 输出验证和修复
│   └── auto_fixer.py                # 自动修复器
├── knowledge/                       # Milvus 知识库
│   ├── milvus_kb.py                 # 知识库封装
│   ├── data/documents/             # 文档存储
│   └── scripts/
│       └── import_marketing_data.py # 数据导入脚本
├── datasources/                     # 数据源接入层
│   └── sqlite_connector.py          # SQLite 连接器
├── analysis/                        # 分析引擎
│   ├── funnel.py                    # 漏斗分析
│   ├── retention.py                 # 留存分析
│   ├── cohort.py                    # 分群分析
│   └── attribution.py               # 归因分析
├── modeling/                        # 建模引擎
│   ├── feature_engineering.py       # 特征工程
│   ├── trainer.py                   # 模型训练
│   ├── evaluator.py                 # 模型评估
│   └── explainer.py                 # 预测解释
├── .claude/skills/                  # 12 个 Skills
│   ├── search-metrics/              # 指标语义搜索
│   ├── sql-query/                   # SQL 查询
│   ├── explore-table/               # 表结构探查
│   ├── funnel-analysis/             # 漏斗分析
│   ├── retention-analysis/          # 留存分析
│   ├── cohort-analysis/             # 分群分析
│   ├── feature-engineering/         # 特征工程
│   ├── train-model/                 # 模型训练
│   ├── evaluate-model/              # 模型评估
│   ├── deep-research/               # 深度研究
│   ├── search-history/              # 会话历史搜索
│   └── search-similar-cases/        # 相似案例搜索
├── main.py                          # 主入口（交互式对话）
├── config.py                        # 配置文件
├── requirements.txt                 # 依赖列表
└── setup.py                         # 安装脚本
```

## 开发路线图

### ✅ Phase 1: 基础框架（已完成）
- [x] 项目目录结构和核心模块
- [x] 3 个 Agent（DataQuery / Analysis / Modeling）
- [x] 12 个 Skills（自动发现注册）
- [x] Swarm 协作架构（LeadAgent + SharedContext）
- [x] 双层记忆系统（短期 + Mem0 长期）
- [x] Milvus 营销知识库（6 类 34 条文档）

### ✅ Phase 2: 分析引擎（已完成）
- [x] 漏斗分析（FunnelAnalyzer）
- [x] 留存分析（RetentionAnalyzer）
- [x] RFM 分群（CohortAnalyzer）
- [x] 归因分析（AttributionAnalyzer）

### ✅ Phase 3: 建模引擎（已完成）
- [x] 特征工程（FeatureEngineer）
- [x] 模型训练（ModelTrainer, XGBoost/LR）
- [x] 模型评估（ModelEvaluator, AUC/KS/Lift/PSI）
- [x] 预测解释（PredictionExplainer）

### ✅ Phase 4: 约束与安全（已完成）
- [x] YAML 约束定义（数据安全/输出规范）
- [x] 运行时约束验证器
- [x] 自动修复器（数据质量/隐私合规）

### 🔮 Phase 5: 工程化（待扩展）
- [ ] Hive/ClickHouse 数据源适配
- [ ] 查询审计日志
- [ ] 结果缓存机制
- [ ] 对接内部调度平台
- [ ] Web UI / API 服务化

## 免责声明

本系统仅供学习和研究使用。所有数据分析结果仅供参考，具体以实际业务系统为准。涉及用户隐私的数据已做脱敏处理。

## 许可证

MIT License
