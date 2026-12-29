# 金融分析智能体系统 (Financial Analysis AI Agent System)

## 项目概述

本项目是一个基于 **LangGraph** 的金融分析AI智能体系统，专门用于分析中国A股市场股票。系统采用多智能体并行架构，能够从基本面、技术面、估值和新闻四个维度对股票进行全面分析，并生成综合性投资分析报告。

### 核心特性

- 🤖 **多智能体并行分析**：四个专业分析智能体并行执行，提高效率
- 🔧 **MCP协议集成**：通过Model Context Protocol接入Baostock数据源
- 📊 **全面分析维度**：基本面、技术面、估值、新闻四维度分析
- 📝 **智能报告生成**：自动整合所有分析结果生成综合报告
- 💬 **自然语言交互**：支持多种自然语言查询方式

---

## 项目结构

```
project/Finance/
├── Financial-MCP-Agent/          # 主智能体系统
│   ├── src/
│   │   ├── agents/               # 智能体模块
│   │   │   ├── __init__.py
│   │   │   ├── fundamental_agent.py    # 基本面分析智能体
│   │   │   ├── technical_agent.py      # 技术分析智能体
│   │   │   ├── value_agent.py          # 估值分析智能体
│   │   │   ├── news_agent.py           # 新闻分析智能体
│   │   │   └── summary_agent.py        # 汇总报告智能体
│   │   │
│   │   ├── tools/                # 工具模块
│   │   │   ├── mcp_client.py     # MCP客户端（与数据服务通信）
│   │   │   └── mcp_config.py     # MCP服务器配置
│   │   │
│   │   ├── utils/                # 工具类
│   │   │   ├── state_definition.py     # 状态定义（AgentState）
│   │   │   ├── logging_config.py       # 日志配置
│   │   │   └── execution_logger.py     # 执行日志记录器
│   │   │
│   │   └── main.py               # 主程序入口
│   │
│   ├── logs/                     # 执行日志目录
│   │   └── {timestamp}_{uuid}/   # 每次执行的日志
│   │       ├── agents/           # 各智能体执行日志
│   │       ├── llm_interactions/ # LLM交互记录
│   │       ├── reports/          # 生成的报告
│   │       └── execution_info.json
│   │
│   ├── .env                      # 环境变量配置
│   └── requirements.txt          # 依赖清单
│
└── a-share-mcp-is-just-i-need/   # MCP数据服务
    ├── mcp_server.py             # MCP服务器入口
    ├── src/
    │   ├── data_source_interface.py    # 数据源接口定义
    │   ├── baostock_data_source.py     # Baostock实现
    │   ├── utils.py                    # 工具函数
    │   │
    │   ├── tools/                # MCP工具注册
    │   │   ├── stock_market.py         # 股票行情工具
    │   │   ├── financial_reports.py    # 财务报表工具
    │   │   ├── indices.py              # 指数工具
    │   │   ├── market_overview.py      # 市场概览工具
    │   │   ├── macroeconomic.py        # 宏观经济工具
    │   │   ├── date_utils.py           # 日期工具
    │   │   ├── analysis.py             # 分析工具
    │   │   └── news_crawler.py         # 新闻爬虫工具
    │   │
    │   └── formatting/           # 数据格式化
    │       └── markdown_formatter.py   # Markdown格式化器
    │
    └── pyproject.toml            # 项目配置
```

---

## 系统架构

### 1. 整体架构图

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           用户查询输入                                        │
│                    "分析嘉友国际" / "比亚迪投资价值"                            │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                         main.py - 主程序入口                                  │
│  ┌────────────────────────────────────────────────────────────────────────┐ │
│  │ 1. 自然语言处理：提取股票代码、公司名称                                    │ │
│  │ 2. 股票代码映射：STOCK_NAME_MAP 公司名→股票代码                          │ │
│  │ 3. 初始化状态：AgentState (messages, data, metadata)                    │ │
│  └────────────────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                        LangGraph 工作流引擎                                   │
│  ┌────────────────────────────────────────────────────────────────────────┐ │
│  │                         start_node                                      │ │
│  └────────────────────────────────────────────────────────────────────────┘ │
│                    ╱           │           │           ╲                     │
│                   ▼            ▼           ▼            ▼                    │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐                        │
│  │ 基本面    │ │ 技术面    │ │ 估值      │ │ 新闻      │   ← 并行执行          │
│  │ Agent    │ │ Agent    │ │ Agent    │ │ Agent    │                        │
│  └──────────┘ └──────────┘ └──────────┘ └──────────┘                        │
│       │            │            │            │                               │
│       └────────────┴────────────┴────────────┘                               │
│                           │                                                  │
│                           ▼                                                  │
│  ┌────────────────────────────────────────────────────────────────────────┐ │
│  │                      Summary Agent (汇总智能体)                          │ │
│  │                   整合所有分析结果，生成综合报告                            │ │
│  └────────────────────────────────────────────────────────────────────────┘ │
│                           │                                                  │
│                           ▼                                                  │
│                         END                                                  │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                          输出: 综合分析报告                                    │
│                    保存到 logs/{timestamp}/reports/                           │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 2. MCP服务架构

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                     Financial-MCP-Agent (客户端)                             │
│  ┌────────────────────────────────────────────────────────────────────────┐ │
│  │                    mcp_client.py                                        │ │
│  │                    MultiServerMCPClient                                 │ │
│  └────────────────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                            stdio 通信协议
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                  a-share-mcp-is-just-i-need (MCP服务器)                      │
│  ┌────────────────────────────────────────────────────────────────────────┐ │
│  │                      mcp_server.py                                      │ │
│  │                    FastMCP 服务框架                                      │ │
│  └────────────────────────────────────────────────────────────────────────┘ │
│                                    │                                         │
│     ┌──────────────────────────────┼──────────────────────────────┐         │
│     │                              │                              │         │
│     ▼                              ▼                              ▼         │
│  ┌───────────┐               ┌───────────┐               ┌───────────┐      │
│  │ 股票行情   │               │ 财务报表   │               │ 新闻爬虫   │      │
│  │  工具     │               │  工具     │               │  工具     │      │
│  └───────────┘               └───────────┘               └───────────┘      │
│        │                           │                           │            │
│        └───────────────────────────┼───────────────────────────┘            │
│                                    │                                         │
│                                    ▼                                         │
│  ┌────────────────────────────────────────────────────────────────────────┐ │
│  │                   BaostockDataSource                                    │ │
│  │                   (Baostock API 封装)                                   │ │
│  └────────────────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
                            ┌───────────────┐
                            │   Baostock    │
                            │   A股数据API   │
                            └───────────────┘
```

---

## 核心模块详解

### 1. 主程序 (main.py)

主程序是整个系统的入口，负责以下核心功能：

#### 1.1 自然语言处理

```python
def extract_stock_info(query):
    """精确提取股票代码和公司名称"""
    # 支持多种查询格式：
    # - "分析嘉友国际"
    # - "请帮我分析一下嘉友国际(603871)"
    # - "603871 这个股票值得买吗？"
    # - "比亚迪的投资价值如何"
```

#### 1.2 股票代码映射

```python
STOCK_NAME_MAP = {
    "嘉友国际": "sh.603871",
    "比亚迪": "sz.002594",
    "宁德时代": "sz.300750",
    "贵州茅台": "sh.600519",
    # ... 50+ 常用A股公司
}
```

#### 1.3 LangGraph工作流定义

```python
# 创建工作流图
workflow = StateGraph(AgentState)

# 添加节点
workflow.add_node("start_node", lambda state: state)
workflow.add_node("fundamental_analyst", fundamental_agent)
workflow.add_node("technical_analyst", technical_agent)
workflow.add_node("value_analyst", value_agent)
workflow.add_node("news_analyst", news_agent)
workflow.add_node("summarizer", summary_agent)

# 设置并行执行边
workflow.add_edge("start_node", "fundamental_analyst")
workflow.add_edge("start_node", "technical_analyst")
workflow.add_edge("start_node", "value_analyst")
workflow.add_edge("start_node", "news_analyst")

# 汇聚到总结智能体
workflow.add_edge("fundamental_analyst", "summarizer")
workflow.add_edge("technical_analyst", "summarizer")
workflow.add_edge("value_analyst", "summarizer")
workflow.add_edge("news_analyst", "summarizer")

workflow.add_edge("summarizer", END)
```

### 2. 智能体模块 (agents/)

所有智能体都基于 **ReAct (Reasoning + Acting)** 框架，通过LangGraph的`create_react_agent`创建。

#### 2.1 基本面分析智能体 (fundamental_agent.py)

**职责**：分析公司财务状况和盈利能力

**分析维度**：
- 📋 公司基本信息和行业背景
- 📊 最新财务报表数据（资产负债表、利润表、现金流量表）
- 📈 盈利能力指标（毛利率、净利率、ROE等）
- 📉 成长能力指标（收入增长率、利润增长率等）
- ⚙️ 运营效率指标（应收周转率、存货周转率等）
- 💰 偿债能力指标（资产负债率、流动比率等）
- 🎁 历史分红情况

#### 2.2 技术分析智能体 (technical_agent.py)

**职责**：分析股票价格趋势和技术指标

**分析维度**：
- 📊 股票基本信息和最新价格
- 📈 历史K线数据（3-6个月）
- 📉 价格趋势和技术形态
- 📊 成交量变化分析
- 🔧 主要技术指标（MA、MACD、RSI等）
- 📍 支撑位和阻力位识别

#### 2.3 估值分析智能体 (value_agent.py)

**职责**：评估股票估值水平

**分析维度**：
- 💰 市值和股价信息
- 📊 主要估值指标（PE、PB、PS等）
- 📈 与行业平均水平对比
- 📉 历史估值变化趋势
- 🎁 股息数据和收益率
- 💵 内在价值计算

#### 2.4 新闻分析智能体 (news_agent.py)

**职责**：分析新闻情感和风险

**分析维度**：
- 📰 最新相关新闻（至少5条）
- 😊 情感分析（1-5分评级）
- ⚠️ 风险评估（1-5分评级）
- 📈 对股价潜在影响分析
- 🔍 关键事件和趋势识别

#### 2.5 汇总智能体 (summary_agent.py)

**职责**：整合所有分析结果，生成综合报告

**功能**：
- 📥 收集四个分析智能体的输出
- 🔄 处理可能的错误信息
- 📝 使用LLM生成综合分析报告
- 💾 保存报告到指定目录

### 3. MCP工具模块 (tools/)

#### 3.1 MCP客户端 (mcp_client.py)

```python
async def get_mcp_tools():
    """
    初始化MultiServerMCPClient并获取MCP工具
    """
    _mcp_client_instance = MultiServerMCPClient(SERVER_CONFIGS)
    loaded_tools = await _mcp_client_instance.get_tools()
    return loaded_tools
```

#### 3.2 MCP配置 (mcp_config.py)

```python
SERVER_CONFIGS = {
    "a_share_mcp_v2": {
        "command": "uv",
        "args": [
            "run",
            "--directory",
            r"/home/qianxiyu/project/Finance/a-share-mcp-is-just-i-need",
            "python",
            "mcp_server.py"
        ],
        "transport": "stdio",
    }
}
```

### 4. 状态定义 (state_definition.py)

```python
class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], operator.add]
    data: Annotated[Dict[str, Any], merge_dicts]
    metadata: Annotated[Dict[str, Any], merge_dicts]
```

**状态字段说明**：
- `messages`: LangChain消息列表，用于智能体对话
- `data`: 应用数据字典，包含用户查询、股票信息、各智能体分析结果
- `metadata`: 元数据字典，存储运行时信息

---

## MCP数据服务详解 (a-share-mcp-is-just-i-need)

### 1. 服务入口 (mcp_server.py)

```python
# 初始化数据源
active_data_source: FinancialDataSource = BaostockDataSource()

# 创建FastMCP应用
app = FastMCP()

# 注册各类工具
register_stock_market_tools(app, active_data_source)
register_financial_report_tools(app, active_data_source)
register_index_tools(app, active_data_source)
register_market_overview_tools(app, active_data_source)
register_macroeconomic_tools(app, active_data_source)
register_date_utils_tools(app, active_data_source)
register_analysis_tools(app, active_data_source)
register_news_crawler_tools(app, active_data_source)
```

### 2. 可用MCP工具清单

| 工具类别 | 工具名称 | 功能描述 |
|---------|---------|---------|
| **股票行情** | `get_historical_k_data` | 获取历史K线数据 |
| | `get_stock_basic_info` | 获取股票基本信息 |
| **财务报表** | `get_profit_data` | 获取盈利能力数据 |
| | `get_operation_data` | 获取运营能力数据 |
| | `get_growth_data` | 获取成长能力数据 |
| | `get_balance_data` | 获取资产负债表数据 |
| | `get_cash_flow_data` | 获取现金流量数据 |
| | `get_dupont_data` | 获取杜邦分析数据 |
| **指数成分** | `get_sz50_stocks` | 获取深证50成分股 |
| | `get_hs300_stocks` | 获取沪深300成分股 |
| | `get_zz500_stocks` | 获取中证500成分股 |
| **宏观经济** | `get_deposit_rate_data` | 获取存款利率 |
| | `get_loan_rate_data` | 获取贷款利率 |
| | `get_money_supply_data_month` | 获取月度货币供应量 |
| **日期工具** | `get_trade_dates` | 获取交易日历 |
| | `get_latest_trading_date` | 获取最新交易日 |
| **新闻爬虫** | `crawl_news` | 爬取相关新闻 |

### 3. 数据源实现 (baostock_data_source.py)

基于Baostock API封装，提供统一的数据访问接口：

```python
class BaostockDataSource(FinancialDataSource):
    def get_historical_k_data(self, code, start_date, end_date, frequency="d", adjust_flag="3", fields=None):
        """获取历史K线数据"""
        
    def get_profit_data(self, code, year, quarter):
        """获取盈利能力数据"""
        
    def get_stock_basic_info(self, code, fields=None):
        """获取股票基本信息"""
        
    def crawl_news(self, query, top_k=10):
        """爬取新闻"""
```

---

## 执行流程详解

### 完整执行流程图

```
┌──────────────────────────────────────────────────────────────────────────┐
│                          Step 1: 用户输入                                 │
│                     python -m src.main --command "分析嘉友国际"            │
└──────────────────────────────────────────────────────────────────────────┘
                                     │
                                     ▼
┌──────────────────────────────────────────────────────────────────────────┐
│                       Step 2: 环境变量加载                                │
│  load_dotenv() 加载 .env 文件：                                           │
│  - OPENAI_COMPATIBLE_API_KEY=EMPTY                                       │
│  - OPENAI_COMPATIBLE_BASE_URL=http://localhost:8010/v1                   │
│  - OPENAI_COMPATIBLE_MODEL=/home/qianxiyu/models/Fin-R1                  │
│  - USE_LOCAL_MODEL=local                                                 │
└──────────────────────────────────────────────────────────────────────────┘
                                     │
                                     ▼
┌──────────────────────────────────────────────────────────────────────────┐
│                       Step 3: 自然语言解析                                │
│  extract_stock_info("分析嘉友国际")                                       │
│  → company_name = "嘉友国际"                                              │
│  → stock_code = "sh.603871" (从STOCK_NAME_MAP查找)                        │
└──────────────────────────────────────────────────────────────────────────┘
                                     │
                                     ▼
┌──────────────────────────────────────────────────────────────────────────┐
│                       Step 4: 初始化状态                                  │
│  initial_state = AgentState(                                             │
│      messages=[],                                                        │
│      data={                                                              │
│          "query": "分析嘉友国际",                                          │
│          "company_name": "嘉友国际",                                       │
│          "stock_code": "sh.603871",                                      │
│          "current_date": "2026-02-24",                                   │
│          ...                                                             │
│      },                                                                  │
│      metadata={}                                                         │
│  )                                                                       │
└──────────────────────────────────────────────────────────────────────────┘
                                     │
                                     ▼
┌──────────────────────────────────────────────────────────────────────────┐
│                       Step 5: 编译工作流                                  │
│  app = workflow.compile()                                                │
└──────────────────────────────────────────────────────────────────────────┘
                                     │
                                     ▼
┌──────────────────────────────────────────────────────────────────────────┐
│                       Step 6: 执行工作流                                  │
│  final_state = await app.ainvoke(initial_state)                          │
└──────────────────────────────────────────────────────────────────────────┘
                                     │
           ┌────────────┬────────────┼────────────┬────────────┐
           ▼            ▼            ▼            ▼            │
    ┌───────────┐ ┌───────────┐ ┌───────────┐ ┌───────────┐   │
    │ 基本面    │ │ 技术分析  │ │ 估值分析  │ │ 新闻分析  │   │
    │ 分析      │ │           │ │           │ │           │   │
    └───────────┘ └───────────┘ └───────────┘ └───────────┘   │
         │              │             │             │          │
         │    ┌─────────┴─────────────┴─────────────┘          │
         │    │                                                │
         │    │  每个智能体执行过程:                            │
         │    │  1. 获取MCP工具 (get_mcp_tools)                │
         │    │  2. 创建ReAct Agent                            │
         │    │  3. 调用LLM + 工具完成分析                      │
         │    │  4. 更新状态数据                                │
         │    │                                                │
         └────┴─────────────────────────────────────────────────┘
                                     │
                                     ▼
┌──────────────────────────────────────────────────────────────────────────┐
│                       Step 7: 汇总分析                                    │
│  summary_agent:                                                          │
│  1. 收集 fundamental_analysis, technical_analysis,                       │
│     value_analysis, news_analysis                                        │
│  2. 构建综合分析提示词                                                    │
│  3. 调用LLM生成综合报告                                                   │
│  4. 清理输出 (clean_llm_output)                                          │
│  5. 截断报告 (truncate_report_at_baseline_time)                          │
└──────────────────────────────────────────────────────────────────────────┘
                                     │
                                     ▼
┌──────────────────────────────────────────────────────────────────────────┐
│                       Step 8: 保存报告                                    │
│  保存位置: logs/{timestamp}_{uuid}/reports/final_report.md               │
└──────────────────────────────────────────────────────────────────────────┘
```

### 单个智能体执行流程

以基本面分析智能体为例：

```
┌──────────────────────────────────────────────────────────────────────────┐
│                    fundamental_agent(state) 执行流程                      │
└──────────────────────────────────────────────────────────────────────────┘
                                     │
                                     ▼
┌──────────────────────────────────────────────────────────────────────────┐
│  1. 提取状态数据                                                          │
│     current_data = state.get("data", {})                                 │
│     user_query = current_data.get("query")                               │
│     stock_code = current_data.get("stock_code")                          │
│     company_name = current_data.get("company_name")                      │
└──────────────────────────────────────────────────────────────────────────┘
                                     │
                                     ▼
┌──────────────────────────────────────────────────────────────────────────┐
│  2. 创建LLM实例                                                           │
│     llm = ChatOpenAI(                                                    │
│         model=model_name,                                                │
│         api_key=api_key,                                                 │
│         base_url=base_url,                                               │
│         temperature=0.3,                                                 │
│         max_tokens=2000                                                  │
│     )                                                                    │
└──────────────────────────────────────────────────────────────────────────┘
                                     │
                                     ▼
┌──────────────────────────────────────────────────────────────────────────┐
│  3. 获取MCP工具                                                           │
│     mcp_tools = await get_mcp_tools()                                    │
│     # 返回: [get_historical_k_data, get_stock_basic_info,                │
│     #        get_profit_data, get_balance_data, crawl_news, ...]         │
└──────────────────────────────────────────────────────────────────────────┘
                                     │
                                     ▼
┌──────────────────────────────────────────────────────────────────────────┐
│  4. 创建ReAct Agent                                                       │
│     agent = create_react_agent(llm, mcp_tools)                           │
└──────────────────────────────────────────────────────────────────────────┘
                                     │
                                     ▼
┌──────────────────────────────────────────────────────────────────────────┐
│  5. 构建分析请求                                                          │
│     agent_input = """                                                    │
│     请分析{company_name}（股票代码：{stock_code}）的基本面情况。            │
│     当前时间：{current_time_info}                                         │
│     请进行以下基本面分析：                                                 │
│     1. 获取公司基本信息和行业背景                                          │
│     2. 获取最新财务报表数据...                                             │
│     """                                                                  │
└──────────────────────────────────────────────────────────────────────────┘
                                     │
                                     ▼
┌──────────────────────────────────────────────────────────────────────────┐
│  6. 调用ReAct Agent                                                       │
│     response = await agent.ainvoke({                                     │
│         "messages": [HumanMessage(content=agent_input)]                  │
│     })                                                                   │
│                                                                          │
│     ReAct循环:                                                            │
│     ┌─────────────────────────────────────────────────────────────────┐ │
│     │  Thought: 我需要先获取公司基本信息                                │ │
│     │  Action: get_stock_basic_info(code="sh.603871")                 │ │
│     │  Observation: {code: "sh.603871", name: "嘉友国际", ...}         │ │
│     │                                                                  │ │
│     │  Thought: 接下来获取盈利能力数据                                  │ │
│     │  Action: get_profit_data(code="sh.603871", year="2025", ...)    │ │
│     │  Observation: {ROE: 15.2%, 净利率: 8.5%, ...}                    │ │
│     │                                                                  │ │
│     │  ... (多轮工具调用)                                              │ │
│     │                                                                  │ │
│     │  Final Answer: 基本面分析报告...                                  │ │
│     └─────────────────────────────────────────────────────────────────┘ │
└──────────────────────────────────────────────────────────────────────────┘
                                     │
                                     ▼
┌──────────────────────────────────────────────────────────────────────────┐
│  7. 提取分析结果                                                          │
│     ai_messages = [msg for msg in messages if isinstance(msg, AIMessage)]│
│     final_output = ai_messages[-1].content                               │
└──────────────────────────────────────────────────────────────────────────┘
                                     │
                                     ▼
┌──────────────────────────────────────────────────────────────────────────┐
│  8. 更新状态并返回                                                        │
│     current_data["fundamental_analysis"] = final_output                  │
│     return {                                                             │
│         "data": current_data,                                            │
│         "messages": current_messages,                                    │
│         "metadata": current_metadata                                     │
│     }                                                                    │
└──────────────────────────────────────────────────────────────────────────┘
```

---

## 环境配置

### 1. 环境变量 (.env)

```bash
# LLM服务配置
OPENAI_COMPATIBLE_API_KEY=EMPTY
OPENAI_COMPATIBLE_BASE_URL=http://localhost:8010/v1
OPENAI_COMPATIBLE_MODEL=/home/qianxiyu/models/Fin-R1

# 模型选择 (api/local)
USE_LOCAL_MODEL=local
```

### 2. 依赖安装

```bash
# Financial-MCP-Agent 依赖
pip install langgraph langchain langchain-openai langchain-mcp-adapters
pip install python-dotenv torch transformers

# a-share-mcp-is-just-i-need 依赖
pip install baostock pandas mcp requests beautifulsoup4
```

### 3. vLLM服务启动

```bash
cd /home/qianxiyu
python -m vllm.entrypoints.openai.api_server \
    --model /home/qianxiyu/models/Fin-R1 \
    --served-model-name /home/qianxiyu/models/Fin-R1 \
    --tensor-parallel-size 8 \
    --gpu-memory-utilization 0.9 \
    --max-model-len 8192 \
    --trust-remote-code \
    --port 8010 \
    --enable-auto-tool-choice \
    --tool-call-parser hermes
```

---

## 运行方式

### 1. 命令行模式

```bash
cd /home/qianxiyu/project/Finance/Financial-MCP-Agent
export PYTHONPATH=./

# 分析指定股票
python3 -m src.main --command "分析嘉友国际"
python3 -m src.main --command "比亚迪的投资价值如何"
python3 -m src.main --command "分析603871"
```

### 2. 交互式模式

```bash
cd /home/qianxiyu/project/Finance/Financial-MCP-Agent
export PYTHONPATH=./
python3 -m src.main
# 然后根据提示输入查询
```

---

## 输出示例

### 日志目录结构

```
logs/20250810_104557_d77c13f2/
├── agents/
│   ├── fundamental_agent_execution.json
│   ├── technical_agent_execution.json
│   ├── value_agent_execution.json
│   ├── news_agent_execution.json
│   └── summary_agent_execution.json
├── llm_interactions/
│   ├── fundamental_agent_react_agent_xxx.json
│   ├── fundamental_agent_react_agent_xxx.txt
│   ├── technical_agent_react_agent_xxx.json
│   ├── ...
│   └── summary_agent_summary_generation_xxx.txt
├── reports/
│   ├── final_report.md          # 最终分析报告
│   └── final_report_info.json   # 报告元信息
├── execution_info.json          # 执行信息
└── EXECUTION_SUMMARY.md         # 执行摘要
```

### 报告示例结构

```markdown
# [嘉友国际](sh.603871) 综合分析报告

## 执行摘要
- 分析对象：嘉友国际 (sh.603871)
- 分析时间：2026年02月24日
- 综合评级：★★★★☆

## 一、基本面分析
### 1.1 公司概况
### 1.2 财务状况
### 1.3 盈利能力
...

## 二、技术面分析
### 2.1 价格趋势
### 2.2 技术指标
...

## 三、估值分析
### 3.1 估值指标
### 3.2 行业对比
...

## 四、新闻舆情分析
### 4.1 近期新闻
### 4.2 情感评估
### 4.3 风险提示
...

## 五、投资建议
### 5.1 综合评价
### 5.2 风险提示
### 5.3 投资策略建议

---
分析基准时间：2026年02月24日 11:00:00
```

---

## 技术栈总结

| 技术组件 | 用途 |
|---------|------|
| **LangGraph** | 多智能体工作流编排 |
| **LangChain** | LLM交互框架 |
| **MCP (Model Context Protocol)** | 工具调用协议 |
| **FastMCP** | MCP服务器框架 |
| **vLLM** | 本地LLM推理服务 |
| **Fin-R1** | 金融领域大语言模型 |
| **Baostock** | A股数据API |
| **Pandas** | 数据处理 |
| **Python asyncio** | 异步执行 |

---

## 扩展指南

### 添加新的分析智能体

1. 在 `src/agents/` 创建新智能体文件
2. 实现 `async def new_agent(state: AgentState) -> AgentState`
3. 在 `main.py` 中注册新节点和边
4. 更新 `summary_agent.py` 以整合新分析结果

### 添加新的MCP工具

1. 在 `a-share-mcp-is-just-i-need/src/tools/` 创建新工具模块
2. 实现工具函数并使用 `@app.tool()` 装饰
3. 在 `mcp_server.py` 中注册新工具模块

---

*文档最后更新：2026-02-24*