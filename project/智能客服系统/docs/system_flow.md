# Paper Assistant 系统流程

这份文档按当前代码整理，用于说明项目从旧客服系统改造成论文获取与阅读助手后的主流程。

## 1. 当前定位

系统现在的目标是：围绕论文检索、论文摘要、论文问答、论文实现导航、PDF 获取、文库管理和引用导出，提供一个可通过 Gradio、FastAPI 和 CLI 访问的多 Agent 论文助手。

当前核心入口：

- `app.py`: Gradio 可视化界面
- `api.py`: FastAPI + SSE 接口
- `cli.py`: 命令行入口

三种入口都复用 `SmartCSService`，后续如果重命名，可以改成 `PaperAssistantService`，但不影响当前运行结构。

## 2. 初始化流程

```mermaid
flowchart TD
    A[启动入口] --> B{入口类型}
    B --> B1[Gradio app.py]
    B --> B2[FastAPI api.py]
    B --> B3[CLI cli.py]

    B1 --> C[SmartCSService]
    B2 --> C
    B3 --> C

    C --> D[initialize user_id]
    D --> E[init_agentscope]
    E --> F{ARK_API_KEY 是否存在}
    F -->|是| F1[创建 OpenAIChatModel]
    F -->|否| F2[规则模式]

    D --> G[MemoryManager]
    D --> H[IntentionAgent]
    D --> I[LazyAgentRegistry]
    D --> J[Tracer]
    D --> K[OutputValidator]
    D --> L[PaperDB SQLite]
    D --> M[DownloadTaskDB SQLite]
    D --> N[ImplementationIndex]
    D --> O[OrchestrationAgent]
    D --> P[CircuitBreaker]

    L --> L1[seed_demo_data 保底样例论文]
    N --> N1[按 arXiv ID 关联本地实现文档和源码]
    I --> O
    G --> O
    J --> O
    K --> O
    H --> Q[初始化完成]
    O --> Q
    P --> Q
```

## 3. 单次对话流程

```mermaid
flowchart TD
    A[用户输入] --> B[SmartCSService.chat]
    B --> C{系统是否初始化}
    C -->|否| C1[返回系统未初始化]
    C -->|是| D{熔断器是否打开}
    D -->|是| D1[返回服务暂时不可用]
    D -->|否| E[_get_long_term_summary]

    E --> F[拼接短期上下文和长期偏好]
    F --> G[IntentionAgent.reply]
    G --> H[输出意图 JSON]

    H --> I{是否需要澄清}
    I -->|是| I1[返回追问并写入记忆]
    I -->|否| J[写入用户消息]

    J --> K[OrchestrationAgent.reply]
    K --> L[DAGEngine 构建 agent_schedule]
    L --> M[LazyAgentRegistry 懒加载技能 Agent]
    M --> N{执行论文技能}

    N --> N1[paper_search]
    N --> N2[paper_summary]
    N --> N3[paper_qa]
    N --> N4[paper_implementation]
    N --> N5[paper_download]
    N --> N6[library_manager]
    N --> N7[citation_export]

    N1 --> O[OutputValidator]
    N2 --> O
    N3 --> O
    N4 --> O
    N5 --> O
    N6 --> O
    N7 --> O

    O --> P[Tracer 记录执行耗时]
    P --> Q[聚合结果]
    Q --> R[写入长期记忆]
    R --> S[返回 answer / trace_id / agents_called]
```

## 4. 论文检索流程

```mermaid
flowchart TD
    A[paper_search] --> B[读取 rewritten_query]
    B --> C[本地 PaperDB 关键词检索]
    B --> D{PAPER_EXTERNAL_SEARCH 是否开启}
    D -->|是| E[OpenAlex 搜索]
    D -->|是| F[arXiv 搜索]
    D -->|否| G[只返回本地结果]

    E --> H[标准化论文元数据]
    F --> H
    H --> I[PaperDB.upsert_paper]
    C --> J[本地结果]
    I --> K[外部补充结果]
    J --> L[去重合并]
    K --> L
    L --> M[返回论文列表和 selected_paper_id]
```

## 5. PDF 下载流程

```mermaid
flowchart TD
    A[paper_download] --> B[定位目标论文]
    B --> C[构造下载候选]
    C --> C1[PaperDB best_pdf_url]
    C --> C2[arXiv Adapter]
    C --> C3[OpenAlex Adapter]
    C --> C4[Unpaywall Adapter]

    C1 --> D[按置信度去重排序]
    C2 --> D
    C3 --> D
    C4 --> D

    D --> E{是否有候选}
    E -->|否| E1[创建 manual_review 下载任务]
    E -->|是| F[创建 resolving/downloading 任务]
    F --> G[请求候选 PDF]
    G --> H{下载是否成功}
    H -->|是| I[写入 data/papers/*.pdf]
    I --> J[更新 papers.db 下载状态]
    I --> K[更新 download_tasks.db completed]
    H -->|否| L[更新任务为 failed 并保留候选链接]
```

## 6. 论文问答流程

```mermaid
flowchart TD
    A[paper_qa] --> B[定位目标论文]
    B --> C{本地是否已有 PDF}
    C -->|是| D[pdftotext 提取前几页正文]
    C -->|否| E[退回 abstract / metadata]

    D --> F[按问题做片段检索]
    E --> F
    F --> G{是否启用 LLM}
    G -->|是| H[基于片段生成回答]
    G -->|否| I[基于片段拼装回答]
    H --> J[返回答案与相关片段]
    I --> J
```

## 7. 论文实现导航流程

```mermaid
flowchart TD
    A[paper_implementation] --> B[按论文标题 / paper_id / 上下文定位论文]
    B --> C[读取 metadata_json 中的实现索引]
    C --> D{是否已有实现映射}
    D -->|否| E[按 arXiv ID 查询 annotated repo 索引]
    D -->|是| F[直接返回实现资源]
    E --> G[返回英文文档 / 源码 / 中文文档 / 本地 PDF]
    F --> G
```

## 8. 数据层

- `data/papers.db`: 论文元数据、文库、阅读笔记、PDF 下载状态。
- `data/download_tasks.db`: 下载任务、候选源、HTTP 状态、文件大小、SHA256。
- `data/memory/*.json`: 用户长期偏好和历史互动。
- `data/papers/`: PDF 下载目标目录，默认由 `PAPER_DOWNLOAD_DIR` 控制。

## 9. 现存遗留项

旧客服系统相关的订单库、工单库、客服技能和旧意图评测数据仍保留在仓库中，主要用于兼容和参考。当前论文助手主流程不会主动调度这些旧技能。后续正式整理时建议把它们移动到 `legacy/` 或单独分支。
