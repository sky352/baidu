# 居丽叶简历项目7：医疗助手

这是一个围绕医疗场景构建的项目目录，主要包含两个方向：

- `medix-agent-swarm/`：医疗助手主应用，基于多智能体协作、记忆管理和知识库检索实现交互式医疗咨询。
- `MediX-R1/`：医疗模型的训练与评测代码，包含评测流水线和训练脚本。
- `marketing-agent-swarm/`：同一套 swarm 框架下的另一个实验工程，保留在当前目录中供参考。
- `config.py`：全局配置文件，供 `medix-agent-swarm` 读取 LLM 和长期记忆服务配置。

## 项目概览

### 1. `medix-agent-swarm/`
医疗助手主工程，核心能力包括：

- 多 Agent 协作：根据问题复杂度自动选择单 Agent 或 Swarm 模式。
- Skills 直达架构：将 Skills 直接映射为 OpenAI-compatible function calling 格式。
- 记忆系统：支持短期会话记忆和长期记忆（Mem0）。
- 知识库检索：集成 Milvus / 向量检索能力，用于医学知识查询。
- 交互式 CLI：可直接在命令行中输入健康问题进行咨询。

常见入口：

- 主程序：`medix-agent-swarm/main.py`
- 依赖文件：`medix-agent-swarm/requirements.txt`
- 安装脚本：`medix-agent-swarm/setup.py`
- 详细说明：`medix-agent-swarm/README.md`

### 2. `MediX-R1/`
医疗大模型相关工程，分为两个部分：

- `eval/`：模型评测流水线，支持生成、评测、打分三阶段。
- `training/`：模型训练代码，支持 DAPO / GRPO 等训练脚本。

### 3. `marketing-agent-swarm/`
这是另一个基于 swarm 的实验工程，结构与 `medix-agent-swarm` 接近，保留了 agent、swarm、memory、knowledge、validation 等模块。

## 整体实施路径

这个项目可以按下面的路径理解和推进：

1. **先定配置和数据入口**
   - 在根目录 `config.py` 里配置 LLM 和 Mem0。
   - 在 `MediX-R1/eval/tasks.yaml` 里配置评测数据集、题目列和答案列。

2. **搭建医疗助手主应用**
   - 以 `medix-agent-swarm/main.py` 为入口。
   - 由 `SwarmCoordinator` 负责路由决策：简单问题走单 Agent，复杂问题走 Swarm。
   - `LeadAgent` 负责任务分解，`ConsultationAgent`、`DiagnosticAgent`、`ResearchAgent` 负责具体处理。
   - `core/`、`memory/`、`knowledge/`、`constraints/`、`validation/` 分别提供技能调度、记忆、知识库、约束和自动修复能力。

3. **补齐测试和验证**
   - 用 `examples/test_all.py` 先跑通主流程。
   - 再根据约束和自动修复模块收敛输出质量。

4. **训练和评测模型**
   - `MediX-R1/training/` 负责训练流程。
   - `MediX-R1/eval/` 负责生成、judge 评测和分数汇总。

5. **保留并参考实验工程**
   - `marketing-agent-swarm/` 是另一套 swarm 实验实现，结构上和医疗助手主工程接近，可作为并行参考。

## 架构图

```mermaid
flowchart TD
    U[用户 / CLI 输入问题] --> M[medix-agent-swarm/main.py]
    M --> C[SwarmCoordinator]
    C --> SM[短期记忆 / 长期记忆 / 会话总结]
    C --> L[LeadAgent 任务分解]
    L -->|单任务| A1[ConsultationAgent]
    L -->|单任务| A2[DiagnosticAgent]
    L -->|单任务| A3[ResearchAgent]
    L -->|多任务| S[SharedContext + Worker Pool]
    A1 --> K[Skills / 知识库 / LLM]
    A2 --> K
    A3 --> K
    S --> K
    K --> O[结构化回答 / 建议 / 免责声明]
    O --> U

    D[MediX-R1/eval/tasks.yaml] --> E[MediX-R1/eval/eval.py]
    E --> G[生成候选回答]
    G --> J[Qwen/Qwen3-14B 或 OpenRouter Judge]
    J --> R[打分与汇总]

    T[MediX-R1/training/] --> E
    X[marketing-agent-swarm/] -. 参考实现 .-> C
```

## 快速开始

### 环境准备

建议使用 Python 3.10+ 和独立虚拟环境：

```bash
conda create -n medix-swarm python=3.12 -y
conda activate medix-swarm
```

### 安装医疗助手依赖

```bash
cd medix-agent-swarm
pip install -r requirements.txt
```

### 配置 API

在项目根目录下的 `config.py` 中填写 LLM 和 Mem0 配置，例如：

```python
LLM_CONFIG = {
    "api_key": "your-llm-api-key",
    "model_name": "your-model-name",
    "base_url": "https://api.openai.com/v1",
    "temperature": 0.7,
    "max_tokens": 8192,
}

MEM0_CONFIG = {
    "api_key": "your-mem0-api-key",
}
```

### 初始化知识库

如果需要使用知识检索能力，先导入知识库数据：

```bash
python knowledge/scripts/import_hardcoded_data.py
```

### 运行测试

```bash
python examples/test_all.py
```

### 启动医疗助手

```bash
python main.py
```

如果需要更详细的日志：

```bash
python main.py --verbose
```

## `medix-agent-swarm` 目录结构

- `agents/`：咨询、诊断、研究等 Agent 实现
- `core/`：Agent Loop、LLM 客户端、Skill 注册与状态管理
- `swarm/`：多 Agent 协调、任务分解与结果汇总
- `memory/`：短期记忆、长期记忆和会话总结
- `knowledge/`：知识库数据与导入脚本
- `constraints/`：约束和验证规则
- `validation/`：自动修复与输出校验
- `examples/`：示例和测试入口

## `MediX-R1` 目录结构

- `eval/`：模型推理、评测和结果汇总
- `training/`：训练脚本、奖励函数和模型合并脚本

## 说明

- 这个目录更适合作为项目总入口文档。
- 如果只需要医疗助手主程序的说明，可以直接查看 `medix-agent-swarm/README.md`。
- 项目包含医疗相关能力，但实际输出仍应结合专业人员判断，不应替代诊疗建议。
