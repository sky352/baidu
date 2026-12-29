#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""CLI for the paper assistant skeleton."""

import asyncio

from rich.console import Console
from rich.markdown import Markdown
from rich.prompt import Prompt
from rich.table import Table

from service import SmartCSService


class SmartPaperCLI:
    def __init__(self):
        self.console = Console()
        self.service = SmartCSService()

    def print_banner(self):
        self.console.print("\n[bold cyan]Paper Assistant[/bold cyan] - 论文获取与阅读助手\n")

    def print_help(self):
        table = Table(title="命令列表", show_header=True, header_style="bold magenta")
        table.add_column("命令", style="cyan", width=18)
        table.add_column("说明", style="white")
        table.add_row("help", "显示帮助信息")
        table.add_row("flow", "查看系统流程图")
        table.add_row("status", "查看系统状态")
        table.add_row("library", "查看我的文库")
        table.add_row("tasks", "查看下载任务")
        table.add_row("notes", "查看阅读笔记")
        table.add_row("history", "查看互动历史")
        table.add_row("exit", "退出程序")
        table.add_row("", "")
        table.add_row("[自然语言]", "直接输入需求，例如：帮我找 RAG 论文")
        table.add_row("", "总结《Attention Is All You Need》")
        table.add_row("", "《Attention Is All You Need》这篇论文的方法亮点是什么？")
        table.add_row("", "《LoRA: Low-Rank Adaptation of Large Language Models》有本地实现吗？")
        table.add_row("", "把 LoRA 相关论文加入文库")
        table.add_row("", "导出 BERT 的 BibTeX")
        self.console.print(table)

    async def initialize(self):
        user_id = Prompt.ask("用户ID", default="research_user")
        with self.console.status("初始化中...", spinner="dots"):
            result = await self.service.initialize(user_id=user_id)
        llm_tag = "LLM已启用" if result.get("llm_enabled") else "规则模式"
        impl_tag = f" | 已关联实现: {result.get('implementation_matches', 0)}" if result.get("implementation_matches") else ""
        self.console.print(
            f"✓ 系统已就绪 | 已索引论文: {result.get('papers_indexed', 0)}{impl_tag} | {llm_tag}\n",
            style="green",
        )

    def _render_markdown(self, text: str):
        self.console.print(Markdown(text))

    async def handle_command(self, command: str) -> bool:
        cmd = command.strip()
        if not cmd:
            return True
        if cmd == "help":
            self.print_help()
            return True
        if cmd == "flow":
            self._render_markdown(self._format_flow())
            return True
        if cmd == "status":
            self._render_markdown(self._format_status())
            return True
        if cmd == "library":
            self._render_markdown(self._format_library())
            return True
        if cmd == "tasks":
            self._render_markdown(self._format_tasks())
            return True
        if cmd == "notes":
            self._render_markdown(self._format_notes())
            return True
        if cmd == "history":
            self._render_markdown(self._format_history())
            return True
        if cmd == "exit":
            return False

        result = await self.service.chat(cmd)
        self._render_markdown(result.get("answer", "无结果"))
        return True

    def _format_status(self) -> str:
        status = self.service.get_system_status()
        lines = [
            "# 系统状态",
            f"- 已加载 Agent: {status.get('agents_loaded', 0)}",
            f"- 短期记忆: {status.get('short_term_messages', 0)}",
            f"- 长期互动: {status.get('long_term_interactions', 0)}",
            f"- 熔断器: {status.get('circuit_breaker', 'N/A')}",
        ]
        paper_stats = status.get("paper_stats", {})
        if paper_stats:
            lines.append(f"- 本地论文: {paper_stats.get('total_papers', 0)}")
            lines.append(f"- 文库论文: {paper_stats.get('library_count', 0)}")
            lines.append(f"- 阅读笔记: {paper_stats.get('notes_count', 0)}")
            lines.append(f"- 已关联实现: {paper_stats.get('implementation_count', 0)}")
        task_stats = status.get("download_task_stats", {})
        if task_stats:
            lines.append(f"- 下载任务: {task_stats.get('total_tasks', 0)}")
            lines.append(f"- 排队中: {task_stats.get('queued', 0)}")
        return "\n".join(lines)

    def _format_library(self) -> str:
        items = self.service.get_library(limit=20)
        if not items:
            return "你的文库还是空的。"
        lines = ["# 我的文库"]
        for idx, item in enumerate(items, 1):
            lines.append(f"{idx}. {item['title']} ({item.get('year', '未知')})")
        return "\n".join(lines)

    def _format_tasks(self) -> str:
        tasks = self.service.get_download_tasks(limit=20)
        if not tasks:
            return "暂无下载任务。"
        lines = ["# 下载任务"]
        for task in tasks:
            lines.append(f"- {task['task_id']} | {task['paper_id']} | {task['status']}")
        return "\n".join(lines)

    def _format_notes(self) -> str:
        notes = self.service.get_notes(limit=20)
        if not notes:
            return "暂无阅读笔记。"
        lines = ["# 阅读笔记"]
        for note in notes:
            lines.append(f"- {note['title']}: {note['content']}")
        return "\n".join(lines)

    def _format_history(self) -> str:
        history = self.service.get_history(limit=20)
        if not history:
            return "暂无互动历史。"
        lines = ["# 互动历史"]
        for item in history:
            lines.append(f"- [{item.get('category', 'unknown')}] {item.get('summary', '')}")
        return "\n".join(lines)

    @staticmethod
    def _format_flow() -> str:
        return "\n".join(
            [
                "# 系统流程图",
                "",
                "```text",
                "启动入口",
                "  app.py / api.py / cli.py",
                "          |",
                "          v",
                "SmartCSService.initialize",
                "  |- AgentScope",
                "  |- OpenAIChatModel (有 ARK_API_KEY 时启用)",
                "  |- MemoryManager",
                "  |- PaperDB / DownloadTaskDB",
                "  |- ImplementationIndex",
                "  |- IntentionAgent",
                "  |- LazyAgentRegistry",
                "  |- OrchestrationAgent",
                "",
                "用户输入",
                "    |",
                "    v",
                "SmartCSService.chat",
                "  |- 读取长期记忆和最近对话",
                "  |- IntentionAgent 识别意图",
                "  |    |- paper_search",
                "  |    |- paper_summary",
                "  |    |- paper_qa",
                "  |    |- paper_download",
                "  |    |- citation_export",
                "  |    |- library_manager",
                "  |    |- paper_implementation",
                "  |",
                "  |- clarification.required ?",
                "  |    |- yes -> 返回追问",
                "  |    `- no  -> OrchestrationAgent",
                "  |",
                "  `- OrchestrationAgent (DAG 调度)",
                "       |- 执行子 Agent",
                "       |- OutputValidator 校验输出",
                "       |- Tracer 记录耗时",
                "       |- 更新记忆 / 论文库 / 下载任务",
                "       `- 返回 answer / agents / trace_id",
                "",
                "核心能力",
                "  |- 论文检索: 本地库 + OpenAlex/arXiv",
                "  |- 论文摘要: PDF 分章节摘要 / metadata 摘要",
                "  |- 论文问答: PDF 片段检索问答",
                "  |- 论文下载: 候选 PDF 解析与落盘",
                "  |- 引用导出: BibTeX / APA / GB/T",
                "  |- 文库管理: 收藏 / 笔记 / 查看文库",
                "  `- 实现导航: annotated repo 文档 / 源码 / 中文讲解",
                "```",
            ]
        )

    async def run(self):
        self.print_banner()
        await self.initialize()
        self.print_help()
        while True:
            try:
                user_input = Prompt.ask("\n[bold green]输入[/bold green]")
                should_continue = await self.handle_command(user_input)
                if not should_continue:
                    break
            except (KeyboardInterrupt, EOFError):
                break
        self.service.shutdown()
        self.console.print("\n已退出。\n", style="dim")


if __name__ == "__main__":
    asyncio.run(SmartPaperCLI().run())
