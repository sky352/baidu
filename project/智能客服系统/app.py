#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Gradio UI for the paper assistant skeleton."""

import asyncio
from typing import List, Tuple

import gradio as gr

from service import SmartCSService

_service = SmartCSService()
_initialized = False


def _ensure_event_loop():
    try:
        loop = asyncio.get_event_loop()
        if loop.is_closed():
            raise RuntimeError
    except RuntimeError:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
    return loop


def init_service(user_id: str = "research_user") -> str:
    global _initialized
    loop = _ensure_event_loop()
    result = loop.run_until_complete(_service.initialize(user_id=user_id))
    _initialized = True
    llm_tag = "LLM已启用" if result.get("llm_enabled") else "规则模式"
    impl_tag = f" | 已关联实现: {result.get('implementation_matches', 0)}" if result.get("implementation_matches") else ""
    return f"系统已就绪 | 用户: {result['user_id']} | 已索引论文: {result['papers_indexed']}{impl_tag} | {llm_tag}"


def chat_fn(message: str, history: List[Tuple[str, str]]) -> str:
    if not _initialized:
        return "系统未初始化，请先点击“初始化系统”。"

    loop = _ensure_event_loop()
    result = loop.run_until_complete(_service.chat(message))
    answer = result.get("answer", "")
    meta_parts = []

    agents = result.get("agents_called", [])
    if agents:
        meta_parts.append("调用: " + ", ".join(a["display_name"] for a in agents))

    duration = result.get("duration_ms", 0)
    if duration:
        meta_parts.append(f"耗时: {duration:.0f}ms")

    trace_id = result.get("trace_id", "")
    if trace_id:
        meta_parts.append(f"Trace: {trace_id[:8]}")

    if meta_parts:
        answer += f"\n\n---\n*{' | '.join(meta_parts)}*"
    return answer


def search_papers_view(query: str) -> str:
    if not _initialized:
        return "系统未初始化"
    papers = _service.search_papers(query, limit=8)
    if not papers:
        return "没有找到相关论文。"

    lines = [f"### 检索结果（{len(papers)} 篇）", ""]
    for idx, paper in enumerate(papers, 1):
        authors = ", ".join(paper.get("authors", [])[:3])
        metadata = paper.get("metadata_json", {}) or {}
        lines.append(f"**[{idx}] {paper['title']}**")
        lines.append(f"- ID: `{paper['paper_id']}`")
        lines.append(f"- 年份/来源: {paper.get('year', '未知')} / {paper.get('venue', '未知')}")
        if authors:
            lines.append(f"- 作者: {authors}")
        if metadata.get("has_implementation"):
            lines.append(
                "- 本地实现: 有"
                + ("（含中文讲解）" if metadata.get("has_zh_implementation_docs") else "")
            )
        lines.append(f"- 摘要: {paper.get('abstract', '')[:180]}")
        lines.append("")
    return "\n".join(lines)


def get_library_view() -> str:
    if not _initialized:
        return "系统未初始化"
    papers = _service.get_library(limit=20)
    if not papers:
        return "你的文库还是空的。"

    lines = ["| 论文ID | 标题 | 年份 | 来源 |", "|---|---|---|---|"]
    for paper in papers:
        lines.append(
            f"| {paper['paper_id']} | {paper['title']} | {paper.get('year', '未知')} | {paper.get('venue', '未知')} |"
        )
    return "\n".join(lines)


def get_tasks_view() -> str:
    if not _initialized:
        return "系统未初始化"
    tasks = _service.get_download_tasks(limit=20)
    if not tasks:
        return "暂无下载任务。"

    lines = ["| 任务ID | 论文ID | 状态 | 创建时间 |", "|---|---|---|---|"]
    for task in tasks:
        lines.append(
            f"| {task['task_id']} | {task['paper_id']} | {task['status']} | {task['created_at'][:16]} |"
        )
    return "\n".join(lines)


def get_notes_view() -> str:
    if not _initialized:
        return "系统未初始化"
    notes = _service.get_notes(limit=20)
    if not notes:
        return "暂无阅读笔记。"

    lines = []
    for idx, note in enumerate(notes, 1):
        lines.append(f"**[{idx}] {note['title']}**")
        lines.append(f"- 类型: {note['note_type']}")
        lines.append(f"- 时间: {note['created_at'][:16]}")
        lines.append(f"- 内容: {note['content']}")
        lines.append("")
    return "\n".join(lines)


def get_profile_info() -> str:
    if not _initialized:
        return "系统未初始化"
    profile = _service.get_profile()
    if not profile:
        return "无数据"

    lines = ["### 研究画像", ""]
    prefs = profile.get("research_preferences", {})
    if prefs:
        lines.append("**长期偏好**")
        for key, value in prefs.items():
            if value:
                display = ", ".join(value) if isinstance(value, list) else str(value)
                lines.append(f"- {key}: {display}")
        lines.append("")

    lines.append(f"**互动次数**: {profile.get('total_interactions', 0)}")
    frequent = profile.get("frequent_categories", [])
    if frequent:
        lines.append("**常见操作**: " + ", ".join(f"{name}({count})" for name, count in frequent))

    paper_stats = profile.get("paper_statistics", {})
    if paper_stats:
        lines.append(f"**本地论文数**: {paper_stats.get('total_papers', 0)}")
        lines.append(f"**文库论文数**: {paper_stats.get('library_count', 0)}")
        lines.append(f"**笔记数**: {paper_stats.get('notes_count', 0)}")

    return "\n".join(lines)


def get_system_status() -> str:
    if not _initialized:
        return "系统未初始化"
    status = _service.get_system_status()
    lines = [
        "### 系统状态",
        "",
        f"- **已加载 Agent**: {status.get('agents_loaded', 0)} 个",
        f"- **短期记忆**: {status.get('short_term_messages', 0)} 条消息",
        f"- **长期互动**: {status.get('long_term_interactions', 0)} 次",
        f"- **熔断器**: {status.get('circuit_breaker', 'N/A')}",
    ]

    trace_stats = status.get("trace_stats", {})
    if trace_stats:
        lines.append(f"- **追踪记录**: {trace_stats.get('total_traces', 0)} 条")

    paper_stats = status.get("paper_stats", {})
    if paper_stats:
        lines.append(f"- **本地论文**: {paper_stats.get('total_papers', 0)} 篇")
        lines.append(f"- **文库论文**: {paper_stats.get('library_count', 0)} 篇")
        lines.append(f"- **阅读笔记**: {paper_stats.get('notes_count', 0)} 条")
        lines.append(f"- **已关联实现**: {paper_stats.get('implementation_count', 0)} 篇")

    task_stats = status.get("download_task_stats", {})
    if task_stats:
        lines.append(f"- **下载任务**: {task_stats.get('total_tasks', 0)} 个")
        lines.append(f"- **排队中**: {task_stats.get('queued', 0)} 个")

    return "\n".join(lines)


def build_ui():
    with gr.Blocks(title="Paper Assistant") as demo:
        gr.Markdown("# 论文获取与阅读助手")
        gr.Markdown("多 Agent 编排 · 本地论文库 · PDF 下载与问答 · 实现导航 · 文库管理")

        with gr.Row():
            user_id_input = gr.Textbox(label="用户ID", value="research_user", scale=3)
            init_btn = gr.Button("初始化系统", variant="primary", scale=1)
            init_status = gr.Textbox(label="状态", interactive=False, scale=4)

        init_btn.click(init_service, inputs=[user_id_input], outputs=[init_status])

        with gr.Tabs():
            with gr.Tab("对话"):
                chatbot = gr.Chatbot(height=480, show_label=False, type="messages")
                with gr.Row():
                    msg_input = gr.Textbox(
                        placeholder="输入你的需求，例如：帮我找 LoRA 相关论文；总结《Attention Is All You Need》；这篇论文的方法亮点是什么",
                        show_label=False,
                        scale=5,
                    )
                    send_btn = gr.Button("发送", variant="primary", scale=1)

                gr.Examples(
                    examples=[
                        "帮我找 RAG 相关论文",
                        "总结《Attention Is All You Need》",
                        "《Attention Is All You Need》这篇论文的方法亮点是什么？",
                        "《LoRA: Low-Rank Adaptation of Large Language Models》有本地实现吗？",
                        "《LoRA: Low-Rank Adaptation of Large Language Models》怎么复现？给我运行命令和配置类",
                        "把 LoRA 相关论文加入文库",
                        "帮我导出《BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding》的 BibTeX",
                        "帮我下载 Vision Transformer 的论文",
                    ],
                    inputs=msg_input,
                )

                def respond(message, chat_history):
                    if not message.strip():
                        return "", chat_history
                    bot_reply = chat_fn(message, [])
                    chat_history.append({"role": "user", "content": message})
                    chat_history.append({"role": "assistant", "content": bot_reply})
                    return "", chat_history

                send_btn.click(respond, [msg_input, chatbot], [msg_input, chatbot])
                msg_input.submit(respond, [msg_input, chatbot], [msg_input, chatbot])

            with gr.Tab("论文检索"):
                with gr.Row():
                    search_input = gr.Textbox(
                        placeholder="输入主题、方法、作者或论文标题",
                        show_label=False,
                        scale=4,
                    )
                    search_btn = gr.Button("检索", variant="primary", scale=1)
                search_output = gr.Markdown()
                search_btn.click(search_papers_view, inputs=[search_input], outputs=[search_output])
                search_input.submit(search_papers_view, inputs=[search_input], outputs=[search_output])

            with gr.Tab("我的文库"):
                library_output = gr.Markdown("点击刷新查看文库")
                library_btn = gr.Button("刷新文库", variant="secondary")
                library_btn.click(get_library_view, outputs=[library_output])

            with gr.Tab("下载任务"):
                tasks_output = gr.Markdown("点击刷新查看下载任务")
                tasks_btn = gr.Button("刷新任务", variant="secondary")
                tasks_btn.click(get_tasks_view, outputs=[tasks_output])

            with gr.Tab("阅读笔记"):
                notes_output = gr.Markdown("点击刷新查看阅读笔记")
                notes_btn = gr.Button("刷新笔记", variant="secondary")
                notes_btn.click(get_notes_view, outputs=[notes_output])

            with gr.Tab("研究画像"):
                profile_output = gr.Markdown("点击刷新查看研究画像")
                profile_btn = gr.Button("刷新", variant="secondary")
                profile_btn.click(get_profile_info, outputs=[profile_output])

            with gr.Tab("系统状态"):
                status_output = gr.Markdown("点击刷新查看系统状态")
                status_btn = gr.Button("刷新", variant="secondary")
                status_btn.click(get_system_status, outputs=[status_output])

    return demo


if __name__ == "__main__":
    demo = build_ui()
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)
