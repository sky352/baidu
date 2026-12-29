# -*- coding: utf-8 -*-
"""
SmartCS 分布式追踪系统
记录每次请求中各 Agent 的耗时、状态、输入输出大小
支持 ASCII 树形可视化
"""
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Any
from collections import deque


@dataclass
class TraceSpan:
    """追踪跨度 — 一个 Agent 的一次执行"""
    span_id: str
    agent_name: str
    start_time: float  # time.time()
    end_time: float = 0
    status: str = "running"  # running / success / error / skipped
    input_size: int = 0    # 输入字节数
    output_size: int = 0   # 输出字节数
    token_estimate: int = 0
    error: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def duration_ms(self) -> float:
        if self.end_time <= 0:
            return 0
        return round((self.end_time - self.start_time) * 1000, 1)


@dataclass
class RequestTrace:
    """一次完整请求的追踪记录"""
    trace_id: str
    user_query: str = ""
    created_at: str = ""
    spans: List[TraceSpan] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    _active_span: Optional[TraceSpan] = field(default=None, repr=False)

    @property
    def total_duration_ms(self) -> float:
        if not self.spans:
            return 0
        start = min(s.start_time for s in self.spans)
        end = max(s.end_time for s in self.spans if s.end_time > 0)
        return round((end - start) * 1000, 1) if end > start else 0

    @property
    def agent_count(self) -> int:
        return len(self.spans)

    @property
    def success_count(self) -> int:
        return sum(1 for s in self.spans if s.status == "success")

    @property
    def error_count(self) -> int:
        return sum(1 for s in self.spans if s.status == "error")

    def format_tree(self) -> str:
        """
        格式化为 ASCII 树形图

        示例输出:
        [Trace abc123] 用户: 我的订单到哪了？  (总耗时: 856ms)
        ├── IntentionAgent        120ms  ✓
        ├─┬ [Layer 1 并行]
        │ ├── OrderQueryAgent      80ms  ✓  (output: 234B)
        │ └── UserProfileAgent     90ms  ✓  (output: 128B)
        └── ComplaintAgent        200ms  ✓  (output: 512B)
        """
        lines = []
        query_display = self.user_query[:40] + "..." if len(self.user_query) > 40 else self.user_query
        lines.append(f"[Trace {self.trace_id[:8]}] {query_display}  (总耗时: {self.total_duration_ms}ms)")

        if not self.spans:
            lines.append("  （无 Agent 调用）")
            return "\n".join(lines)

        # 按开始时间分组识别并行层
        layers = self._group_into_layers()

        for i, layer in enumerate(layers):
            is_last_layer = (i == len(layers) - 1)
            prefix = "└── " if is_last_layer else "├── "
            cont_prefix = "    " if is_last_layer else "│   "

            if len(layer) == 1:
                span = layer[0]
                lines.append(f"{prefix}{self._format_span(span)}")
            else:
                # 并行层
                lines.append(f"{'└' if is_last_layer else '├'}─┬ [并行执行 ×{len(layer)}]")
                for j, span in enumerate(layer):
                    is_last_span = (j == len(layer) - 1)
                    inner_prefix = f"{cont_prefix}{'└── ' if is_last_span else '├── '}"
                    lines.append(f"{inner_prefix}{self._format_span(span)}")

        return "\n".join(lines)

    def _format_span(self, span: TraceSpan) -> str:
        """格式化单个 span"""
        status_icons = {
            "success": "✓",
            "error": "✗",
            "skipped": "⊘",
            "running": "…",
        }
        icon = status_icons.get(span.status, "?")
        parts = [f"{span.agent_name:<24} {span.duration_ms:>7.0f}ms  {icon}"]

        if span.output_size > 0:
            if span.output_size >= 1024:
                parts.append(f"({span.output_size / 1024:.1f}KB)")
            else:
                parts.append(f"({span.output_size}B)")

        if span.error:
            parts.append(f"ERR: {span.error[:30]}")

        return "  ".join(parts)

    def _group_into_layers(self) -> List[List[TraceSpan]]:
        """将 spans 按时间重叠分组为并行层"""
        if not self.spans:
            return []

        sorted_spans = sorted(self.spans, key=lambda s: s.start_time)
        layers = []
        current_layer = [sorted_spans[0]]
        layer_start = sorted_spans[0].start_time

        for span in sorted_spans[1:]:
            # 如果开始时间与当前层第一个 span 的开始时间差 < 50ms，认为是并行
            if abs(span.start_time - layer_start) < 0.05:
                current_layer.append(span)
            else:
                layers.append(current_layer)
                current_layer = [span]
                layer_start = span.start_time

        layers.append(current_layer)
        return layers

    def to_dict(self) -> Dict[str, Any]:
        """序列化为字典"""
        return {
            "trace_id": self.trace_id,
            "user_query": self.user_query,
            "created_at": self.created_at,
            "total_duration_ms": self.total_duration_ms,
            "agent_count": self.agent_count,
            "success_count": self.success_count,
            "error_count": self.error_count,
            "spans": [
                {
                    "agent_name": s.agent_name,
                    "duration_ms": s.duration_ms,
                    "status": s.status,
                    "input_size": s.input_size,
                    "output_size": s.output_size,
                    "error": s.error,
                }
                for s in self.spans
            ],
        }


class Tracer:
    """
    追踪管理器
    管理所有请求的追踪记录，提供 span 的创建/结束接口
    """

    def __init__(self, max_traces: int = 100, enabled: bool = True):
        self.enabled = enabled
        self._max_traces = max_traces
        self._traces: deque = deque(maxlen=max_traces)
        self._active_trace: Optional[RequestTrace] = None

    def start_trace(self, user_query: str = "", request_id: str = None) -> RequestTrace:
        """开始一个新的请求追踪"""
        trace = RequestTrace(
            trace_id=request_id or uuid.uuid4().hex[:12],
            user_query=user_query,
            created_at=datetime.now().isoformat(),
        )
        self._active_trace = trace
        self._traces.append(trace)
        return trace

    def end_trace(self, trace: RequestTrace = None):
        """结束请求追踪"""
        if trace is None:
            trace = self._active_trace
        if trace and self._active_trace == trace:
            self._active_trace = None

    def start_span(self, agent_name: str, input_size: int = 0) -> TraceSpan:
        """开始一个 Agent 执行 span"""
        if not self.enabled or not self._active_trace:
            return TraceSpan(span_id="", agent_name=agent_name, start_time=time.time())

        span = TraceSpan(
            span_id=uuid.uuid4().hex[:8],
            agent_name=agent_name,
            start_time=time.time(),
            input_size=input_size,
        )
        self._active_trace.spans.append(span)
        return span

    def end_span(
        self,
        span: TraceSpan,
        status: str = "success",
        output_size: int = 0,
        token_estimate: int = 0,
        error: str = "",
    ):
        """结束一个 span"""
        span.end_time = time.time()
        span.status = status
        span.output_size = output_size
        span.token_estimate = token_estimate
        span.error = error

    def get_active_trace(self) -> Optional[RequestTrace]:
        """获取当前活跃的追踪"""
        return self._active_trace

    def get_recent_traces(self, limit: int = 10) -> List[RequestTrace]:
        """获取最近的追踪记录"""
        traces = list(self._traces)
        return traces[-limit:]

    def get_trace(self, trace_id: str) -> Optional[RequestTrace]:
        """根据 ID 获取追踪记录"""
        for trace in self._traces:
            if trace.trace_id == trace_id:
                return trace
        return None

    def get_statistics(self) -> Dict[str, Any]:
        """全局统计"""
        traces = list(self._traces)
        if not traces:
            return {"total_traces": 0}

        durations = [t.total_duration_ms for t in traces if t.total_duration_ms > 0]
        all_spans = [s for t in traces for s in t.spans]

        agent_stats = {}
        for span in all_spans:
            name = span.agent_name
            if name not in agent_stats:
                agent_stats[name] = {"calls": 0, "errors": 0, "total_ms": 0}
            agent_stats[name]["calls"] += 1
            if span.status == "error":
                agent_stats[name]["errors"] += 1
            agent_stats[name]["total_ms"] += span.duration_ms

        for name, stats in agent_stats.items():
            stats["avg_ms"] = round(stats["total_ms"] / stats["calls"], 1) if stats["calls"] > 0 else 0

        return {
            "total_traces": len(traces),
            "avg_duration_ms": round(sum(durations) / len(durations), 1) if durations else 0,
            "max_duration_ms": max(durations) if durations else 0,
            "agent_stats": agent_stats,
        }
