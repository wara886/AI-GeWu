"""Tool call coordination independent from Agent routing and response text."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional

from internal.tools import CallResult, ToolExecutor
from internal.tools.tools import ToolResult


ResultCallback = Callable[[str, CallResult], None]


@dataclass(frozen=True)
class ToolExecution:
    structured: ToolResult
    result: CallResult


class ToolExecutionCoordinator:
    def __init__(
        self,
        executor: ToolExecutor,
        *,
        usage_callback: Optional[ResultCallback] = None,
        trace_callback: Optional[ResultCallback] = None,
        cancelled: Optional[Callable[[], bool]] = None,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        self.executor = executor
        self.usage_callback = usage_callback
        self.trace_callback = trace_callback
        self.cancelled = cancelled or (lambda: False)
        self.sleeper = sleeper

    def call(
        self,
        tool_name: str,
        params: Dict[str, Any],
        *,
        record_usage: bool = True,
        record_trace: bool = True,
    ) -> ToolExecution:
        structured = self.executor.call_structured(tool_name, params)
        result = structured.to_call_result()
        if record_usage and self.usage_callback is not None:
            self.usage_callback(tool_name, result)
        if record_trace and self.trace_callback is not None:
            self.trace_callback(tool_name, result)
        return ToolExecution(structured=structured, result=result)

    def call_with_retry(
        self,
        tool_name: str,
        params: Dict[str, Any],
        *,
        max_retries: int,
        retry_delay_s: float,
        record_usage: bool = False,
    ) -> Optional[CallResult]:
        last: Optional[CallResult] = None
        for _attempt in range(max(1, int(max_retries or 1))):
            if self.cancelled() and last is not None:
                return last
            execution = self.call(
                tool_name,
                params,
                record_usage=record_usage,
                record_trace=True,
            )
            last = execution.result
            if last.success or self.cancelled() or not last.retryable:
                return last
            self.sleeper(max(0.0, float(retry_delay_s or 0.0)))
        return last
