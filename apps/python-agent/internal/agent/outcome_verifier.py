"""Verify the final response outcome against the runtime state."""

from __future__ import annotations

from typing import Any

from internal.runtime.runtime import RuntimeState, RuntimeStatus


class ResponseOutcomeVerifier:
    _TERMINAL_STATUSES = {
        RuntimeStatus.FAILED,
        RuntimeStatus.INTERRUPTED,
        RuntimeStatus.CANCELLED,
    }

    def finalize(self, response: Any, runtime: RuntimeState, *, cancelled: bool) -> Any:
        if cancelled:
            response.interrupted = True
            response.success = False
            if not str(response.answer or "").startswith("[已取消]"):
                response.answer = "[已取消]"
            runtime.cancel()
            return response

        tool_call = response.tool_call if isinstance(response.tool_call, dict) else None
        if tool_call and not bool(tool_call.get("success", False)):
            response.success = False
            runtime.fail(str(tool_call.get("error") or "工具调用失败"))
            return response

        if runtime.status not in self._TERMINAL_STATUSES:
            runtime.complete()
        return response
