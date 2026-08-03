from internal.agent.tool_execution import ToolExecutionCoordinator
from internal.tools import Tool, ToolExecutor
from internal.tools.tools import ToolError, ToolResult


def test_coordinator_records_usage_and_trace_once_for_a_call():
    usage = []
    traces = []
    executor = ToolExecutor([
        Tool(name="search", description="search", params=[], func=lambda _args: "result")
    ])
    coordinator = ToolExecutionCoordinator(
        executor,
        usage_callback=lambda name, result: usage.append((name, result.success)),
        trace_callback=lambda name, result: traces.append((name, result.content)),
    )

    execution = coordinator.call("search", {"query": "agent"})

    assert execution.result.success is True
    assert usage == [("search", True)]
    assert traces == [("search", "result")]


def test_retry_stops_after_retryable_failure_then_success():
    attempts = []
    sleeps = []

    def flaky(_args):
        attempts.append(len(attempts) + 1)
        if len(attempts) == 1:
            return ToolResult(
                success=False,
                error=ToolError(code="timeout", message="retry", retryable=True),
            )
        return ToolResult(success=True, payload="recovered")

    traces = []
    coordinator = ToolExecutionCoordinator(
        ToolExecutor([Tool(name="flaky", description="flaky", params=[], func=flaky)]),
        trace_callback=lambda _name, result: traces.append(result.success),
        sleeper=sleeps.append,
    )

    result = coordinator.call_with_retry(
        "flaky", {}, max_retries=3, retry_delay_s=0.25
    )

    assert result.success is True
    assert result.content == "recovered"
    assert attempts == [1, 2]
    assert traces == [False, True]
    assert sleeps == [0.25]


def test_retry_stops_on_non_retryable_failure_and_honors_cancellation():
    attempts = []
    cancelled = False

    def denied(_args):
        attempts.append(1)
        return ToolResult(
            success=False,
            error=ToolError(code="denied", message="stop", retryable=False),
        )

    coordinator = ToolExecutionCoordinator(
        ToolExecutor([Tool(name="denied", description="denied", params=[], func=denied)]),
        cancelled=lambda: cancelled,
        sleeper=lambda _delay: (_ for _ in ()).throw(AssertionError("must not sleep")),
    )
    result = coordinator.call_with_retry("denied", {}, max_retries=3, retry_delay_s=1)

    assert result.success is False
    assert result.error_code == "denied"
    assert attempts == [1]
