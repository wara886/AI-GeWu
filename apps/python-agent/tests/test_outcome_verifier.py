from types import SimpleNamespace

from internal.agent.outcome_verifier import ResponseOutcomeVerifier
from internal.runtime.runtime import RuntimeState, RuntimeStatus


def response(*, answer="answer", tool_call=None):
    return SimpleNamespace(
        answer=answer,
        tool_call=tool_call,
        interrupted=False,
        success=True,
    )


def runtime():
    state = RuntimeState(task_id="task-1", query="query")
    state.start("tool")
    return state


def test_cancelled_request_overrides_partial_answer_and_cancels_runtime():
    state = runtime()

    result = ResponseOutcomeVerifier().finalize(response(answer="partial"), state, cancelled=True)

    assert result.answer == "[已取消]"
    assert result.interrupted is True
    assert result.success is False
    assert state.status == RuntimeStatus.CANCELLED


def test_cancelled_request_preserves_existing_cancel_message():
    state = runtime()

    result = ResponseOutcomeVerifier().finalize(
        response(answer="[已取消] 请求在执行阶段被取消"),
        state,
        cancelled=True,
    )

    assert result.answer == "[已取消] 请求在执行阶段被取消"


def test_failed_tool_marks_response_and_runtime_failed():
    state = runtime()

    result = ResponseOutcomeVerifier().finalize(
        response(tool_call={"success": False, "error": "tool unavailable"}),
        state,
        cancelled=False,
    )

    assert result.success is False
    assert state.status == RuntimeStatus.FAILED
    assert state.error == "tool unavailable"


def test_successful_response_completes_runtime():
    state = runtime()

    result = ResponseOutcomeVerifier().finalize(response(), state, cancelled=False)

    assert result.success is True
    assert state.status == RuntimeStatus.COMPLETED


def test_existing_terminal_runtime_is_not_rewritten():
    state = runtime()
    state.fail("upstream failed")
    event_count = len(state.events)

    ResponseOutcomeVerifier().finalize(response(), state, cancelled=False)

    assert state.status == RuntimeStatus.FAILED
    assert state.error == "upstream failed"
    assert len(state.events) == event_count
