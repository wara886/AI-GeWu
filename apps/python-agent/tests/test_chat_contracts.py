from __future__ import annotations

import json
from pathlib import Path

import pytest

from internal.agent.agent import ReActStep, Response
from internal.handler.handler import (
    ChatRequest,
    _response_to_dict,
    _sse_event,
    _stream_compat_events,
    _stream_runtime_events,
    _stream_stage_plan,
)


CONTRACT_PATH = Path(__file__).parent / "contracts" / "chat_contract_v1.json"
CONTRACT = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))


def _model_dict(model):
    if hasattr(model, "model_dump"):
        return model.model_dump()
    return model.dict()


def _compat_data(mode: str) -> dict:
    data = {
        "mode": mode,
        "answer": "contract-answer",
        "tool_call": None,
        "search_results": [],
        "rag_diagnostics": {},
        "extracted_info": "",
    }
    if mode in {"tool", "skill", "web"}:
        data["tool_call"] = {"tool_name": "contract_tool", "success": True}
    if mode in {"rag", "web"}:
        data["search_results"] = [{"content": "contract-source", "source": "fixture"}]
    if mode == "rag":
        data["rag_diagnostics"] = {"status": "ok"}
    return data


def test_chat_request_defaults_match_frozen_contract():
    request = ChatRequest(message="contract-query")
    assert _model_dict(request) == CONTRACT["chat_request_defaults"]


def test_chat_request_rejects_an_empty_message():
    with pytest.raises(Exception):
        ChatRequest(message="")


def test_response_shape_matches_frozen_contract():
    response = Response(
        query="contract-query",
        answer="contract-answer",
        mode="tool",
        steps=[ReActStep(type="Action", content="call", tool="get_time", params={"zone": "Asia/Shanghai"})],
        tool_call={"tool_name": "get_time", "success": True},
        task={"task_id": "task-contract", "status": "completed"},
    )

    payload = _response_to_dict(response)

    assert sorted(payload) == CONTRACT["response_keys"]
    assert sorted(payload["steps"][0]) == CONTRACT["step_keys"]
    assert payload["query"] == "contract-query"
    assert payload["mode"] == "tool"
    assert payload["success"] is True


@pytest.mark.parametrize("mode", CONTRACT["supported_modes"])
def test_supported_modes_remain_serializable(mode: str):
    payload = _response_to_dict(Response(query="contract-query", answer="ok", mode=mode))
    assert payload["mode"] == mode
    assert payload["answer"] == "ok"


@pytest.mark.parametrize("mode", sorted(CONTRACT["compat_event_sequences"]))
def test_compat_event_sequences_match_frozen_contract(mode: str):
    events = _stream_compat_events(_compat_data(mode))
    assert [name for name, _payload in events] == CONTRACT["compat_event_sequences"][mode]


def test_runtime_event_sequence_matches_frozen_contract():
    events = _stream_runtime_events({
        "task": {
            "graph": {"nodes": [{"id": "contract-node"}], "edges": []},
            "events": [{"event": "step", "name": "contract step", "tool": "get_time"}],
            "replan": {"reason": "contract"},
        }
    })

    assert [name for name, _payload in events] == CONTRACT["runtime_event_sequence"]
    assert events[0][1]["nodes"] == [{"id": "contract-node"}]
    assert events[-1][1] == {"reason": "contract"}


def test_stage_sequences_match_frozen_contract():
    requests = {
        "chat": ChatRequest(message="contract-query"),
        "rag": ChatRequest(message="contract-query", use_rag=True),
        "tool": ChatRequest(message="contract-query", selected_tools=["get_time"]),
    }
    for name, request in requests.items():
        assert [item["stage"] for item in _stream_stage_plan(request)] == CONTRACT["stage_sequences"][name]


def test_sse_wire_format_preserves_event_and_json_payload():
    raw = _sse_event("stage", {"stage": "received", "message": "已收到请求"})
    lines = raw.strip().splitlines()

    assert lines[0] == "event: stage"
    assert lines[1].startswith("data: ")
    assert json.loads(lines[1][len("data: "):]) == {"stage": "received", "message": "已收到请求"}
    assert raw.endswith("\n\n")


def test_required_stream_events_are_covered_by_current_emitters():
    compat_names = {name for name, _payload in _stream_compat_events(_compat_data("chat"))}
    explicit_stream_names = {"start", "stage", "delta", "final"}

    assert set(CONTRACT["required_stream_events"]) <= compat_names | explicit_stream_names
