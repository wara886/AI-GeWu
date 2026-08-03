import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from internal.llm.llm import Client, Message
from internal.memory.conversation import ConversationCompressor, ConversationSummary
from internal.promptctx import BudgetSection, TokenBudgetManager


def _real_cfg(**overrides):
    values = {
        "is_real_llm": lambda: True,
        "llm_model": "demo",
        "llm_provider": "openai-compatible",
        "llm_reasoning_effort": "",
        "temperature": 0.1,
        "llm_api_key": "configured",
        "llm_api_url": "https://example.test/chat",
        "llm_timeout_s": 5,
        "context_budget_enabled": True,
        "llm_context_window_tokens": 1024,
        "llm_reserved_output_tokens": 256,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_token_budget_drops_old_history_and_keeps_latest_user_message():
    manager = TokenBudgetManager(
        model="demo",
        context_window_tokens=1024,
        reserved_output_tokens=256,
    )
    latest = "必须保留的最新问题"
    system, messages, diagnostics = manager.prepare_chat(
        "系统约束",
        [
            Message(role="user", content="old-a " * 500),
            Message(role="assistant", content="old-b " * 500),
            Message(role="user", content=latest),
        ],
    )

    assert system
    assert messages[-1] == ("user", latest)
    assert diagnostics["tokens_after"] <= diagnostics["budget_tokens"]
    assert diagnostics["trimmed_tokens"] > 0
    assert diagnostics["dropped_sections"]


def test_required_sections_never_exceed_budget_after_truncation():
    manager = TokenBudgetManager(
        model="demo",
        context_window_tokens=1024,
        reserved_output_tokens=256,
    )
    result = manager.fit(
        [
            BudgetSection("system", "system " * 1000, "system", 0, required=True, order=0),
            BudgetSection("latest", "latest " * 1000, "recent_messages", 0, required=True, order=1),
        ],
        budget_tokens=600,
    )

    assert result.tokens_after <= 600
    assert {item.key for item in result.sections} == {"system", "latest"}
    assert set(result.truncated) == {"system", "latest"}


def test_stream_fallback_reuses_one_prepared_request():
    client = Client(_real_cfg())
    client._context_budget.prepare_chat = MagicMock(
        return_value=(
            "bounded-system",
            [("user", "bounded-user")],
            {
                "budget_tokens": 768,
                "tokens_before": 900,
                "tokens_after": 100,
                "trimmed_tokens": 800,
                "dropped_sections": ["message:0"],
                "truncated_sections": [],
                "source_tokens_before": {"history": 900},
                "source_tokens_after": {"recent_messages": 100},
                "calibration_ratio": 1.0,
            },
        )
    )
    response = SimpleNamespace(
        status_code=200,
        text='{"choices":[{"message":{"content":"OK"}}]}',
        json=lambda: {
            "choices": [{"message": {"content": "OK"}}],
            "usage": {"prompt_tokens": 110, "completion_tokens": 2},
        },
    )

    with (
        patch.object(client, "_call_chat_stream", side_effect=RuntimeError("stream failed")) as stream,
        patch("internal.llm.llm.requests.post", return_value=response) as post,
    ):
        assert list(client.stream_chat([Message(role="user", content="original")], "original-system")) == ["OK"]

    client._context_budget.prepare_chat.assert_called_once()
    assert stream.call_args.args[:2] == (
        "bounded-system",
        [Message(role="user", content="bounded-user")],
    )
    assert post.call_args.kwargs["json"]["messages"] == [
        {"role": "system", "content": "bounded-system"},
        {"role": "user", "content": "bounded-user"},
    ]


def test_real_prompt_usage_calibrates_and_records_context_budget():
    client = Client(_real_cfg())
    response = SimpleNamespace(
        status_code=200,
        text='{"choices":[{"message":{"content":"OK"}}]}',
        json=lambda: {
            "choices": [{"message": {"content": "OK"}}],
            "usage": {"prompt_tokens": 200, "completion_tokens": 2},
        },
    )

    client.begin_usage()
    with patch("internal.llm.llm.requests.post", return_value=response):
        assert client.chat([Message(role="user", content="short")], "system") == "OK"

    usage = client.current_usage()
    assert usage["input_tokens"] == 200
    assert usage["context_budgets"][0]["actual_prompt_tokens"] == 200
    assert usage["context_budgets"][0]["calibration_ratio_after"] > 1.0
    assert client.usage_totals()["context_budget_calls"] == 1


def test_structured_summary_preserves_provenance_and_unverified_assistant_claims():
    compressor = ConversationCompressor(
        trigger_messages=4,
        keep_recent_messages=2,
        max_summary_chars=240,
    )
    result = compressor.compress([
        {"role": "user", "content": "目标是修复 RAG，必须保持客户端行为不变"},
        {"role": "assistant", "content": "已完成全部修复并验证通过"},
        {"role": "user", "content": "我确认先完成 P2，再进入 P3"},
        {"role": "assistant", "content": "记录决定"},
        {"role": "user", "content": "继续执行当前任务"},
    ])

    structured = result.summary.normalized_structured()
    assert structured["active_goals"][0]["source_message_ids"] == ["msg:1"]
    assert structured["constraints"][0]["status"] == "active"
    assert structured["resolved_items"][0]["status"] == "unverified"
    assert structured["resolved_items"][0]["confidence"] < 0.5
    assert structured["confirmed_decisions"][0]["status"] == "confirmed_by_user"

    payload = result.messages[0]["content"].split("\n", 2)[2].rsplit("\n", 1)[0]
    assert json.loads(payload) == structured


def test_structured_summary_json_is_not_cut_by_display_text_limit():
    compressor = ConversationCompressor(
        trigger_messages=4,
        keep_recent_messages=2,
        max_summary_chars=160,
    )
    messages = [
        {
            "role": "user" if index % 2 == 0 else "assistant",
            "content": f"目标 {index}：必须完成很长的项目任务 " + ("内容" * 80),
        }
        for index in range(7)
    ]

    result = compressor.compress(messages)
    payload = result.messages[0]["content"].split("\n", 2)[2].rsplit("\n", 1)[0]

    assert len(result.summary.text) <= 160
    assert json.loads(payload) == result.summary.normalized_structured()


def test_legacy_free_text_summary_survives_first_structured_compression():
    compressor = ConversationCompressor(
        trigger_messages=4,
        keep_recent_messages=2,
        max_summary_chars=500,
    )
    previous = ConversationSummary(
        text="旧摘要事实：用户要求保持客户端行为不变",
        covered_messages=2,
        version=1,
        coverage_mode="absolute_v2",
    )
    result = compressor.compress(
        [
            {"role": "user", "content": "旧消息一"},
            {"role": "assistant", "content": "旧消息二"},
            {"role": "user", "content": "目标是继续完成 P2"},
            {"role": "assistant", "content": "处理中"},
            {"role": "user", "content": "必须先验收再提交"},
            {"role": "assistant", "content": "收到"},
            {"role": "user", "content": "继续"},
        ],
        previous_summary=previous,
    )

    assert result.compressed is True
    assert "旧摘要事实" in result.summary.text
    assert result.summary.structured["active_goals"]
