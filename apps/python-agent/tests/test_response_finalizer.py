from types import SimpleNamespace

from internal.agent.response_finalizer import (
    ResponseFinalizationContext,
    ResponseMetadataFinalizer,
)


def response(mode="chat"):
    return SimpleNamespace(
        mode=mode,
        search_results=[],
        rag_diagnostics={},
        usage={},
        skill_traces=[],
    )


def test_finalizer_preserves_counts_summary_skills_and_usage_contract():
    summary = SimpleNamespace(
        text="compact summary",
        version=3,
        compression_count=2,
        last_trigger_reason="token_budget",
        last_compressed_messages=6,
        last_tokens_before=400,
        last_tokens_after=120,
    )
    result = ResponseMetadataFinalizer(lambda messages: len(messages[0]["content"])).finalize(
        response(),
        ResponseFinalizationContext(
            short_term_count=4,
            long_term_count=7,
            preferences={"language": "zh"},
            conversation_summary=summary,
            conversation_compressed=True,
            skill_traces=[{"skill_id": "paper"}],
            current_usage={"input_tokens": 10, "estimated_cost": 0.1},
        ),
    )

    assert result.short_term_count == 4
    assert result.long_term_count == 7
    assert result.preferences == {"language": "zh"}
    assert result.conversation_summary == "compact summary"
    assert result.conversation_compressed is True
    assert result.skill_traces == [{"skill_id": "paper"}]
    assert result.usage["input_tokens"] == 10
    assert result.usage["summary_tokens"] == len("compact summary")
    assert result.usage["summary_version"] == 3
    assert result.usage["compression_count"] == 2
    assert result.usage["compression_trigger_reason"] == "token_budget"
    assert result.usage["compressed_message_count"] == 6


def test_finalizer_adds_learning_evidence_and_merges_new_diagnostic_usage_only():
    result = response("learning_plan")
    result.rag_diagnostics = {
        "usage_components": {
            "rewrite": {"estimated_cost": 0.02},
            "existing": {"estimated_cost": 99},
        }
    }
    finalized = ResponseMetadataFinalizer(lambda _messages: 0).finalize(
        result,
        ResponseFinalizationContext(
            short_term_count=1,
            long_term_count=0,
            preferences={},
            conversation_summary=SimpleNamespace(text="", version=0, compression_count=0),
            conversation_compressed=False,
            learning_plan_sources=[{"content": "source"}],
            learning_plan_diagnostics={
                "usage_components": {
                    "rewrite": {"estimated_cost": 0.02},
                    "existing": {"estimated_cost": 99},
                }
            },
            current_usage={
                "estimated_cost": 0.1,
                "components": {"existing": {"estimated_cost": 0.03}},
            },
        ),
    )

    assert finalized.search_results == [{"content": "source"}]
    assert finalized.rag_diagnostics["answer_source"] == "knowledge_base"
    assert finalized.rag_diagnostics["result_count"] == 1
    assert finalized.usage["components"]["existing"]["estimated_cost"] == 0.03
    assert finalized.usage["components"]["rewrite"]["estimated_cost"] == 0.02
    assert finalized.usage["estimated_cost"] == 0.12
