from types import SimpleNamespace
import inspect

import pytest

from internal.quality import FeedbackValidationError, QualityFeedbackService
from internal.handler.handler import FeedbackRequest, setup_routes


def service():
    return QualityFeedbackService(SimpleNamespace(_pg=None))


def payload(**overrides):
    value = {
        "rating": "down", "reason": "answer_incorrect", "message_id": "msg-1",
        "session_id": "session-1", "comment": "答案引用了 " + "sk-" + ("x" * 24),
        "signals": {"evidence_in_context": True, "attachment_text": "must-not-store"},
    }
    value.update(overrides)
    return value


def test_feedback_is_redacted_minimal_and_diagnosis_is_explainable():
    item = service().create_feedback("alice", payload())
    assert "x" * 16 not in item["comment"]
    assert "attachment_text" not in item["signals"]
    assert item["diagnosis"]["candidate"] == "model_generation"
    assert item["diagnosis"]["explanation"]


def test_downvote_requires_taxonomy_reason():
    with pytest.raises(FeedbackValidationError):
        service().create_feedback("alice", payload(reason="made-up"))


def test_owner_isolation_and_tombstone_deletion():
    repo = service()
    item = repo.create_feedback("alice", payload())
    assert len(repo.list_feedback("alice")) == 1
    assert repo.list_feedback("bob") == []
    assert repo.delete_feedback("bob", item["feedback_id"]) is False
    assert repo.delete_feedback("alice", item["feedback_id"]) is True
    assert repo.list_feedback("alice") == []
    assert item["feedback_id"] in repo._events  # immutable event retained


def test_only_reviewed_cases_enter_export_and_duplicates_are_reused():
    repo = service()
    feedback = repo.create_feedback("alice", payload())
    case = repo.create_case("alice", feedback["feedback_id"])
    assert repo.create_case("alice", feedback["feedback_id"])["case_id"] == case["case_id"]
    assert repo.export_reviewed("alice")["cases"] == []

    reviewed = repo.review_case("alice", case["case_id"], {
        "review_status": "reviewed", "root_cause": "model_generation",
        "baseline_version": "v1", "candidate_version": "v2", "regression_status": "passed",
    })
    assert reviewed["review_status"] == "reviewed"
    package = repo.export_reviewed("alice")
    assert package["reviewed_only"] is True
    assert package["cases"][0]["root_cause"] == "model_generation"
    assert package["cases"][0]["regression_status"] == "passed"


def test_ranking_diagnosis_uses_candidate_and_top10_signals():
    item = service().create_feedback("alice", payload(
        reason="retrieval_irrelevant",
        signals={"correct_in_candidates": True, "correct_in_top10": False},
    ))
    assert item["diagnosis"]["candidate"] == "fusion_ranking"


def test_context_routing_diagnosis_detects_requested_but_unexecuted_rag():
    item = service().create_feedback("alice", payload(
        signals={
            "rag_requested": True,
            "rag_executed": False,
            "attachment_context_count": 1,
            "context_fusion_expected": True,
            "context_fusion_executed": False,
        },
    ))

    assert item["diagnosis"]["candidate"] == "context_routing"


def test_feedback_api_contract_has_owner_scoped_create_list_delete_and_review():
    request = FeedbackRequest(rating="down", reason="missing_citation", message_id="msg-1")
    assert request.message_id == "msg-1"
    source = inspect.getsource(setup_routes)
    assert '@app.post("/api/feedback", status_code=201)' in source
    assert '@app.get("/api/feedback")' in source
    assert '@app.delete("/api/feedback/{feedback_id}")' in source
    assert '@app.patch("/api/quality/cases/{case_id}")' in source
    assert "owner = _user_id_from_auth(authorization, user_id)" in source


def test_feedback_component_submits_server_route_signals():
    component = inspect.getsource(setup_routes)
    assert "_finalize_chat_payload" in component

    from pathlib import Path
    frontend = Path(__file__).parents[1] / "frontend" / "vue-tools" / "src" / "components" / "MessageBubble.ce.vue"
    source = frontend.read_text(encoding="utf-8")
    assert "feedbackSignals" in source
    assert "signals," in source
