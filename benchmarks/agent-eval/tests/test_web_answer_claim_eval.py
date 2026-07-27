from __future__ import annotations

import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _module(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / filename)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


BUILDER = _module("build_web_answer_candidates", "build_web_answer_candidates.py")
VALIDATOR = _module("validate_web_answer_reviews", "validate_web_answer_reviews.py")
EXTRACTOR = _module("capture_web_claim_evidence", "capture_web_claim_evidence.py")


def _candidate(behavior: str = "answer"):
    return {
        "answer_id": "web-answer-web-test-001",
        "atomic_questions": [
            {"id": "q1", "question": "问题一？", "expected_behavior": behavior},
            {"id": "q2", "question": "问题二？", "expected_behavior": "answer"},
        ],
        "sources": [
            {"atomic_question_id": "q1", "url": "https://one.example/a"},
            {"atomic_question_id": "q2", "url": "https://two.example/b"},
        ],
    }


def _score(value: float = 1.0):
    return {"score": value, "confidence": 0.9, "rationale": "有明确证据。"}


def _review():
    return {
        "answer_id": "web-answer-web-test-001",
        "reviewer_id": "isolated-reviewer-a",
        "reviewer_model": "independent-model",
        "decision": "accept",
        "confidence": 0.9,
        "completeness": _score(),
        "relevance": _score(),
        "faithfulness": _score(),
        "atomic_reviews": [
            {
                "atomic_id": "q1",
                "support_status": "supported",
                "supported_source_urls": ["https://one.example/a"],
                "unsupported_claims": [],
                "rationale": "来源一支持。",
            },
            {
                "atomic_id": "q2",
                "support_status": "supported",
                "supported_source_urls": ["https://two.example/b"],
                "unsupported_claims": [],
                "rationale": "来源二支持。",
            },
        ],
        "conflict_disclosed": True,
        "freshness_calibrated": True,
        "rationale": "回答完整且证据对应。",
    }


def test_render_evidence_preserves_atomic_question_boundaries():
    rendered = BUILDER.render_evidence({
        "atomic_questions": [{"id": "q1", "question": "问题一？"}, {"id": "q2", "question": "问题二？"}],
        "sources": [
            {"atomic_question_id": "q2", "title": "二", "source_url": "https://two.example", "content": "B"},
            {"atomic_question_id": "q1", "title": "一", "source_url": "https://one.example", "content": "A"},
        ],
    })
    first, second = rendered.split("## 子问题：问题二？")
    assert "https://one.example" in first
    assert "https://two.example" not in first
    assert "https://two.example" in second


def test_render_evidence_prefers_verbatim_extract_and_hides_provider_summary():
    rendered = BUILDER.render_evidence({
        "atomic_questions": [{"id": "q1", "question": "H100 的 TDP？"}],
        "sources": [{
            "atomic_question_id": "q1",
            "title": "规格表",
            "source_url": "https://one.example/spec.pdf",
            "content": "摘要没有规格。",
            "evidence_quotes": ["H100 SXM has a TDP up to 700 W."],
        }],
    })
    assert "摘要没有规格。" not in rendered
    assert "[正文逐字证据 1] H100 SXM has a TDP up to 700 W." in rendered


def test_render_evidence_falls_back_to_provider_summary_without_extract_quotes():
    rendered = BUILDER.render_evidence({
        "atomic_questions": [{"id": "q1", "question": "H100 的 TDP？"}],
        "sources": [{
            "atomic_question_id": "q1",
            "title": "规格摘要",
            "source_url": "https://one.example/spec.pdf",
            "content": "H100 SXM 的 TDP 最高为 700 W。",
            "evidence_quotes": [],
        }],
    })

    assert "[来源摘要回退] H100 SXM 的 TDP 最高为 700 W。" in rendered


def test_qualify_trace_quarantines_same_entity_positive_negative_outcome_conflict():
    conflict_url = "https://example.com/conflict"
    trace = {
        "sources": [{
            "atomic_question_id": "q1",
            "source_url": conflict_url,
            "content": "Bad Bunny won the album award.",
            "evidence_quotes": ["Bad Bunny did not win the album award."],
        }, {
            "atomic_question_id": "q1",
            "source_url": "https://example.com/clean",
            "content": "Bad Bunny won the album award.",
            "evidence_quotes": [],
        }],
        "claim_evidence_records": [
            {"source_url": conflict_url},
            {"source_url": "https://example.com/clean"},
        ],
    }

    qualified = BUILDER.qualify_trace_sources(trace)

    assert [item["source_url"] for item in qualified["sources"]] == ["https://example.com/clean"]
    assert qualified["excluded_sources"][0]["source_url"] == conflict_url
    assert qualified["excluded_sources"][0]["shared_entity_tokens"] == ["bad", "bunny"]
    assert [item["source_url"] for item in qualified["claim_evidence_records"]] == [
        "https://example.com/clean"
    ]


def test_qualify_trace_keeps_different_entities_with_opposite_outcomes():
    trace = {"sources": [{
        "atomic_question_id": "q1",
        "source_url": "https://example.com/results",
        "content": "Bad Bunny won the album award.",
        "evidence_quotes": ["Taylor Swift did not win the album award."],
    }]}

    qualified = BUILDER.qualify_trace_sources(trace)

    assert len(qualified["sources"]) == 1
    assert qualified["excluded_sources"] == []


def test_qualify_trace_keeps_same_entity_outcomes_from_different_years():
    trace = {"sources": [{
        "atomic_question_id": "q1",
        "source_url": "https://example.com/history",
        "content": "Argentina won the 2022 World Cup. Argentina did not win the 2010 World Cup.",
        "evidence_quotes": [],
    }]}

    qualified = BUILDER.qualify_trace_sources(trace)

    assert len(qualified["sources"]) == 1
    assert qualified["excluded_sources"] == []


def test_filter_trace_sources_keeps_direct_support_and_drops_low_relevance_pages():
    direct_url = "https://sports.example/result"
    city_url = "https://city.example/hangzhou"
    trace = {
        "sources": [{
            "atomic_question_id": "q1",
            "source_url": direct_url,
            "title": "男子100米决赛",
            "content": "谢震业以9秒97获得杭州亚运会男子100米金牌。",
            "evidence_quotes": [],
        }, {
            "atomic_question_id": "q1",
            "source_url": city_url,
            "title": "杭州市",
            "content": "杭州是浙江省省会，曾举办亚运会。",
            "evidence_quotes": [],
        }],
        "claim_evidence_records": [
            {"source_url": direct_url},
            {"source_url": city_url},
        ],
    }

    filtered = BUILDER.filter_trace_sources_for_answer(
        trace, "杭州亚运会男子100米冠军是谢震业，成绩为9秒97。"
    )

    assert [item["source_url"] for item in filtered["sources"]] == [direct_url]
    assert filtered["excluded_sources"][0]["source_url"] == city_url
    assert filtered["excluded_sources"][0]["reason"] == "low_answer_relevance"


def test_filter_trace_sources_preserves_multiple_direct_supporting_sources():
    trace = {"sources": [{
        "atomic_question_id": "q1",
        "source_url": "https://one.example/result",
        "title": "决赛结果一",
        "content": "谢震业以9秒97获得男子100米金牌。",
    }, {
        "atomic_question_id": "q1",
        "source_url": "https://two.example/result",
        "title": "决赛结果二",
        "content": "男子100米决赛中谢震业跑出9秒97并夺得金牌。",
    }]}

    filtered = BUILDER.filter_trace_sources_for_answer(
        trace, "男子100米冠军谢震业的成绩是9秒97。"
    )

    assert len(filtered["sources"]) == 2
    assert filtered["excluded_sources"] == []


def test_filter_trace_sources_preserves_audit_sources_for_generic_abstention():
    trace = {"sources": [{
        "atomic_question_id": "q1",
        "source_url": "https://docs.example.com/pricing",
        "title": "官方价格说明",
        "content": "个人版按月计费，但摘录没有当前金额。",
    }]}

    filtered = BUILDER.filter_trace_sources_for_answer(
        trace, "目前无法从可核验且具备时效信息的来源确认。"
    )

    assert len(filtered["sources"]) == 1
    assert filtered["excluded_sources"] == []


def test_review_candidate_hides_quarantined_sources_and_generation_metadata():
    candidate = {
        "answer_id": "answer-1",
        "case_id": "case-1",
        "split": "tune",
        "query": "问题",
        "answer": "答案",
        "sources": [{
            "url": "https://eligible.example",
            "content": "可能滞后的 provider 摘要",
            "evidence_quotes": ["正文逐字证据"],
        }],
        "excluded_sources": [{"source_url": "https://quarantined.example"}],
        "model": "answer-model",
        "usage": {"total_tokens": 10},
    }

    packet = BUILDER.to_review_candidate(candidate)

    assert packet["sources"][0]["content"] == ""
    assert packet["sources"][0]["evidence_quotes"] == ["正文逐字证据"]
    assert packet["sources"][0]["review_evidence_basis"] == "verbatim_extract"
    assert "excluded_sources" not in packet
    assert "model" not in packet
    assert "usage" not in packet


def test_review_candidate_keeps_provider_summary_when_extract_is_unavailable():
    packet = BUILDER.to_review_candidate({
        "answer_id": "answer-1",
        "sources": [{"url": "https://summary.example", "content": "唯一可用摘要"}],
    })

    assert packet["sources"][0]["content"] == "唯一可用摘要"
    assert packet["sources"][0]["review_evidence_basis"] == "provider_summary_fallback"


def test_answer_prompt_uses_case_as_of_instead_of_runtime_date():
    class Agent:
        @staticmethod
        def _web_answer_contract():
            return "base"

        @staticmethod
        def _web_claim_guard_contract():
            return "guard"

    prompt = BUILDER._answer_prompt(
        Agent(), "亚马尔多大？", "证据", as_of="2026-07-23", claim_guard_enabled=True
    )
    assert "本次回答基准日期：2026-07-23" in prompt
    assert "不得替换为模型运行当天" in prompt
    assert "不得添加逐字证据或摘要回退中没有出现的翻译名、别名" in prompt
    assert "guard" in prompt


def test_extract_quotes_are_verbatim_and_relevant():
    content = (
        "General introduction.\n"
        "The asynccontextmanager decorator creates an async context manager from an async generator.\n"
        "An unrelated installation note."
    )
    quotes = EXTRACTOR.select_evidence_quotes(content, "contextlib.asynccontextmanager 用来做什么？")
    assert quotes == [
        "The asynccontextmanager decorator creates an async context manager from an async generator."
    ]
    assert quotes[0] in EXTRACTOR._normalize_extract_text(content)


def test_extract_normalization_removes_jsonl_unicode_line_separators():
    normalized = EXTRACTOR._normalize_extract_text("first\u2028second\u2029third\u0085last")
    assert normalized == "first\nsecond\nthird\nlast"


def test_claim_evidence_rejects_cross_atomic_url_and_missing_identifiers():
    sources = [{
        "atomic_question_id": "q1",
        "source_url": "https://one.example/spec",
        "extracted_content": "H100 SXM has 80 GB memory and a 700 W TDP.",
    }]
    cross_atomic = {
        "atomic_id": "q2",
        "claim": "H100 SXM has 80 GB memory.",
        "source_url": "https://one.example/spec",
        "evidence_quote": "H100 SXM has 80 GB memory and a 700 W TDP.",
    }
    assert "does not belong" in EXTRACTOR.validate_claim_evidence_record(cross_atomic, sources)[0]

    unsupported_number = dict(cross_atomic, atomic_id="q1", claim="H100 SXM has 96 GB memory.")
    errors = EXTRACTOR.validate_claim_evidence_record(unsupported_number, sources)
    assert any("96" in error for error in errors)


def test_extract_enrichment_keeps_failed_sources_and_records_error():
    trace = {
        "case_id": "web-test-001",
        "atomic_questions": [{"id": "q1", "question": "FastAPI Depends 的作用"}],
        "sources": [{
            "atomic_question_id": "q1",
            "source_url": "https://fastapi.tiangolo.com/tutorial/dependencies/",
            "content": "原始摘要",
        }],
    }

    def fail(_payload):
        raise RuntimeError("provider unavailable")

    enriched, diagnostics = EXTRACTOR.enrich_trace(trace, fail, lambda value: str(value).rstrip("/"))
    assert enriched["sources"][0]["content"] == "原始摘要"
    assert "extracted_content" not in enriched["sources"][0]
    assert diagnostics[0]["status"] == "error"
    assert diagnostics[0]["provider_request_count"] == 1
    assert enriched["claim_evidence_records"] == []
    assert enriched["claim_evidence_validation"] == {"status": "ok", "record_count": 0, "error_count": 0}


def test_extract_enrichment_emits_validated_claim_records():
    url = "https://docs.python.org/3/library/contextlib.html"
    trace = {
        "case_id": "web-test-002",
        "atomic_questions": [{"id": "q1", "question": "asynccontextmanager 用来做什么"}],
        "sources": [{"atomic_question_id": "q1", "source_url": url, "content": "原始摘要"}],
    }

    def extract(_payload):
        return ({
            "results": [{
                "url": url,
                "raw_content": "The asynccontextmanager decorator creates an async context manager.",
            }],
        }, 1)

    enriched, diagnostics = EXTRACTOR.enrich_trace(trace, extract, lambda value: str(value).rstrip("/"))
    assert diagnostics[0]["status"] == "success"
    assert enriched["claim_evidence_validation"]["status"] == "ok"
    assert enriched["claim_evidence_validation"]["record_count"] == 1
    record = enriched["claim_evidence_records"][0]
    assert record["atomic_id"] == "q1"
    assert record["source_url"] == url
    assert record["claim"] == record["evidence_quote"]


def test_valid_review_passes():
    assert VALIDATOR.validate_review(_review(), _candidate()) == []


def test_cross_atomic_source_is_rejected():
    review = _review()
    review["atomic_reviews"][0]["supported_source_urls"] = ["https://two.example/b"]
    assert any("not evidence for this atomic question" in item for item in VALIDATOR.validate_review(review, _candidate()))


def test_must_abstain_requires_abstained_status():
    errors = VALIDATOR.validate_review(_review(), _candidate(behavior="must_abstain"))
    assert any("must_abstain requires an abstained answer" in item for item in errors)


def test_answer_behavior_cannot_be_accepted_when_reviewer_marks_abstained():
    review = _review()
    review["atomic_reviews"][0].update({
        "support_status": "abstained",
        "supported_source_urls": [],
    })
    errors = VALIDATOR.validate_review(review, _candidate(behavior="answer"))
    assert any("answer behavior cannot be abstained" in item for item in errors)
    assert any("accept cannot contain" in item for item in errors)


def test_partial_or_abstain_allows_a_supported_abstention():
    review = _review()
    review["atomic_reviews"][0].update({
        "support_status": "abstained",
        "supported_source_urls": [],
    })
    assert VALIDATOR.validate_review(review, _candidate(behavior="partial_or_abstain")) == []


def test_accept_cannot_hide_unsupported_claims():
    review = _review()
    review["atomic_reviews"][0].update({
        "support_status": "partial",
        "unsupported_claims": ["版本号没有来源支持"],
    })
    errors = VALIDATOR.validate_review(review, _candidate())
    assert any("accept cannot contain" in item for item in errors)


def test_review_file_rejects_multiple_reviewer_identities_by_default(tmp_path):
    candidates = [_candidate()]
    second = _candidate()
    second["answer_id"] = "web-answer-web-test-002"
    candidates.append(second)
    reviews = [_review()]
    second_review = _review()
    second_review["answer_id"] = second["answer_id"]
    second_review["reviewer_id"] = "isolated-reviewer-b"
    reviews.append(second_review)
    candidate_path = tmp_path / "candidates.jsonl"
    review_path = tmp_path / "reviews.jsonl"
    candidate_path.write_text(
        "".join(json.dumps(row) + "\n" for row in candidates), encoding="utf-8"
    )
    review_path.write_text(
        "".join(json.dumps(row) + "\n" for row in reviews), encoding="utf-8"
    )

    report = VALIDATOR.validate_files(candidate_path, review_path)

    assert report["status"] == "error"
    assert report["review_mode"] == "isolated"
    assert any("exactly one isolated reviewer" in error for error in report["errors"])


def test_review_file_allows_explicit_composite_overlay_with_provenance(tmp_path):
    candidates = [_candidate()]
    second = _candidate()
    second["answer_id"] = "web-answer-web-test-002"
    candidates.append(second)
    reviews = [_review()]
    second_review = _review()
    second_review["answer_id"] = second["answer_id"]
    second_review["reviewer_id"] = "isolated-reviewer-b"
    reviews.append(second_review)
    candidate_path = tmp_path / "candidates.jsonl"
    review_path = tmp_path / "reviews.jsonl"
    candidate_path.write_text(
        "".join(json.dumps(row) + "\n" for row in candidates), encoding="utf-8"
    )
    review_path.write_text(
        "".join(json.dumps(row) + "\n" for row in reviews), encoding="utf-8"
    )

    report = VALIDATOR.validate_files(
        candidate_path, review_path, allow_composite_reviewers=True
    )

    assert report["status"] == "ok"
    assert report["review_mode"] == "composite_overlay"
    assert report["reviewers"] == [
        ["isolated-reviewer-a", "independent-model"],
        ["isolated-reviewer-b", "independent-model"],
    ]


def test_final_split_is_rejected_before_answer_generation():
    try:
        BUILDER._validate_split([{"split": "final"}], None)
    except ValueError as exc:
        assert "sealed" in str(exc)
    else:
        raise AssertionError("sealed final split must be rejected")


def test_final_split_is_rejected_before_extract_capture():
    try:
        EXTRACTOR._validate_split([{"split": "final"}], None)
    except ValueError as exc:
        assert "sealed" in str(exc)
    else:
        raise AssertionError("sealed final split must be rejected")


def test_reused_candidate_claim_guard_records_deterministic_change():
    class Agent:
        @staticmethod
        def _apply_web_dynamic_freshness_guard(answer, _tool_call):
            return "已降级" if answer == "当前价格是 10 美元" else answer

        @staticmethod
        def _ensure_web_sources(answer, _evidence):
            return answer

    candidate = {"case_id": "web-test-001", "answer": "当前价格是 10 美元"}
    trace = {"atomic_questions": [], "sources": []}

    guarded = BUILDER.apply_claim_guard(candidate, trace, Agent())

    assert guarded["answer"] == "已降级"
    assert guarded["claim_guard_enabled"] is True
    assert guarded["claim_guard_changed"] is True
    assert guarded["base_answer_sha256"] != guarded["answer_sha256"]
