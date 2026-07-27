from __future__ import annotations

import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "repair_web_atomic_source_mapping", ROOT / "scripts" / "repair_web_atomic_source_mapping.py"
)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(MODULE)


def test_high_relevance_same_event_source_backfills_irrelevant_atomic_mapping():
    score_url = "https://sports.example/result"
    trace = {
        "atomic_questions": [
            {"id": "q1", "question": "杭州亚运会男子 100 米冠军是什么"},
            {"id": "q2", "question": "杭州亚运会男子 100 米成绩是什么"},
        ],
        "sources": [
            {
                "atomic_question_id": "q1",
                "source_url": score_url,
                "title": "杭州亚运会男子100米决赛",
                "content": "杭州亚运会男子100米决赛，谢震业以9秒97的成绩获得冠军。",
                "evidence_quotes": ["谢震业以9秒97的成绩获得冠军。"],
            },
            {
                "atomic_question_id": "q2",
                "source_url": "https://city.example/hangzhou",
                "title": "杭州市",
                "content": "杭州是浙江省省会。",
            },
        ],
        "claim_evidence_records": [{
            "atomic_id": "q1",
            "claim": "谢震业以9秒97的成绩获得冠军。",
            "source_url": score_url,
            "evidence_quote": "谢震业以9秒97的成绩获得冠军。",
        }],
    }

    repaired, mappings = MODULE.repair_trace(trace)

    assert len(mappings) == 1
    assert mappings[0]["target_atomic_id"] == "q2"
    q2_urls = {
        item["source_url"] for item in repaired["sources"] if item["atomic_question_id"] == "q2"
    }
    assert score_url in q2_urls
    assert any(
        item["atomic_id"] == "q2" and item["source_url"] == score_url
        for item in repaired["claim_evidence_records"]
    )


def test_low_relevance_foreign_source_is_not_backfilled():
    trace = {
        "atomic_questions": [
            {"id": "q1", "question": "Redis 当前稳定版是什么"},
            {"id": "q2", "question": "杭州亚运会男子 100 米成绩是什么"},
        ],
        "sources": [{
            "atomic_question_id": "q1",
            "source_url": "https://redis.example/release",
            "title": "Redis release",
            "content": "Redis 8.0.6 was released in 2026.",
        }],
        "claim_evidence_records": [],
    }

    repaired, mappings = MODULE.repair_trace(trace)

    assert mappings == []
    assert len(repaired["sources"]) == 1
