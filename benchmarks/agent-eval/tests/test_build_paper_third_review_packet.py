from __future__ import annotations

import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "scripts" / "build_paper_third_review_packet.py"
SPEC = importlib.util.spec_from_file_location("build_paper_third_review_packet", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(MODULE)


def _write(path: Path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_packet_contains_only_core_label_disagreements(tmp_path):
    candidates = [
        {"paper_id": "paper-s3-ai-agent-001", "title": "A"},
        {"paper_id": "paper-s3-ai-agent-002", "title": "B"},
    ]
    reviewer_a = [
        {"paper_id": "paper-s3-ai-agent-001", "decision": "accept", "topic_relevance": "high", "selection_role": "frontier", "exclusion_reasons": []},
        {"paper_id": "paper-s3-ai-agent-002", "decision": "accept", "topic_relevance": "high", "selection_role": "neither", "exclusion_reasons": []},
    ]
    reviewer_b = [
        {"paper_id": "paper-s3-ai-agent-001", "decision": "abstain", "topic_relevance": "high", "selection_role": "frontier", "exclusion_reasons": ["insufficient_metadata"]},
        {"paper_id": "paper-s3-ai-agent-002", "decision": "accept", "topic_relevance": "medium", "selection_role": "neither", "exclusion_reasons": []},
    ]
    candidate_path = tmp_path / "candidate.jsonl"
    a_path = tmp_path / "a.jsonl"
    b_path = tmp_path / "b.jsonl"
    _write(candidate_path, candidates)
    _write(a_path, reviewer_a)
    _write(b_path, reviewer_b)
    packet = MODULE.build_packet(candidate_path, a_path, b_path)
    assert [row["paper_id"] for row in packet] == ["paper-s3-ai-agent-002"]
    assert packet[0]["differing_fields"] == ["topic_relevance"]
