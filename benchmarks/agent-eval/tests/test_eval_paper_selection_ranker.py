from __future__ import annotations

import importlib.util
from datetime import date
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "scripts" / "eval_paper_selection_ranker.py"
SPEC = importlib.util.spec_from_file_location("eval_paper_selection_ranker", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(MODULE)


def _row(paper_id, label, role, relevance="high"):
    return {
        "paper_id": paper_id,
        "title": paper_id,
        "abstract": "agent planning tool use",
        "published": "2026-01-01",
        "venue": "arXiv",
        "publication_type": "preprint",
        "discovery": {"citation_count": 0, "provider": "Crossref"},
        "urls": {"pdf": ""},
        "gold": {"label": label, "selection_role": role, "topic_relevance": relevance},
    }


def test_metrics_use_gold_labels_for_selected_top_two():
    rows = [
        _row("paper-s3-ai-agent-001", "eligible", "frontier"),
        _row("paper-s3-ai-agent-002", "ineligible", "neither", "low"),
        _row("paper-s3-ai-agent-003", "insufficient_evidence", "insufficient_evidence"),
    ]

    def score(_track, candidate, _today):
        scores = {"paper-s3-ai-agent-001": 3, "paper-s3-ai-agent-002": 2, "paper-s3-ai-agent-003": 1}
        return scores[candidate["paper_id"]], []

    result = MODULE.evaluate_track(rows, "ai-agent", date(2026, 7, 23), score, lambda ranked, _count: ranked)
    assert result["precision_at_2"] == 0.5
    assert result["topic_precision_at_2"] == 0.5
    assert result["frontier_slot_hit"] is True
    assert result["formal_slot_hit"] is False
