from __future__ import annotations

import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _module(name: str):
    path = ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


ADJUDICATE = _module("adjudicate_paper_selection")
FREEZE = _module("freeze_paper_selection_gold_v1")


def test_label_mapping_is_conservative():
    assert ADJUDICATE._label("high", "frontier") == "eligible"
    assert ADJUDICATE._label("medium", "formal") == "eligible"
    assert ADJUDICATE._label("low", "frontier") == "ineligible"
    assert ADJUDICATE._label("high", "insufficient_evidence") == "insufficient_evidence"


def test_exclusions_do_not_turn_unknown_oa_into_no_pdf():
    candidate = {
        "track": "ai-agent",
        "published": "2026-01-01",
        "evidence": {"peer_review_checked": False},
    }
    reasons = ADJUDICATE._exclusions(candidate, "high", "insufficient_evidence")
    assert "insufficient_metadata" in reasons
    assert "unverified_peer_review" in reasons
    assert "no_lawful_pdf" not in reasons


def test_freeze_assigns_balanced_track_quotas():
    rows = []
    for track in ("non-imaging-optics", "ai-agent"):
        rows.extend({"paper_id": f"paper-s3-{track}-{index:03d}", "track": track} for index in range(1, 101))
    assignments = FREEZE.assign_splits(rows)
    for track in ("non-imaging-optics", "ai-agent"):
        track_rows = [row for row in rows if row["track"] == track]
        counts = {split: sum(assignments[row["paper_id"]] == split for row in track_rows) for split in ("tune", "validation", "final")}
        assert counts == {"tune": 40, "validation": 30, "final": 30}
