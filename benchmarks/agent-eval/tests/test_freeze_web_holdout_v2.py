from __future__ import annotations

import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "freeze_web_holdout_v2",
    ROOT / "scripts" / "freeze_web_holdout_v2.py",
)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(MODULE)


def test_selection_is_deterministic_and_satisfies_prefrozen_quotas():
    difficulties = ["easy"] * 3 + ["medium"] * 7 + ["hard"] * 5
    cases = []
    for index, difficulty in enumerate(difficulties, 1):
        tags = []
        if index <= 3:
            tags.append("official_docs")
        if 4 <= index <= 7:
            tags.append("dynamic_fact")
        if 8 <= index <= 9:
            tags.append("research_optics")
        if 10 <= index <= 11:
            tags.append("culture_sports")
        if 12 <= index <= 13:
            tags.append("price_policy_public_record")
        if 14 <= index <= 15:
            tags.append("must_abstain")
        cases.append({"case_id": f"web-test-{index:03d}", "difficulty": difficulty, "tags": tags})
    first = MODULE.select_cases(cases)
    second = MODULE.select_cases(list(reversed(cases)))
    assert [row["case_id"] for row in first] == [row["case_id"] for row in second]
    assert MODULE._valid_selection(first)


def test_selection_fails_instead_of_silently_lowering_coverage():
    cases = [
        {"case_id": f"web-test-{index:03d}", "difficulty": difficulty, "tags": []}
        for index, difficulty in enumerate(["easy"] * 3 + ["medium"] * 7 + ["hard"] * 5, 1)
    ]
    try:
        MODULE.select_cases(cases)
    except ValueError as exc:
        assert "cannot satisfy" in str(exc)
    else:
        raise AssertionError("coverage failure should block freezing")


def test_single_identity_rejects_mixed_provenance():
    rows = [
        {"reviewer_id": "a", "reviewer_model": "model-1"},
        {"reviewer_id": "a", "reviewer_model": "model-2"},
    ]
    try:
        MODULE._single_identity(rows, ("reviewer_id", "reviewer_model"), "reviewer")
    except ValueError as exc:
        assert "exactly one" in str(exc)
    else:
        raise AssertionError("mixed provenance should fail")
