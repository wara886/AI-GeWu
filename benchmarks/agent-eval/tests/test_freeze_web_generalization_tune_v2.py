from __future__ import annotations

import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "freeze_web_generalization_tune_v2",
    ROOT / "scripts" / "freeze_web_generalization_tune_v2.py",
)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(MODULE)


def test_freeze_creates_only_tune_rows():
    rows = [
        {"case_id": f"web-test-{index:03d}", "split": "candidate", "review_status": "adjudicated"}
        for index in range(1, 41)
    ]
    resolutions = [{"case_id": row["case_id"], "eligible_for_freeze": True} for row in rows]
    frozen = MODULE.freeze(rows, resolutions)
    assert len(frozen) == 40
    assert {row["split"] for row in frozen} == {"tune"}
    assert {row["review_status"] for row in frozen} == {"frozen"}


def test_freeze_rejects_an_ineligible_case():
    rows = [
        {"case_id": f"web-test-{index:03d}", "split": "candidate", "review_status": "adjudicated"}
        for index in range(1, 41)
    ]
    resolutions = [
        {"case_id": row["case_id"], "eligible_for_freeze": index != 0}
        for index, row in enumerate(rows)
    ]
    try:
        MODULE.freeze(rows, resolutions)
    except ValueError as exc:
        assert "eligible" in str(exc)
    else:
        raise AssertionError("ineligible case must block freezing")
