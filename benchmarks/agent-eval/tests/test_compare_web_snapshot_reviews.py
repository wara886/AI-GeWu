from __future__ import annotations

import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "scripts" / "compare_web_snapshot_reviews.py"
SPEC = importlib.util.spec_from_file_location("compare_web_snapshot_reviews", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(MODULE)


def test_decision_kappa_is_one_for_identical_labels():
    labels = ["accept", "retry_targeted", "expected_gap"]
    assert MODULE._kappa(labels, labels, MODULE.DECISION_LABELS) == 1.0


def test_decision_kappa_penalizes_opposite_labels():
    left = ["accept", "retry_targeted"]
    right = ["retry_targeted", "accept"]
    assert MODULE._kappa(left, right, MODULE.DECISION_LABELS) < 0
