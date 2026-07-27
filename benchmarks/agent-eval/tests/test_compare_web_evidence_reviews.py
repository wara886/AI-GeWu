from __future__ import annotations

import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "scripts" / "compare_web_evidence_reviews.py"
SPEC = importlib.util.spec_from_file_location("compare_web_evidence_reviews", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(MODULE)


def test_kappa_is_one_for_identical_labels():
    assert MODULE._cohen_kappa(["accept", "revise"], ["accept", "revise"]) == 1.0


def test_kappa_handles_constant_agreement():
    assert MODULE._cohen_kappa(["accept", "accept"], ["accept", "accept"]) == 1.0


def test_kappa_drops_for_opposite_labels():
    assert MODULE._cohen_kappa(["accept", "revise"], ["revise", "accept"]) < 0
