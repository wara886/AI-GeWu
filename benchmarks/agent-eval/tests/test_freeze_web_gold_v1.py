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


FREEZE = _module("freeze_web_gold_v1")


def test_split_assignment_is_case_level_deterministic_and_disjoint():
    cases = []
    resolution = []
    counts = {"easy": 7, "medium": 21, "hard": 22}
    index = 0
    for difficulty, count in counts.items():
        for _ in range(count):
            index += 1
            case_id = f"web-test-{index:03d}"
            cases.append({"case_id": case_id, "difficulty": difficulty})
            resolution.extend([
                {"case_id": case_id, "atomic_id": "q1", "final_decision": "accept"},
                {"case_id": case_id, "atomic_id": "q2", "final_decision": "skipped_policy"},
            ])
    first = FREEZE.assign_splits(cases, resolution)
    second = FREEZE.assign_splits(list(reversed(cases)), list(reversed(resolution)))
    assert first == second
    assert len(first) == 50
    assert list(first.values()).count("tune") == 20
    assert list(first.values()).count("validation") == 15
    assert list(first.values()).count("final") == 15
