from __future__ import annotations

import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "validate_web_holdout_novelty", ROOT / "scripts" / "validate_web_holdout_novelty.py"
)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(MODULE)


def _write(path: Path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def _case(case_id: str, query: str, atomic: str):
    return {"case_id": case_id, "query": query, "atomic_questions": [{"question": atomic}]}


def test_novelty_accepts_distinct_holdout(tmp_path):
    candidate = tmp_path / "candidate.jsonl"
    reference = tmp_path / "reference.jsonl"
    _write(candidate, [_case("web-s4h-001", "Rust async trait 的官方稳定状态？", "async trait 当前是否稳定？")])
    _write(reference, [_case("web-s3a-001", "杭州亚运会百米冠军是谁？", "男子百米冠军是谁？")])

    report = MODULE.validate_novelty(candidate, [reference])

    assert report["status"] == "ok"
    assert report["exact_match_count"] == 0
    assert report["near_match_count"] == 0


def test_novelty_rejects_normalized_exact_overlap(tmp_path):
    candidate = tmp_path / "candidate.jsonl"
    reference = tmp_path / "reference.jsonl"
    _write(candidate, [_case("web-s4h-001", "Kubernetes 当前稳定版是多少？", "当前稳定版是多少？")])
    _write(reference, [_case("web-s3a-001", " Kubernetes，当前稳定版是多少 ", "当前稳定版是多少？")])

    report = MODULE.validate_novelty(candidate, [reference])

    assert report["status"] == "error"
    assert report["exact_match_count"] == 2


def test_novelty_rejects_high_jaccard_overlap(tmp_path):
    candidate = tmp_path / "candidate.jsonl"
    reference = tmp_path / "reference.jsonl"
    _write(candidate, [_case("web-s4h-001", "查询 PyTorch 当前最新稳定版本和发布日期", "PyTorch 最新稳定版本及发布日期是什么？")])
    _write(reference, [_case("web-s3a-001", "PyTorch 最新稳定版本及发布日期是什么？", "查询 PyTorch 当前稳定版本和发布日期")])

    report = MODULE.validate_novelty(candidate, [reference], threshold=0.5)

    assert report["status"] == "error"
    assert report["near_match_count"] == 1


def test_novelty_refuses_sealed_final_path(tmp_path):
    candidate = tmp_path / "candidate.jsonl"
    sealed_dir = tmp_path / "final"
    sealed_dir.mkdir()
    reference = sealed_dir / "reference.jsonl"
    _write(candidate, [_case("web-s4h-001", "问题 A", "问题 A")])
    _write(reference, [_case("web-final-001", "问题 B", "问题 B")])

    try:
        MODULE.validate_novelty(candidate, [reference])
    except ValueError as exc:
        assert "sealed final" in str(exc)
    else:
        raise AssertionError("sealed final paths must be rejected")
