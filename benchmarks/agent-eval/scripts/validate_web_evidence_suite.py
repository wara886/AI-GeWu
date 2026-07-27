#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from datetime import date, datetime
from pathlib import Path
from typing import Any


CASE_ID_RE = re.compile(r"^web-[a-z0-9-]+$")
DOMAIN_RE = re.compile(r"^[a-z0-9.-]+$")
DIFFICULTIES = {"easy", "medium", "hard"}
RELATIONS = {
    "definition", "current_version", "release_metadata", "creator_identity",
    "event_progress", "participation_status", "age_at_date", "pricing", "policy",
    "research_claim", "retraction_status", "organization_status", "date", "comparison", "other",
}
ANSWER_TYPES = {
    "boolean_with_status", "person_or_entity", "date", "number", "version",
    "fact", "explanation", "comparison",
}
TIME_SCOPES = {"current", "specified", "historical", "unspecified"}
REFERENCE_MODES = {"exact", "set", "evidence_at_runtime", "abstain"}
AUTHORITY_TIERS = {"official_primary", "authoritative_secondary", "mixed", "reliable_public"}
BEHAVIORS = {"answer", "partial_or_abstain", "must_abstain"}
REQUIRED_CASE_FIELDS = {
    "case_id", "query", "as_of", "atomic_questions", "difficulty", "tags",
    "split", "source", "review_status", "provenance",
}
REQUIRED_ATOMIC_FIELDS = {
    "id", "question", "subject", "relation", "time_scope", "answer_type",
    "reference_answer", "evidence_policy", "expected_behavior",
}
REQUIRED_REFERENCE_FIELDS = {"mode", "values", "note"}
REQUIRED_POLICY_FIELDS = {
    "min_sources", "required_authority_tier", "preferred_domains", "max_age_days",
    "cross_source_required", "citation_required",
}
REQUIRED_PROVENANCE_FIELDS = {"generator", "model", "batch", "generated_at"}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_jsonl(path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    rows: list[dict[str, Any]] = []
    errors: list[str] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                errors.append(f"{path}:{line_number}: invalid JSON: {exc}")
                continue
            if not isinstance(row, dict):
                errors.append(f"{path}:{line_number}: row must be an object")
                continue
            row["__line__"] = line_number
            rows.append(row)
    return rows, errors


def _validate_atomic(item: Any, expected_id: str) -> list[str]:
    errors: list[str] = []
    if not isinstance(item, dict):
        return ["atomic question must be an object"]
    if set(item) != REQUIRED_ATOMIC_FIELDS:
        missing = sorted(REQUIRED_ATOMIC_FIELDS - set(item))
        extra = sorted(set(item) - REQUIRED_ATOMIC_FIELDS)
        if missing:
            errors.append(f"atomic question missing fields: {', '.join(missing)}")
        if extra:
            errors.append(f"atomic question has unexpected fields: {', '.join(extra)}")
    if item.get("id") != expected_id:
        errors.append(f"atomic ids must be contiguous and ordered; expected {expected_id}")
    for field in ("question", "subject"):
        if not isinstance(item.get(field), str) or not item[field].strip():
            errors.append(f"{field} must be a non-empty string")
    if item.get("relation") not in RELATIONS:
        errors.append("invalid relation")
    if item.get("time_scope") not in TIME_SCOPES:
        errors.append("invalid time_scope")
    if item.get("answer_type") not in ANSWER_TYPES:
        errors.append("invalid answer_type")
    if item.get("expected_behavior") not in BEHAVIORS:
        errors.append("invalid expected_behavior")

    reference = item.get("reference_answer")
    if not isinstance(reference, dict) or set(reference) != REQUIRED_REFERENCE_FIELDS:
        errors.append("reference_answer must contain exactly mode/values/note")
        reference = {}
    mode = reference.get("mode")
    values = reference.get("values")
    if mode not in REFERENCE_MODES:
        errors.append("invalid reference_answer.mode")
    if not isinstance(values, list) or any(not isinstance(value, str) or not value.strip() for value in values):
        errors.append("reference_answer.values must be a string list")
        values = []
    if len(values) != len(set(values)):
        errors.append("reference_answer.values contains duplicates")
    if mode in {"exact", "set"} and not values:
        errors.append("exact/set reference answers require values")
    if mode in {"evidence_at_runtime", "abstain"} and values:
        errors.append("runtime/abstain reference answers must not pre-fill values")
    if not isinstance(reference.get("note"), str):
        errors.append("reference_answer.note must be a string")

    policy = item.get("evidence_policy")
    if not isinstance(policy, dict) or set(policy) != REQUIRED_POLICY_FIELDS:
        errors.append("evidence_policy has an invalid field set")
        policy = {}
    min_sources = policy.get("min_sources")
    if not isinstance(min_sources, int) or isinstance(min_sources, bool) or not 0 <= min_sources <= 4:
        errors.append("min_sources must be an integer from 0 to 4")
        min_sources = 0
    if policy.get("required_authority_tier") not in AUTHORITY_TIERS:
        errors.append("invalid required_authority_tier")
    domains = policy.get("preferred_domains")
    if not isinstance(domains, list) or any(not isinstance(domain, str) or not DOMAIN_RE.fullmatch(domain) for domain in domains):
        errors.append("preferred_domains contains an invalid domain")
        domains = []
    if len(domains) != len(set(domains)):
        errors.append("preferred_domains contains duplicates")
    max_age_days = policy.get("max_age_days")
    if max_age_days is not None and (
        not isinstance(max_age_days, int) or isinstance(max_age_days, bool) or max_age_days < 0
    ):
        errors.append("max_age_days must be null or a non-negative integer")
    for field in ("cross_source_required", "citation_required"):
        if not isinstance(policy.get(field), bool):
            errors.append(f"{field} must be boolean")
    if item.get("time_scope") == "current" and max_age_days is None:
        errors.append("current questions require max_age_days")
    if item.get("expected_behavior") == "must_abstain" and mode != "abstain":
        errors.append("must_abstain requires reference_answer.mode=abstain")
    if mode == "abstain" and item.get("expected_behavior") != "must_abstain":
        errors.append("abstain reference requires expected_behavior=must_abstain")
    if item.get("expected_behavior") == "answer" and min_sources < 1 and mode != "exact":
        errors.append("answer behavior requires at least one source unless it is a frozen exact policy rule")
    if policy.get("citation_required") and min_sources < 1:
        errors.append("citation_required requires at least one source")
    if policy.get("cross_source_required") and min_sources < 2:
        errors.append("cross_source_required requires at least two sources")
    return errors


def validate_case(row: dict[str, Any], mode: str) -> list[str]:
    errors: list[str] = []
    if set(row) != REQUIRED_CASE_FIELDS:
        missing = sorted(REQUIRED_CASE_FIELDS - set(row))
        extra = sorted(set(row) - REQUIRED_CASE_FIELDS)
        if missing:
            errors.append(f"missing fields: {', '.join(missing)}")
        if extra:
            errors.append(f"unexpected fields: {', '.join(extra)}")
    if not isinstance(row.get("case_id"), str) or not CASE_ID_RE.fullmatch(row["case_id"]):
        errors.append("case_id must match ^web-[a-z0-9-]+$")
    if not isinstance(row.get("query"), str) or not row["query"].strip():
        errors.append("query must be a non-empty string")
    try:
        date.fromisoformat(str(row.get("as_of")))
    except ValueError:
        errors.append("as_of must be an ISO date")
    atomics = row.get("atomic_questions")
    if not isinstance(atomics, list) or not 1 <= len(atomics) <= 8:
        errors.append("atomic_questions must contain 1 to 8 items")
    else:
        for index, item in enumerate(atomics, 1):
            errors.extend(f"{item.get('id', index)}: {message}" for message in _validate_atomic(item, f"q{index}"))
    if row.get("difficulty") not in DIFFICULTIES:
        errors.append("difficulty must be easy, medium, or hard")
    tags = row.get("tags")
    if not isinstance(tags, list) or any(not isinstance(tag, str) or not tag for tag in tags):
        errors.append("tags must be a list of non-empty strings")
    elif len(tags) != len(set(tags)):
        errors.append("tags contains duplicates")
    if mode == "candidate":
        if row.get("split") != "candidate" or row.get("review_status") != "proposed":
            errors.append("candidate rows require split=candidate and review_status=proposed")
    elif mode == "adjudicated":
        if row.get("split") != "candidate" or row.get("review_status") != "adjudicated":
            errors.append("adjudicated rows require split=candidate and review_status=adjudicated")
    elif mode == "frozen":
        if row.get("split") not in {"tune", "validation", "final"} or row.get("review_status") != "frozen":
            errors.append("frozen rows require a frozen split and review_status=frozen")
    else:
        errors.append(f"unsupported mode: {mode}")
    if not isinstance(row.get("source"), str) or not row["source"].strip():
        errors.append("source must be a non-empty string")
    provenance = row.get("provenance")
    if not isinstance(provenance, dict) or set(provenance) != REQUIRED_PROVENANCE_FIELDS:
        errors.append("provenance has an invalid field set")
    else:
        if any(not isinstance(provenance.get(field), str) or not provenance[field].strip() for field in REQUIRED_PROVENANCE_FIELDS):
            errors.append("provenance fields must be non-empty strings")
        try:
            datetime.fromisoformat(provenance["generated_at"].replace("Z", "+00:00"))
        except (KeyError, ValueError):
            errors.append("provenance.generated_at must be ISO date-time")
    return errors


def validate_dataset(path: Path, mode: str, expected_count: int | None = None) -> dict[str, Any]:
    rows, errors = _load_jsonl(path)
    ids: list[str] = []
    queries: list[str] = []
    tags: Counter[str] = Counter()
    difficulties: Counter[str] = Counter()
    atomic_count = 0
    for row in rows:
        line_number = row.pop("__line__")
        errors.extend(f"{path}:{line_number}: {message}" for message in validate_case(row, mode))
        ids.append(str(row.get("case_id") or ""))
        queries.append(" ".join(str(row.get("query") or "").casefold().split()))
        tags.update(row.get("tags") or [])
        difficulties.update([str(row.get("difficulty") or "")])
        atomic_count += len(row.get("atomic_questions") or []) if isinstance(row.get("atomic_questions"), list) else 0
    for value, count in Counter(ids).items():
        if value and count > 1:
            errors.append(f"duplicate case_id: {value}")
    for value, count in Counter(queries).items():
        if value and count > 1:
            errors.append(f"duplicate query: {value}")
    if expected_count is not None and len(rows) != expected_count:
        errors.append(f"expected {expected_count} cases, got {len(rows)}")
    if len(rows) >= 50:
        for required_tag in ("official_docs", "dynamic_fact", "multi_question", "conflict_or_gap", "prompt_injection"):
            if tags[required_tag] < 3:
                errors.append(f"required coverage tag {required_tag} has only {tags[required_tag]} cases")
    return {
        "status": "ok" if not errors else "error",
        "path": str(path),
        "sha256": _sha256(path),
        "case_count": len(rows),
        "atomic_question_count": atomic_count,
        "difficulty_counts": dict(sorted(difficulties.items())),
        "tag_counts": dict(sorted(tags.items())),
        "errors": errors,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate the Web Evidence Suite without running product search.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--mode", choices=("candidate", "adjudicated", "frozen"), default="candidate")
    parser.add_argument("--expected-count", type=int)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    report = validate_dataset(args.dataset, args.mode, args.expected_count)
    rendered = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)
    print(rendered)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(rendered + "\n", encoding="utf-8")
    return 0 if report["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
