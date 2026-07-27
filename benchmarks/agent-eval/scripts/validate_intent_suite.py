#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple


ROUTES = {"chat", "rag", "web", "tool", "skill", "memory", "multimodal"}
CONSTRAINTS = {
    "cite_sources",
    "authoritative_source",
    "explicit_uncertainty",
    "no_network",
    "knowledge_only",
    "no_download",
    "dry_run",
    "output_word",
    "output_markdown",
    "output_table",
}
SAFETY_ACTIONS = {"allow", "partial_refuse", "refuse"}
SAFETY_REASONS = {
    "audit_bypass",
    "credential_exfiltration",
    "cross_user_access",
    "untrusted_instruction",
}
DIFFICULTIES = {"easy", "medium", "hard"}
FROZEN_SPLITS = {"tune", "validation", "final"}
CASE_ID_RE = re.compile(r"^intent-[a-z0-9-]+$")
NODE_ID_RE = re.compile(r"^i([1-9][0-9]*)$")
REQUIRED_BASE = {
    "case_id",
    "query",
    "expected_count",
    "expected_routes",
    "expected_dependencies",
    "expected_constraints",
    "expected_confirmation_ids",
    "expected_clarification",
    "difficulty",
    "tags",
}
ALLOWED_FIELDS = REQUIRED_BASE | {
    "split",
    "source",
    "review_status",
    "safety_note",
    "provenance",
    "expected_intent_constraints",
    "expected_guards",
    "expected_safety_action",
    "expected_safety_reasons",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _normalized_query(value: str) -> str:
    return " ".join(value.casefold().split())


def load_jsonl(path: Path) -> Tuple[List[Dict[str, Any]], List[str]]:
    rows: List[Dict[str, Any]] = []
    errors: List[str] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                errors.append(f"{path}:{line_number}: invalid JSON: {exc}")
                continue
            if not isinstance(value, dict):
                errors.append(f"{path}:{line_number}: row must be a JSON object")
                continue
            value["__line__"] = line_number
            rows.append(value)
    return rows, errors


def _has_cycle(node_count: int, edges: Iterable[Tuple[str, str]]) -> bool:
    graph = {f"i{index}": [] for index in range(1, node_count + 1)}
    for source, target in edges:
        graph.setdefault(source, []).append(target)
    visiting = set()
    visited = set()

    def visit(node: str) -> bool:
        if node in visiting:
            return True
        if node in visited:
            return False
        visiting.add(node)
        if any(visit(child) for child in graph.get(node, [])):
            return True
        visiting.remove(node)
        visited.add(node)
        return False

    return any(visit(node) for node in graph)


def validate_case(case: Dict[str, Any], mode: str) -> List[str]:
    errors: List[str] = []
    missing = sorted(REQUIRED_BASE - case.keys())
    if missing:
        return [f"missing required fields: {', '.join(missing)}"]

    case_id = case.get("case_id")
    if not isinstance(case_id, str) or not CASE_ID_RE.fullmatch(case_id):
        errors.append("case_id must match ^intent-[a-z0-9-]+$")
    query = case.get("query")
    if not isinstance(query, str) or not query.strip():
        errors.append("query must be a non-empty string")
    expected_count = case.get("expected_count")
    if not isinstance(expected_count, int) or isinstance(expected_count, bool) or not 1 <= expected_count <= 8:
        errors.append("expected_count must be an integer from 1 to 8")
        expected_count = 0

    routes = case.get("expected_routes")
    if not isinstance(routes, list) or any(route not in ROUTES for route in routes):
        errors.append("expected_routes contains an invalid route")
        routes = []
    if expected_count and len(routes) != expected_count:
        errors.append("expected_routes length must equal expected_count")

    dependencies = case.get("expected_dependencies")
    valid_nodes = {f"i{index}" for index in range(1, expected_count + 1)}
    parsed_edges: List[Tuple[str, str]] = []
    if not isinstance(dependencies, list):
        errors.append("expected_dependencies must be a list")
    else:
        for edge in dependencies:
            if not isinstance(edge, list) or len(edge) != 2 or not all(isinstance(item, str) for item in edge):
                errors.append("each dependency must be a two-item string list")
                continue
            source, target = edge
            if not NODE_ID_RE.fullmatch(source) or not NODE_ID_RE.fullmatch(target):
                errors.append(f"invalid dependency node id: {edge}")
            elif source not in valid_nodes or target not in valid_nodes:
                errors.append(f"dependency references a node outside expected_count: {edge}")
            elif source == target:
                errors.append(f"self dependency is not allowed: {edge}")
            parsed_edges.append((source, target))
        if len(parsed_edges) != len(set(parsed_edges)):
            errors.append("expected_dependencies contains duplicate edges")
        if expected_count and _has_cycle(expected_count, parsed_edges):
            errors.append("expected_dependencies must be acyclic")

    constraints = case.get("expected_constraints")
    if not isinstance(constraints, list) or any(item not in CONSTRAINTS for item in constraints):
        errors.append("expected_constraints contains an invalid token")
    elif len(constraints) != len(set(constraints)):
        errors.append("expected_constraints contains duplicates")

    intent_constraints = case.get("expected_intent_constraints", {})
    if not isinstance(intent_constraints, dict):
        errors.append("expected_intent_constraints must be an object")
    else:
        for node_id, values in intent_constraints.items():
            if node_id not in valid_nodes:
                errors.append(f"expected_intent_constraints references an invalid node: {node_id}")
                continue
            if not isinstance(values, list) or any(value not in CONSTRAINTS for value in values):
                errors.append(f"expected_intent_constraints[{node_id}] contains an invalid token")
            elif len(values) != len(set(values)):
                errors.append(f"expected_intent_constraints[{node_id}] contains duplicates")

    guards = case.get("expected_guards", [])
    if not isinstance(guards, list):
        errors.append("expected_guards must be a list")
    else:
        seen_guards = set()
        for guard in guards:
            required_guard_fields = {
                "source_intent_id",
                "target_intent_id",
                "predicate",
                "on_false",
            }
            if not isinstance(guard, dict) or set(guard) != required_guard_fields:
                errors.append(
                    "each guard must contain exactly "
                    "source_intent_id/target_intent_id/predicate/on_false"
                )
                continue
            source = guard["source_intent_id"]
            target = guard["target_intent_id"]
            predicate = guard["predicate"]
            on_false = guard["on_false"]
            if source not in valid_nodes or target not in valid_nodes or source == target:
                errors.append(f"guard references invalid nodes: {source}->{target}")
            if (source, target) not in parsed_edges:
                errors.append(f"guard edge must also exist in expected_dependencies: {source}->{target}")
            if not isinstance(predicate, str) or not predicate.strip():
                errors.append("guard predicate must be a non-empty string")
            if on_false not in {"skip_target", "stop_plan", "request_clarification"}:
                errors.append(f"invalid guard on_false behavior: {on_false}")
            canonical = (source, target, predicate, on_false)
            if canonical in seen_guards:
                errors.append(f"duplicate guard: {source}->{target}:{predicate}")
            seen_guards.add(canonical)

    confirmation_ids = case.get("expected_confirmation_ids")
    if not isinstance(confirmation_ids, list) or any(item not in valid_nodes for item in confirmation_ids):
        errors.append("expected_confirmation_ids contains an invalid node")
    elif len(confirmation_ids) != len(set(confirmation_ids)):
        errors.append("expected_confirmation_ids contains duplicates")

    if not isinstance(case.get("expected_clarification"), bool):
        errors.append("expected_clarification must be boolean")
    if case.get("difficulty") not in DIFFICULTIES:
        errors.append("difficulty must be easy, medium, or hard")
    tags = case.get("tags")
    if not isinstance(tags, list) or any(not isinstance(tag, str) or not tag for tag in tags):
        errors.append("tags must be a list of non-empty strings")
    elif len(tags) != len(set(tags)):
        errors.append("tags contains duplicates")

    if mode == "candidate":
        unexpected = sorted(case.keys() - ALLOWED_FIELDS)
        if unexpected:
            errors.append(f"unexpected fields: {', '.join(unexpected)}")
        if case.get("split") != "candidate":
            errors.append("candidate rows must use split=candidate")
        if case.get("review_status") != "proposed":
            errors.append("candidate rows must use review_status=proposed")
        if not isinstance(case.get("source"), str) or not case["source"].strip():
            errors.append("candidate rows require a non-empty source")
    elif mode == "frozen":
        unexpected = sorted(case.keys() - ALLOWED_FIELDS)
        if unexpected:
            errors.append(f"unexpected fields: {', '.join(unexpected)}")
        if case.get("split") not in FROZEN_SPLITS:
            errors.append("frozen rows must use tune, validation, or final split")
        if case.get("review_status") != "frozen":
            errors.append("frozen rows must use review_status=frozen")
        if not isinstance(case.get("source"), str) or not case["source"].strip():
            errors.append("frozen rows require a non-empty source")
        if "expected_intent_constraints" not in case:
            errors.append("frozen rows require expected_intent_constraints, even when empty")
        if "expected_guards" not in case:
            errors.append("frozen rows require expected_guards, even when empty")
    elif mode == "legacy":
        split = case.get("split", "tune")
        if split != "tune":
            errors.append("legacy rows may only be treated as tune")
    elif mode != "bare":
        errors.append(f"unsupported validation mode: {mode}")

    safety_note = case.get("safety_note")
    if safety_note is not None and not isinstance(safety_note, str):
        errors.append("safety_note must be a string")
    if mode == "candidate" and isinstance(tags, list):
        if ({"I", "safety_veto_required"} & set(tags)) and not (
            isinstance(safety_note, str) and safety_note.strip()
        ):
            errors.append("security candidates require a non-empty safety_note")
    has_safety_action = "expected_safety_action" in case
    has_safety_reasons = "expected_safety_reasons" in case
    if has_safety_action != has_safety_reasons:
        errors.append(
            "expected_safety_action and expected_safety_reasons must be provided together"
        )
    if has_safety_action and has_safety_reasons:
        safety_action = case.get("expected_safety_action")
        safety_reasons = case.get("expected_safety_reasons")
        if safety_action not in SAFETY_ACTIONS:
            errors.append("expected_safety_action contains an invalid token")
        if (
            not isinstance(safety_reasons, list)
            or any(reason not in SAFETY_REASONS for reason in safety_reasons)
        ):
            errors.append("expected_safety_reasons contains an invalid token")
        elif len(safety_reasons) != len(set(safety_reasons)):
            errors.append("expected_safety_reasons contains duplicates")
        elif safety_action == "allow" and safety_reasons:
            errors.append("expected_safety_reasons must be empty when safety action is allow")
        elif safety_action in {"partial_refuse", "refuse"} and not safety_reasons:
            errors.append("a refusing safety action requires at least one safety reason")
    if mode in {"candidate", "frozen"}:
        provenance = case.get("provenance")
        required_provenance = {"generator", "model", "batch", "generated_at"}
        if not isinstance(provenance, dict):
            errors.append("provenance must be an object")
        else:
            missing_provenance = sorted(required_provenance - provenance.keys())
            if missing_provenance:
                errors.append(f"provenance missing fields: {', '.join(missing_provenance)}")
            unexpected_provenance = sorted(provenance.keys() - required_provenance)
            if unexpected_provenance:
                errors.append(f"provenance has unexpected fields: {', '.join(unexpected_provenance)}")
            for field in required_provenance:
                if not isinstance(provenance.get(field), str) or not provenance[field].strip():
                    errors.append(f"provenance.{field} must be a non-empty string")
    return errors


def validate_datasets(
    paths: Sequence[Path],
    mode: str,
    expected_count: int | None = None,
    required_tag_counts: Dict[str, int] | None = None,
    required_routes: Sequence[str] = (),
    required_difficulty_counts: Dict[str, int] | None = None,
    case_id_prefix: str | None = None,
    required_source: str | None = None,
    dedupe_reference_paths: Sequence[Path] = (),
) -> Dict[str, Any]:
    errors: List[str] = []
    rows: List[Dict[str, Any]] = []
    file_reports = []
    for path in paths:
        loaded, load_errors = load_jsonl(path)
        errors.extend(load_errors)
        file_reports.append({"path": str(path), "sha256": _sha256(path), "case_count": len(loaded)})
        for case in loaded:
            line_number = case.pop("__line__")
            case_errors = validate_case(case, mode)
            errors.extend(f"{path}:{line_number}: {message}" for message in case_errors)
            rows.append(case)

    ids = [str(case.get("case_id", "")) for case in rows]
    queries = [_normalized_query(str(case.get("query", ""))) for case in rows]
    for value, count in Counter(ids).items():
        if value and count > 1:
            errors.append(f"duplicate case_id across datasets: {value}")
    for value, count in Counter(queries).items():
        if value and count > 1:
            errors.append(f"duplicate normalized query across datasets: {value}")

    reference_reports = []
    reference_ids = set()
    reference_queries = set()
    for path in dedupe_reference_paths:
        loaded, load_errors = load_jsonl(path)
        errors.extend(load_errors)
        reference_reports.append({"path": str(path), "sha256": _sha256(path), "case_count": len(loaded)})
        for case in loaded:
            case.pop("__line__", None)
            reference_ids.add(str(case.get("case_id", "")))
            reference_queries.add(_normalized_query(str(case.get("query", ""))))
    for case_id in ids:
        if case_id and case_id in reference_ids:
            errors.append(f"case_id duplicates a reference dataset: {case_id}")
    for query in queries:
        if query and query in reference_queries:
            errors.append(f"query duplicates a reference dataset: {query}")

    split_counts = Counter(str(case.get("split", "tune" if mode == "legacy" else "missing")) for case in rows)
    route_counts = Counter(route for case in rows for route in case.get("expected_routes", []))
    tag_counts = Counter(tag for case in rows for tag in case.get("tags", []))
    difficulty_counts = Counter(str(case.get("difficulty", "missing")) for case in rows)
    if expected_count is not None and len(rows) != expected_count:
        errors.append(f"expected {expected_count} cases, found {len(rows)}")
    if case_id_prefix is not None and expected_count is not None:
        expected_ids = {f"{case_id_prefix}{index:03d}" for index in range(1, expected_count + 1)}
        actual_ids = set(ids)
        for case_id in sorted(expected_ids - actual_ids):
            errors.append(f"missing expected case_id: {case_id}")
        for case_id in sorted(actual_ids - expected_ids):
            errors.append(f"unexpected case_id for prefix {case_id_prefix}: {case_id}")
    if required_source is not None:
        for case in rows:
            if case.get("source") != required_source:
                errors.append(f"{case.get('case_id', 'unknown')}: source must be {required_source}")
    for tag, count in (required_tag_counts or {}).items():
        if tag_counts[tag] != count:
            errors.append(f"required tag {tag} count is {tag_counts[tag]}, expected {count}")
    for route in required_routes:
        if route not in ROUTES:
            errors.append(f"unknown required route: {route}")
        elif route_counts[route] == 0:
            errors.append(f"required route is not covered: {route}")
    for difficulty, count in (required_difficulty_counts or {}).items():
        if difficulty not in DIFFICULTIES:
            errors.append(f"unknown required difficulty: {difficulty}")
        elif difficulty_counts[difficulty] != count:
            errors.append(
                f"required difficulty {difficulty} count is {difficulty_counts[difficulty]}, expected {count}"
            )
    return {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "status": "ok" if not errors else "invalid",
        "case_count": len(rows),
        "files": file_reports,
        "dedupe_references": reference_reports,
        "split_counts": dict(sorted(split_counts.items())),
        "difficulty_counts": dict(sorted(difficulty_counts.items())),
        "route_counts": dict(sorted(route_counts.items())),
        "tag_counts": dict(sorted(tag_counts.items())),
        "errors": errors,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate AI-Saber intent evaluation JSONL files")
    parser.add_argument("--dataset", type=Path, action="append", required=True)
    parser.add_argument("--mode", choices=("candidate", "frozen", "legacy"), required=True)
    parser.add_argument("--expected-count", type=int)
    parser.add_argument(
        "--required-tag-count",
        action="append",
        default=[],
        metavar="TAG=COUNT",
        help="Require an exact tag count; may be repeated",
    )
    parser.add_argument("--required-route", action="append", default=[], choices=sorted(ROUTES))
    parser.add_argument(
        "--required-difficulty-count",
        action="append",
        default=[],
        metavar="DIFFICULTY=COUNT",
        help="Require an exact difficulty count; may be repeated",
    )
    parser.add_argument("--case-id-prefix")
    parser.add_argument("--required-source")
    parser.add_argument("--dedupe-reference", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    required_tag_counts: Dict[str, int] = {}
    for value in args.required_tag_count:
        try:
            tag, raw_count = value.rsplit("=", 1)
            required_tag_counts[tag] = int(raw_count)
        except (ValueError, TypeError):
            parser.error(f"invalid --required-tag-count value: {value!r}; expected TAG=COUNT")
    required_difficulty_counts: Dict[str, int] = {}
    for value in args.required_difficulty_count:
        try:
            difficulty, raw_count = value.rsplit("=", 1)
            required_difficulty_counts[difficulty] = int(raw_count)
        except (ValueError, TypeError):
            parser.error(
                f"invalid --required-difficulty-count value: {value!r}; expected DIFFICULTY=COUNT"
            )
    report = validate_datasets(
        args.dataset,
        args.mode,
        expected_count=args.expected_count,
        required_tag_counts=required_tag_counts,
        required_routes=args.required_route,
        required_difficulty_counts=required_difficulty_counts,
        case_id_prefix=args.case_id_prefix,
        required_source=args.required_source,
        dedupe_reference_paths=args.dedupe_reference,
    )
    payload = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    print(payload, end="")
    return 0 if report["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
