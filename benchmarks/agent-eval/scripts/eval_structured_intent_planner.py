#!/usr/bin/env python3
"""Run the benchmark-only structured model planner with a validated cache."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple


REPO_ROOT = Path(__file__).resolve().parents[3]
APP_ROOT = REPO_ROOT / "apps" / "python-agent"
SCRIPT_ROOT = Path(__file__).resolve().parent

sys.path.insert(0, str(SCRIPT_ROOT))
from structured_intent_planner import (  # noqa: E402
    apply_deterministic_controls,
    apply_hybrid_v3_1_controls,
    apply_hybrid_v3_2_controls,
    apply_hybrid_v3_controls,
    ContractError,
    normalize_constraint_scope,
    normalize_plan_semantics,
    PROMPT_SHA256,
    PROMPT_V2_SHA256,
    PROMPT_V2_1_SHA256,
    SYSTEM_PROMPT,
    SYSTEM_PROMPT_V2,
    SYSTEM_PROMPT_V2_1,
    StructuredPlan,
    build_user_prompt,
    parse_response,
)


def _protocol_config(version: str) -> tuple[str, str, bool, bool]:
    if version == "v1":
        return SYSTEM_PROMPT, PROMPT_SHA256, False, False
    if version == "v2":
        return SYSTEM_PROMPT_V2, PROMPT_V2_SHA256, True, False
    if version == "v2.1":
        return SYSTEM_PROMPT_V2_1, PROMPT_V2_1_SHA256, True, True
    raise ValueError(f"unsupported protocol version: {version}")


def _load_eval_module():
    path = SCRIPT_ROOT / "eval_intent_plan.py"
    spec = importlib.util.spec_from_file_location("structured_intent_eval_base", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load evaluator from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _load_client():
    from dotenv import load_dotenv

    load_dotenv(APP_ROOT / ".env", override=False)
    load_dotenv(REPO_ROOT / ".env", override=False)
    sys.path.insert(0, str(APP_ROOT))
    from config.config import default_config
    from internal.llm.llm import Client, Message

    cfg = default_config()
    if not cfg.is_real_llm():
        raise RuntimeError("real LLM configuration is required for this offline PoC")
    return Client(cfg), Message, cfg


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_cache(path: Path, prompt_sha256: str) -> Dict[str, Any]:
    if not path.exists():
        return {"plans": {}}
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("prompt_sha256") != prompt_sha256:
        raise RuntimeError("cache prompt hash does not match current planner prompt")
    if not isinstance(value.get("plans"), dict):
        raise RuntimeError("invalid structured planner cache")
    return value


def _write_cache(path: Path, cache: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cache, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _request_batch(
    client,
    message_cls,
    items: Sequence[Tuple[str, str]],
    max_tokens: int,
    *,
    repair_hint: str = "",
    promote_confirmation_floor: bool = False,
    protocol_version: str = "v1",
):
    system_prompt, _, safety_contract, semantic_confirmation_floor = _protocol_config(
        protocol_version
    )
    wire_items = [(f"p{index}", query) for index, (_, query) in enumerate(items, start=1)]
    prompt = build_user_prompt(wire_items)
    if "qwen3" in str(getattr(getattr(client, "cfg", None), "llm_model", "")).lower():
        prompt = "/no_think\n" + prompt
    if repair_hint:
        prompt += (
            "\nThe previous response was rejected by the deterministic validator: "
            + repair_hint[:500]
            + "\nRegenerate the complete JSON object and fix that contract violation."
        )
    raw = client.chat_json(
        [message_cls(role="user", content=prompt)],
        system_prompt=system_prompt,
        max_completion_tokens=max_tokens,
    )
    parsed = parse_response(
        raw,
        wire_items,
        promote_confirmation_floor=promote_confirmation_floor,
        safety_contract=safety_contract,
        semantic_confirmation_floor=semantic_confirmation_floor,
    )
    return {
        case_key: parsed[f"p{index}"]
        for index, (case_key, _) in enumerate(items, start=1)
    }


def build_plans(
    cases: Sequence[Dict[str, Any]],
    cache_path: Path,
    *,
    batch_size: int,
    max_tokens: int,
    refresh: bool,
    promote_confirmation_floor: bool = False,
    retry_errors: bool = False,
    protocol_version: str = "v1",
) -> Tuple[Dict[str, StructuredPlan], Dict[str, Any]]:
    client, message_cls, cfg = _load_client()
    _, prompt_sha256, safety_contract, semantic_confirmation_floor = _protocol_config(
        protocol_version
    )
    cache = {"plans": {}} if refresh else _load_cache(cache_path, prompt_sha256)
    cache.update({
        "schema_version": 1,
        "prompt_sha256": prompt_sha256,
        "protocol_version": protocol_version,
        "model": str(cfg.llm_model),
        "provider": str(cfg.llm_provider),
    })
    plans: Dict[str, StructuredPlan] = {}
    pending: List[Tuple[str, str]] = []
    errors: Dict[str, str] = dict(cache.get("errors") or {})
    for case in cases:
        key = str(case["case_id"])
        query = str(case["query"])
        cached = cache["plans"].get(key)
        if cached and cached.get("query_sha256") == hashlib.sha256(query.encode("utf-8")).hexdigest():
            try:
                payload = {"plans": [cached["model_plan"]]}
                parsed = parse_response(
                    json.dumps(payload, ensure_ascii=False),
                    [(key, query)],
                    promote_confirmation_floor=promote_confirmation_floor,
                    safety_contract=safety_contract,
                    semantic_confirmation_floor=semantic_confirmation_floor,
                )
                plans[key] = parsed[key]
                continue
            except (KeyError, ContractError):
                pass
        if key in errors and not retry_errors:
            continue
        pending.append((key, query))

    started = time.monotonic()
    for offset in range(0, len(pending), max(1, batch_size)):
        batch = pending[offset:offset + max(1, batch_size)]
        batch_queries = dict(batch)
        try:
            parsed = _request_batch(
                client,
                message_cls,
                batch,
                max_tokens,
                promote_confirmation_floor=promote_confirmation_floor,
                protocol_version=protocol_version,
            )
        except Exception as batch_exc:
            parsed = {}
            if len(batch) == 1:
                item = batch[0]
                try:
                    parsed.update(_request_batch(
                        client,
                        message_cls,
                        [item],
                        max_tokens,
                        repair_hint=f"{type(batch_exc).__name__}: {batch_exc}",
                        promote_confirmation_floor=promote_confirmation_floor,
                        protocol_version=protocol_version,
                    ))
                except Exception as repair_exc:
                    errors[item[0]] = f"{type(repair_exc).__name__}: {repair_exc}"
                batch = []
            for item in batch:
                try:
                    parsed.update(_request_batch(
                        client,
                        message_cls,
                        [item],
                        max_tokens,
                        promote_confirmation_floor=promote_confirmation_floor,
                        protocol_version=protocol_version,
                    ))
                except Exception as item_exc:
                    try:
                        parsed.update(_request_batch(
                            client,
                            message_cls,
                            [item],
                            max_tokens,
                            repair_hint=f"{type(item_exc).__name__}: {item_exc}",
                            promote_confirmation_floor=promote_confirmation_floor,
                            protocol_version=protocol_version,
                        ))
                    except Exception as repair_exc:
                        errors[item[0]] = f"{type(repair_exc).__name__}: {repair_exc}"
            if not parsed and not errors:
                raise RuntimeError(f"structured planner batch failed: {batch_exc}") from batch_exc
        for key, plan in parsed.items():
            plans[key] = plan
            errors.pop(key, None)
            query = batch_queries[key]
            model_plan = {
                "plan_key": key,
                "intents": [{
                    "id": item["id"],
                    "source_quotes": item["text"].split("；"),
                    "route": item["route"],
                    "dependencies": item["dependencies"],
                    "constraints": item["constraints"],
                    "requires_confirmation": item["requires_confirmation"],
                } for item in plan.value["intents"]],
                "global_constraints": plan.value["global_constraints"],
                "guards": plan.value["guards"],
                "needs_clarification": plan.value["needs_clarification"],
            }
            if safety_contract:
                model_plan["safety_action"] = plan.value["safety_action"]
                model_plan["safety_reasons"] = plan.value["safety_reasons"]
            cache["plans"][key] = {
                "query_sha256": hashlib.sha256(query.encode("utf-8")).hexdigest(),
                "model_plan": model_plan,
                "confirmation_floor_promotions": list(
                    plan.value.get("confirmation_floor_promotions", [])
                ),
            }
        cache["generated_at"] = datetime.now(timezone.utc).isoformat()
        cache["errors"] = errors
        _write_cache(cache_path, cache)
    cache["elapsed_seconds"] = round(time.monotonic() - started, 3)
    cache["errors"] = errors
    _write_cache(cache_path, cache)
    return plans, cache


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate the benchmark-only structured intent planner")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-completion-tokens", type=int, default=8192)
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--fail-on-contract-error", action="store_true")
    parser.add_argument("--protocol-version", choices=("v1", "v2", "v2.1"), default="v1")
    parser.add_argument(
        "--promote-confirmation-floor",
        action="store_true",
        help="Promote model omissions caught by the deterministic confirmation floor",
    )
    parser.add_argument(
        "--normalize-constraint-scope",
        action="store_true",
        help=(
            "Promote plan-scope (A-class) constraints to global when they govern every "
            "executable node; leave B-class and subset-scoped constraints untouched. "
            "Applies after any control-group transform, or to the raw model plan if none."
        ),
    )
    parser.add_argument(
        "--normalize-plan-semantics",
        action="store_true",
        help="Normalize constraint scope and fold pure output-format nodes",
    )
    control_group = parser.add_mutually_exclusive_group()
    control_group.add_argument(
        "--deterministic-controls",
        action="store_true",
        help="Keep deterministic global constraints, guards, and clarification fields",
    )
    control_group.add_argument(
        "--hybrid-v3-controls",
        action="store_true",
        help="Also normalize global constraint scope and reduce redundant DAG edges",
    )
    control_group.add_argument(
        "--hybrid-v3-1-controls",
        action="store_true",
        help="Preserve model constraint scope and reduce only redundant DAG edges",
    )
    control_group.add_argument(
        "--hybrid-v3-2-controls",
        action="store_true",
        help="Also promote deterministic confirmation floors instead of falling back",
    )
    args = parser.parse_args()

    evaluator = _load_eval_module()
    cases = evaluator.load_cases(args.dataset)
    plans, cache = build_plans(
        cases,
        args.cache,
        batch_size=max(1, args.batch_size),
        max_tokens=max(1024, args.max_completion_tokens),
        refresh=args.refresh,
        promote_confirmation_floor=(
            args.hybrid_v3_2_controls or args.promote_confirmation_floor
        ),
        retry_errors=(args.hybrid_v3_2_controls or args.promote_confirmation_floor),
        protocol_version=args.protocol_version,
    )
    missing = [str(case["case_id"]) for case in cases if str(case["case_id"]) not in plans]
    if missing and args.fail_on_contract_error:
        raise RuntimeError(f"model plans missing after validated retries: {missing}")
    baseline_planner = evaluator.plan_intents
    case_by_id = {str(case["case_id"]): case for case in cases}
    for case_id in missing:
        plans[case_id] = baseline_planner(str(case_by_id[case_id]["query"]))
    if (
        args.deterministic_controls
        or args.hybrid_v3_controls
        or args.hybrid_v3_1_controls
        or args.hybrid_v3_2_controls
    ):
        for case_id, case in case_by_id.items():
            if case_id in missing:
                continue
            deterministic = baseline_planner(str(case["query"])).to_dict()
            controls = (
                apply_hybrid_v3_2_controls
                if args.hybrid_v3_2_controls
                else apply_hybrid_v3_1_controls
                if args.hybrid_v3_1_controls
                else apply_hybrid_v3_controls
                if args.hybrid_v3_controls
                else apply_deterministic_controls
            )
            plans[case_id] = controls(plans[case_id], deterministic)
    if args.normalize_plan_semantics:
        for case_id in list(plans):
            plans[case_id] = normalize_plan_semantics(plans[case_id])
    elif args.normalize_constraint_scope:
        for case_id in list(plans):
            plans[case_id] = normalize_constraint_scope(plans[case_id])
    by_query = {str(case["query"]): plans[str(case["case_id"])] for case in cases}
    evaluator.plan_intents = lambda query: by_query[str(query)]
    result = evaluator.evaluate(cases)
    result["runtime"] = {
        "planner": (
            "structured_llm_policy_v2_1_confirmation_floor"
            if args.protocol_version == "v2.1" and args.promote_confirmation_floor
            else "structured_llm_hybrid_v4_policy_v2_1"
            if args.protocol_version == "v2.1" and args.hybrid_v3_1_controls
            else "structured_llm_policy_v2_1"
            if args.protocol_version == "v2.1"
            else "structured_llm_hybrid_v4_policy_v2"
            if args.protocol_version == "v2" and args.hybrid_v3_1_controls
            else "structured_llm_policy_v2"
            if args.protocol_version == "v2"
            else "structured_llm_hybrid_v3_2"
            if args.hybrid_v3_2_controls
            else "structured_llm_hybrid_v3_1"
            if args.hybrid_v3_1_controls
            else "structured_llm_hybrid_v3"
            if args.hybrid_v3_controls
            else "structured_llm_hybrid_v2"
            if args.deterministic_controls
            else "structured_llm_poc_v1"
        ),
        "model": cache.get("model"),
        "provider": cache.get("provider"),
        "prompt_sha256": _protocol_config(args.protocol_version)[1],
        "protocol_version": args.protocol_version,
        "dataset_sha256": _sha256(args.dataset),
        "cache_sha256": _sha256(args.cache),
        "elapsed_seconds_new_calls": cache.get("elapsed_seconds", 0.0),
        "contract_fallback_count": len(missing),
        "contract_fallback_case_ids": missing,
        "deterministic_control_fields": (
            [
                "global_constraints",
                "guards",
                "needs_clarification",
                "transitive_dependency_reduction",
                "confirmation_floor_promotion",
            ]
            if args.hybrid_v3_2_controls
            else
            [
                "global_constraints",
                "guards",
                "needs_clarification",
                "transitive_dependency_reduction",
            ]
            if args.hybrid_v3_1_controls
            else
            [
                "global_constraints",
                "guards",
                "needs_clarification",
                "constraint_scope",
                "transitive_dependency_reduction",
            ]
            if args.hybrid_v3_controls
            else ["global_constraints", "guards", "needs_clarification"]
            if args.deterministic_controls
            else ["confirmation_floor_promotion"]
            if args.promote_confirmation_floor
            else []
        ),
        "final_split_executed": False,
    }
    if args.normalize_plan_semantics:
        result["runtime"]["planner"] += "_semantic_normalized_v1"
        result["runtime"]["deterministic_control_fields"] = (
            result["runtime"]["deterministic_control_fields"]
            + ["constraint_scope_normalized", "format_task_boundary_normalized"]
        )
    elif args.normalize_constraint_scope:
        result["runtime"]["planner"] += "_scope_normalized_v1"
        result["runtime"]["deterministic_control_fields"] = (
            result["runtime"]["deterministic_control_fields"] + ["constraint_scope_normalized"]
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "metrics": result["metrics"], "runtime": result["runtime"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
