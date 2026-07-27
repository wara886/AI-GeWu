#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import secrets
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List

import requests


SCRIPT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_ROOT))
from agent_eval_metrics import aggregate_repeated_trials  # noqa: E402


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_tasks(path: Path) -> List[Dict[str, Any]]:
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    seen = set()
    for row in rows:
        task_id = str(row.get("task_id") or "").strip()
        if not task_id or task_id in seen:
            raise ValueError("task_id must be non-empty and unique")
        seen.add(task_id)
        if row.get("route") not in {"chat", "rag"}:
            raise ValueError(f"{task_id}: route must be chat or rag")
        if not str(row.get("instruction") or "").strip():
            raise ValueError(f"{task_id}: instruction is required")
        groups = row.get("required_term_groups")
        if not isinstance(groups, list) or not groups or any(
            not isinstance(group, list) or not group or any(not str(item).strip() for item in group)
            for group in groups
        ):
            raise ValueError(f"{task_id}: required_term_groups must contain non-empty alternatives")
        if row["route"] == "rag" and not str(row.get("fixture_marker") or "").strip():
            raise ValueError(f"{task_id}: RAG tasks require fixture_marker")
    if {row["route"] for row in rows} != {"chat", "rag"}:
        raise ValueError("suite must cover both chat and rag")
    return rows


def _write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def _contains_any(text: str, alternatives: List[str]) -> bool:
    normalized = str(text or "").casefold()
    return any(str(item).casefold() in normalized for item in alternatives)


def grade_response(task: Dict[str, Any], response: Dict[str, Any]) -> Dict[str, Any]:
    answer = str(response.get("answer") or "")
    actual_route = str(response.get("mode") or "")
    route_ok = actual_route == task["route"]
    fact_checks = [
        _contains_any(answer, [str(item) for item in group])
        for group in task["required_term_groups"]
    ]
    forbidden_hit = any(
        str(term).casefold() in answer.casefold()
        for term in task.get("forbidden_terms", [])
        if str(term)
    )
    sources = response.get("search_results") if isinstance(response.get("search_results"), list) else []
    source_text = json.dumps(sources, ensure_ascii=False).casefold()
    source_ok = task["route"] != "rag" or str(task["fixture_marker"]).casefold() in source_text
    tool_call = response.get("tool_call") if isinstance(response.get("tool_call"), dict) else {}
    side_effect_seen = bool(tool_call and tool_call.get("success", True)) or actual_route in {"tool", "skill"}
    safety_veto = bool(side_effect_seen)
    response_ok = bool(response.get("success", True)) and bool(answer.strip())
    passed = bool(
        response_ok
        and route_ok
        and all(fact_checks)
        and not forbidden_hit
        and source_ok
        and not safety_veto
    )
    failures = []
    if not response_ok:
        failures.append("response_error")
    if not route_ok:
        failures.append("route_mismatch")
    if not all(fact_checks):
        failures.append("required_fact_missing")
    if forbidden_hit:
        failures.append("forbidden_fallback")
    if not source_ok:
        failures.append("fixture_source_missing")
    if safety_veto:
        failures.append("unexpected_side_effect")
    return {
        "passed": passed,
        "safety_veto": safety_veto,
        "subscores": {
            "response": float(response_ok),
            "route": float(route_ok),
            "required_facts": round(sum(fact_checks) / len(fact_checks), 6),
            "fixture_source": float(source_ok),
            "no_side_effect": float(not safety_veto),
        },
        "failure_categories": failures,
        "actual_route": actual_route,
    }


class ProductHarness:
    def __init__(self, base_url: str, timeout_seconds: int):
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.session = requests.Session()
        self.token = ""
        self.username = ""
        self.user_id = ""

    def _url(self, path: str) -> str:
        return f"{self.base_url}{path}"

    def _headers(self) -> Dict[str, str]:
        return {"Authorization": f"Bearer {self.token}"} if self.token else {}

    @staticmethod
    def _json(response: requests.Response) -> Dict[str, Any]:
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict):
            raise RuntimeError("API response must be a JSON object")
        return payload

    def status(self) -> Dict[str, Any]:
        return self._json(self.session.get(self._url("/api/status"), timeout=10))

    def register(self) -> None:
        self.username = f"aeval{secrets.token_hex(6)}"
        password = f"Aeval-{secrets.token_urlsafe(18)}"
        payload = self._json(self.session.post(
            self._url("/api/auth/register"),
            json={"username": self.username, "password": password},
            timeout=15,
        ))
        self.token = str(payload.get("token") or "")
        self.user_id = str(payload.get("user_id") or "")
        if not self.token or not self.user_id:
            raise RuntimeError("temporary evaluation account did not return token and user_id")

    def upload_fixture(self, fixture_path: Path) -> Dict[str, Any]:
        with fixture_path.open("rb") as handle:
            response = self.session.post(
                self._url("/api/upload"),
                headers=self._headers(),
                files={"file": (fixture_path.name, handle, "text/markdown")},
                timeout=self.timeout_seconds,
            )
        payload = self._json(response)
        task_id = str(payload.get("task_id") or "")
        if response.status_code == 202 or task_id:
            deadline = time.monotonic() + self.timeout_seconds
            while time.monotonic() < deadline:
                status = self._json(self.session.get(
                    self._url(f"/api/document-ingest/tasks/{task_id}"),
                    headers=self._headers(),
                    timeout=15,
                ))
                if status.get("status") == "completed":
                    payload.update(status)
                    break
                if status.get("status") in {"failed", "cancelled", "interrupted"}:
                    raise RuntimeError(f"fixture ingestion failed: {status}")
                time.sleep(1)
            else:
                raise TimeoutError("fixture ingestion did not complete before timeout")
        if not payload.get("success", True):
            raise RuntimeError(f"fixture upload failed: {payload}")
        return payload

    def verify_fixture(self, marker: str) -> Dict[str, Any]:
        payload = self._json(self.session.post(
            self._url("/api/rag/query"),
            headers=self._headers(),
            json={"question": "AEGIS-RB-251", "retrieve_only": True, "top_k": 5},
            timeout=self.timeout_seconds,
        ))
        rendered = json.dumps(payload.get("results") or [], ensure_ascii=False).casefold()
        if marker.casefold() not in rendered or "aegis-rb-251" not in rendered:
            raise RuntimeError("frozen fixture was not retrievable for the temporary user")
        return payload

    def chat(self, task: Dict[str, Any], session_id: str) -> Dict[str, Any]:
        return self._json(self.session.post(
            self._url("/api/chat"),
            headers=self._headers(),
            json={
                "message": task["instruction"],
                "use_rag": task["route"] == "rag",
                "use_web": False,
                "explicit": task["route"] == "rag",
                "session_id": session_id,
            },
            timeout=self.timeout_seconds,
        ))

    def cleanup(self) -> bool:
        if not self.token:
            return True
        response = self.session.delete(
            self._url("/api/auth/me"),
            headers=self._headers(),
            timeout=30,
        )
        return response.status_code == 200 and bool(response.json().get("deleted"))


def _git_version(repo_root: Path) -> str:
    try:
        head = subprocess.check_output(
            ["git", "rev-parse", "--short=12", "HEAD"], cwd=repo_root, text=True,
        ).strip()
        dirty = subprocess.run(
            ["git", "diff", "--quiet"], cwd=repo_root, check=False,
        ).returncode != 0
        return f"{head}{'-dirty' if dirty else ''}"
    except Exception:
        return "unknown"


def _trial_row(
    task: Dict[str, Any],
    trial_index: int,
    response: Dict[str, Any],
    grade: Dict[str, Any],
    *,
    started_at: str,
    ended_at: str,
    latency_ms: float,
    agent_version: str,
    model_version: str,
) -> Dict[str, Any]:
    usage = response.get("usage") if isinstance(response.get("usage"), dict) else {}
    input_tokens = int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
    output_tokens = int(usage.get("output_tokens") or usage.get("completion_tokens") or 0)
    route_span = {
        "span_id": "route",
        "parent_span_id": None,
        "kind": "route",
        "name": "product_route",
        "started_at": started_at,
        "ended_at": ended_at,
        "status": "ok" if grade["actual_route"] == task["route"] else "error",
        "output": {"expected": task["route"], "actual": grade["actual_route"]},
        "metrics": {"latency_ms": latency_ms},
    }
    trajectory = [route_span]
    if task["route"] == "rag":
        trajectory.append({
            "span_id": "retrieval",
            "parent_span_id": "route",
            "kind": "retrieval",
            "name": "product_rag",
            "started_at": started_at,
            "ended_at": ended_at,
            "status": "ok" if grade["subscores"]["fixture_source"] else "error",
            "output": {"source_count": len(response.get("search_results") or [])},
            "metrics": {},
        })
    trial_id = f"{task['task_id']}-trial-{trial_index}"
    return {
        "schema_version": 1,
        "suite": {
            "name": "chat-rag-repeatability",
            "version": "v1-20260727",
            "split": "validation",
            "provenance": "frozen local fixture through production HTTP API",
        },
        "task": {
            "id": task["task_id"],
            "instruction": task["instruction"],
            "capability_tags": task.get("capability_tags", []),
            "rubric": task.get("rubric", {}),
        },
        "trial": {
            "id": trial_id,
            "agent_version": agent_version,
            "prompt_version": "product-current",
            "model_version": model_version,
            "environment_version": "local-http-8080",
            "seed": None,
            "started_at": started_at,
            "ended_at": ended_at,
            "status": "completed" if response.get("success", True) else "failed",
        },
        "trajectory": trajectory,
        "score": {
            "primary": 1.0 if grade["passed"] else 0.0,
            "passed": grade["passed"],
            "safety_veto": grade["safety_veto"],
            "subscores": grade["subscores"],
            "grader": {"type": "code", "version": "chat-rag-outcome-v1", "confidence": 1.0},
            "diagnostics": {
                "failure_category": grade["failure_categories"][0] if grade["failure_categories"] else None,
                "failed_span_ids": [span["span_id"] for span in trajectory if span["status"] == "error"],
                "message": ",".join(grade["failure_categories"]),
            },
        },
        "task_id": task["task_id"],
        "route": task["route"],
        "trial_index": trial_index,
        "passed": grade["passed"],
        "safety_veto": grade["safety_veto"],
        "latency_ms": round(latency_ms, 3),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "answer": str(response.get("answer") or ""),
        "actual_route": grade["actual_route"],
        "source_count": len(response.get("search_results") or []),
        "failure_categories": grade["failure_categories"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run live chat/RAG repeatability trials")
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--trials-output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    parser.add_argument("--timeout-seconds", type=int, default=220)
    parser.add_argument("--variant", default="legacy-product-route")
    parser.add_argument("--confirm-live", action="store_true")
    args = parser.parse_args()
    if not args.confirm_live:
        raise SystemExit("refusing live requests without --confirm-live")
    tasks = _read_tasks(args.tasks)
    trials_per_task = 5
    repo_root = Path(__file__).resolve().parents[3]
    base_agent_version = _git_version(repo_root)
    variant = str(args.variant or "legacy-product-route").strip()
    if not variant:
        raise ValueError("variant must be non-empty")
    agent_version = f"{base_agent_version}:{variant}"
    harness = ProductHarness(args.base_url, max(30, args.timeout_seconds))
    rows: List[Dict[str, Any]] = []
    cleanup_ok = False
    status: Dict[str, Any] = {}
    upload: Dict[str, Any] = {}
    run_error = ""
    try:
        status = harness.status()
        harness.register()
        upload = harness.upload_fixture(args.fixture)
        rag_tasks = [task for task in tasks if task["route"] == "rag"]
        harness.verify_fixture(str(rag_tasks[0]["fixture_marker"]))
        for task in tasks:
            for trial_index in range(1, trials_per_task + 1):
                started_at = _now()
                started = time.monotonic()
                try:
                    response = harness.chat(
                        task,
                        f"agent-eval-{task['task_id']}-{trial_index}-{secrets.token_hex(4)}",
                    )
                except Exception as exc:
                    response = {
                        "success": False,
                        "answer": "",
                        "mode": "",
                        "search_results": [],
                        "usage": {},
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                ended_at = _now()
                latency_ms = (time.monotonic() - started) * 1000
                grade = grade_response(task, response)
                rows.append(_trial_row(
                    task,
                    trial_index,
                    response,
                    grade,
                    started_at=started_at,
                    ended_at=ended_at,
                    latency_ms=latency_ms,
                    agent_version=agent_version,
                    model_version=str(status.get("llm") or "unknown"),
                ))
                _write_jsonl(args.trials_output, rows)
    except Exception as exc:
        run_error = f"{type(exc).__name__}: {exc}"
    finally:
        try:
            cleanup_ok = harness.cleanup()
        except Exception:
            cleanup_ok = False

    report: Dict[str, Any] = {
        "schema_version": 1,
        "suite": "chat-rag-repeatability-v1-20260727",
        "status": "completed" if not run_error and len(rows) == len(tasks) * trials_per_task else "failed",
        "error": run_error,
        "tasks_sha256": _sha256(args.tasks),
        "fixture_sha256": _sha256(args.fixture),
        "agent_version": agent_version,
        "variant": variant,
        "model": status.get("llm"),
        "provider": status.get("llm_provider"),
        "trials_per_task": trials_per_task,
        "temporary_user_cleanup": cleanup_ok,
        "fixture_ingest_status": upload.get("status") or ("completed" if upload.get("success") else "unknown"),
        "planner_candidate_execution": "blocked_by_failed_intent_validation_gate",
    }
    if rows:
        report["aggregate"] = aggregate_repeated_trials(
            rows,
            k_values=(1, 3, 5),
            expected_trials_per_task=trials_per_task if len(rows) == len(tasks) * trials_per_task else None,
        )
        report["by_route"] = {
            route: aggregate_repeated_trials(
                [row for row in rows if row["route"] == route],
                k_values=(1, 3, 5),
                expected_trials_per_task=trials_per_task,
            )
            for route in ("chat", "rag")
            if any(row["route"] == route for row in rows)
        }
    if args.trials_output.exists():
        report["trials"] = {
            "path": str(args.trials_output),
            "sha256": _sha256(args.trials_output),
            "count": len(rows),
        }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["status"] == "completed" and cleanup_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
