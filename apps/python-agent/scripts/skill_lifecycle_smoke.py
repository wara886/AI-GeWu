#!/usr/bin/env python3
"""Verify all project Skills through real chat progressive-disclosure traces."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple
from urllib import error, parse, request


SKILLS = (
    {
        "id": "paper-daily-digest",
        "query": "请预演论文日报，说明今天会生成什么，但不要联网或真正下载论文。",
    },
    {
        "id": "scientific-brainstorming",
        "query": "请做科研选题与创新推演，生成可证伪的 Agent 研究假设。",
    },
    {
        "id": "literature-review",
        "query": "请做结构化文献综述并建立证据矩阵。",
    },
    {
        "id": "scientific-visualization",
        "query": "请设计科研图表与论文图片排版。",
    },
)
USER_ID = "skill_lifecycle_smoke"


def _url(base_url: str, path: str) -> str:
    return base_url.rstrip("/") + path


def _request_json(
    base_url: str,
    method: str,
    path: str,
    *,
    payload: Dict[str, Any] | None = None,
    timeout: float = 240.0,
) -> Tuple[int, Dict[str, Any]]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    headers = {"Accept": "application/json"}
    if body is not None:
        headers["Content-Type"] = "application/json"
    req = request.Request(_url(base_url, path), data=body, headers=headers, method=method)
    with request.urlopen(req, timeout=timeout) as response:
        return response.status, json.loads(response.read().decode("utf-8") or "{}")


def _post(base_url: str, path: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    _code, data = _request_json(base_url, "POST", f"{path}?user_id={parse.quote(USER_ID)}", payload=payload)
    return data


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def _installed(base_url: str) -> Dict[str, Dict[str, Any]]:
    _code, data = _request_json(base_url, "GET", f"/api/skills/installed?user_id={parse.quote(USER_ID)}")
    return {str(item.get("id")): item for item in data.get("skills") or []}


def _market(base_url: str) -> Dict[str, Dict[str, Any]]:
    _code, data = _request_json(base_url, "GET", f"/api/skills/marketplace?user_id={parse.quote(USER_ID)}")
    return {
        str(item.get("id")): item
        for section in ("featured", "github")
        for item in data.get(section) or []
    }


def _chat(base_url: str, query: str, user_id: str) -> Dict[str, Any]:
    _code, data = _request_json(base_url, "POST", "/api/chat", payload={
        "message": query,
        "explicit": True,
        "user_id": user_id,
        "intent_override": "chat",
        "intent_override_note": "Skill 生命周期真实调用验证",
    })
    return data


def run(base_url: str) -> Dict[str, Any]:
    started = time.monotonic()
    initial = _installed(base_url)
    market = _market(base_url)
    audit: List[Dict[str, Any]] = []
    user_id = USER_ID

    for case in SKILLS:
        skill_id = case["id"]
        item = market.get(skill_id) or {}
        _require(item.get("installable") is True, f"{skill_id} is not installable")
        _require(item.get("official") is True, f"{skill_id} is not a project Skill")
        _require(str(item.get("source_url") or "").startswith("https://github.com/"), f"{skill_id} source is not GitHub")

        _post(base_url, "/api/skills/install", {"skill_id": skill_id})
        _post(base_url, "/api/skills/toggle", {"skill_id": skill_id, "enabled": True})
        installed = _installed(base_url).get(skill_id) or {}
        local_path = Path(str(installed.get("local_path") or ""))
        _require(local_path.is_file(), f"{skill_id} local SKILL.md is missing")
        content = local_path.read_bytes()
        manifest_path = local_path.with_name("skill.json")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        _require(hashlib.sha256(content).hexdigest() == manifest.get("sha256"), f"{skill_id} SHA256 mismatch")

        active = _chat(base_url, case["query"], user_id)
        active_ids = {str(trace.get("id")) for trace in active.get("skill_traces") or []}
        _require(skill_id in active_ids, f"{skill_id} did not appear in the real chat trace")

        _post(base_url, "/api/skills/toggle", {"skill_id": skill_id, "enabled": False})

        audit.append({
            "id": skill_id,
            "source_url": item.get("source_url"),
            "source_ref": item.get("source_ref"),
            "local_path": str(local_path),
            "sha256": manifest.get("sha256"),
            "content_bytes": len(content),
            "active_trace": sorted(active_ids),
            "disabled_after_trace": True,
        })

    # Restore the exact pre-smoke installation state.
    for case in SKILLS:
        skill_id = case["id"]
        previous = initial.get(skill_id)
        if previous:
            _post(base_url, "/api/skills/install", {"skill_id": skill_id})
            _post(base_url, "/api/skills/toggle", {"skill_id": skill_id, "enabled": bool(previous.get("enabled", True))})
        else:
            before_uninstall = _installed(base_url).get(skill_id) or {}
            local_path = Path(str(before_uninstall.get("local_path") or ""))
            _post(base_url, "/api/skills/uninstall", {"skill_id": skill_id})
            if str(local_path):
                _require(not local_path.exists(), f"{skill_id} local files remain after uninstall")

    restored = _installed(base_url)
    for case in SKILLS:
        skill_id = case["id"]
        previous = initial.get(skill_id)
        if previous:
            _require(skill_id in restored, f"{skill_id} was not restored")
            _require(bool(restored[skill_id].get("enabled")) == bool(previous.get("enabled")), f"{skill_id} enabled state changed")
        else:
            _require(skill_id not in restored, f"{skill_id} should have been uninstalled")

    return {
        "status": "passed",
        "duration_ms": int((time.monotonic() - started) * 1000),
        "skills": audit,
        "restored_initial_state": True,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    parser.add_argument("--output", default="results/skill_lifecycle_smoke.json")
    args = parser.parse_args()
    output = Path(args.output)
    if not output.is_absolute():
        output = (Path(__file__).resolve().parents[1] / output).resolve()
    try:
        result = run(args.base_url)
    except (AssertionError, error.HTTPError, error.URLError, OSError, TimeoutError, ValueError) as exc:
        print(f"SKILL_LIFECYCLE_FAIL {exc}", file=sys.stderr)
        return 1
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SKILL_LIFECYCLE_OK " + json.dumps(result, ensure_ascii=False, sort_keys=True))
    print(f"output={output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
