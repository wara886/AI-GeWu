#!/usr/bin/env python3
"""Verify all project Skills through real chat progressive-disclosure traces."""

from __future__ import annotations

import argparse
import hashlib
import json
import secrets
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
def _url(base_url: str, path: str) -> str:
    return base_url.rstrip("/") + path


def _request_json(
    base_url: str,
    method: str,
    path: str,
    *,
    payload: Dict[str, Any] | None = None,
    token: str = "",
    timeout: float = 240.0,
) -> Tuple[int, Dict[str, Any]]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    headers = {"Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if body is not None:
        headers["Content-Type"] = "application/json"
    req = request.Request(_url(base_url, path), data=body, headers=headers, method=method)
    with request.urlopen(req, timeout=timeout) as response:
        return response.status, json.loads(response.read().decode("utf-8") or "{}")


def _post(base_url: str, path: str, payload: Dict[str, Any], *, token: str, user_id: str) -> Dict[str, Any]:
    _code, data = _request_json(
        base_url,
        "POST",
        f"{path}?user_id={parse.quote(user_id)}",
        payload=payload,
        token=token,
    )
    return data


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def _installed(base_url: str, *, token: str, user_id: str) -> Dict[str, Dict[str, Any]]:
    _code, data = _request_json(
        base_url,
        "GET",
        f"/api/skills/installed?user_id={parse.quote(user_id)}",
        token=token,
    )
    return {str(item.get("id")): item for item in data.get("skills") or []}


def _market(base_url: str, *, token: str, user_id: str) -> Dict[str, Dict[str, Any]]:
    _code, data = _request_json(
        base_url,
        "GET",
        f"/api/skills/marketplace?user_id={parse.quote(user_id)}",
        token=token,
    )
    return {
        str(item.get("id")): item
        for section in ("featured", "github")
        for item in data.get(section) or []
    }


def _chat(base_url: str, query: str, user_id: str, *, token: str) -> Dict[str, Any]:
    _code, data = _request_json(base_url, "POST", "/api/chat", payload={
        "message": query,
        "explicit": True,
        "user_id": user_id,
        "intent_override": "chat",
        "intent_override_note": "Skill 生命周期真实调用验证",
    }, token=token)
    return data


def run(base_url: str) -> Dict[str, Any]:
    started = time.monotonic()
    username = f"skill_smoke_{secrets.token_hex(6)}"
    password = secrets.token_urlsafe(24)
    _code, auth_data = _request_json(
        base_url,
        "POST",
        "/api/auth/register",
        payload={"username": username, "password": password},
    )
    token = str(auth_data.get("token") or "")
    user_id = str(auth_data.get("user_id") or "")
    _require(bool(token and user_id), "temporary smoke tenant registration failed")
    _installed(base_url, token=token, user_id=user_id)
    market = _market(base_url, token=token, user_id=user_id)
    audit: List[Dict[str, Any]] = []
    cleaned = False

    try:
        for case in SKILLS:
            skill_id = case["id"]
            item = market.get(skill_id) or {}
            _require(item.get("installable") is True, f"{skill_id} is not installable")
            _require(item.get("official") is True, f"{skill_id} is not a project Skill")
            _require(str(item.get("source_url") or "").startswith("https://github.com/"), f"{skill_id} source is not GitHub")

            _post(base_url, "/api/skills/install", {"skill_id": skill_id}, token=token, user_id=user_id)
            _post(base_url, "/api/skills/toggle", {"skill_id": skill_id, "enabled": True}, token=token, user_id=user_id)
            installed = _installed(base_url, token=token, user_id=user_id).get(skill_id) or {}
            local_path = Path(str(installed.get("local_path") or ""))
            _require(local_path.is_file(), f"{skill_id} local SKILL.md is missing")
            content = local_path.read_bytes()
            manifest_path = local_path.with_name("skill.json")
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            _require(hashlib.sha256(content).hexdigest() == manifest.get("sha256"), f"{skill_id} SHA256 mismatch")

            active = _chat(base_url, case["query"], user_id, token=token)
            active_ids = {str(trace.get("id")) for trace in active.get("skill_traces") or []}
            _require(skill_id in active_ids, f"{skill_id} did not appear in the real chat trace")

            _post(base_url, "/api/skills/toggle", {"skill_id": skill_id, "enabled": False}, token=token, user_id=user_id)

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

        restored = _installed(base_url, token=token, user_id=user_id)
        _require(bool(restored), "temporary tenant lost installed Skill state during smoke")
    finally:
        try:
            _code, deleted = _request_json(base_url, "DELETE", "/api/auth/me", token=token)
            cleaned = bool(deleted.get("deleted"))
        except Exception:
            cleaned = False
    _require(cleaned, "temporary smoke tenant cleanup failed")

    return {
        "status": "passed",
        "duration_ms": int((time.monotonic() - started) * 1000),
        "skills": audit,
        "temporary_tenant_cleaned": cleaned,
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
