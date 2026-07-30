#!/usr/bin/env python3
"""Exercise the real client API paths used for release acceptance."""

from __future__ import annotations

import argparse
import json
import secrets
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple
from urllib import error, request


DEFAULT_BASE_URL = "http://127.0.0.1:8080"


def _url(base_url: str, path: str) -> str:
    return base_url.rstrip("/") + path


def _request_json(
    base_url: str,
    method: str,
    path: str,
    *,
    payload: Dict[str, Any] | None = None,
    data: bytes | None = None,
    headers: Dict[str, str] | None = None,
    timeout: float = 240.0,
) -> Tuple[int, Dict[str, Any]]:
    body = data
    actual_headers = {"Accept": "application/json", **(headers or {})}
    if payload is not None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        actual_headers["Content-Type"] = "application/json"
    req = request.Request(_url(base_url, path), data=body, headers=actual_headers, method=method)
    with request.urlopen(req, timeout=timeout) as response:
        return response.status, json.loads(response.read().decode("utf-8") or "{}")


def _multipart_markdown(filename: str, content: str) -> Tuple[bytes, str]:
    boundary = "----agi-saber-" + uuid.uuid4().hex
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
        "Content-Type: text/markdown; charset=utf-8\r\n\r\n"
        f"{content}\r\n"
        f"--{boundary}--\r\n"
    ).encode("utf-8")
    return body, f"multipart/form-data; boundary={boundary}"


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def _authenticate(base_url: str, username: str, password: str) -> Tuple[str, str]:
    credentials = {"username": username, "password": password}
    try:
        code, response = _request_json(base_url, "POST", "/api/auth/login", payload=credentials)
    except error.HTTPError as exc:
        code, response = exc.code, {}
    if code != 200:
        code, response = _request_json(base_url, "POST", "/api/auth/register", payload=credentials)
    token = str(response.get("token") or "")
    user_id = str(response.get("user_id") or "")
    _require(code == 200 and token and user_id, f"authentication failed for {username}")
    return token, user_id


def _contains(text: str, *terms: str) -> bool:
    lowered = str(text or "").lower()
    return all(term.lower() in lowered for term in terms)


def _looks_like_cooking_answer(text: str) -> bool:
    answer = str(text or "")
    cooking_terms = (
        "五花肉", "猪肉", "焯水", "切块", "炒糖色", "炖", "煮", "煸炒",
        "冰糖", "白糖", "酱油", "生抽", "老抽", "料酒", "收汁", "小火",
    )
    return len(answer) >= 20 and any(term in answer for term in cooking_terms)


def _contains_cmax_formula(text: str) -> bool:
    compact = "".join(str(text or "").lower().split())
    has_cmax = "cmax" in compact or "c_{\\max}" in compact or "c_\\max" in compact
    return has_cmax and "sin" in compact and ("theta" in compact or "接收半角" in compact)


def _model_unavailable(text: str) -> bool:
    answer = str(text or "")
    return "模型服务暂时不可用" in answer or "模拟 LLM 回复" in answer


class AcceptanceRun:
    def __init__(self, base_url: str, include_external: bool):
        self.base_url = base_url
        self.include_external = include_external
        self.checks: List[Dict[str, Any]] = []
        self.run_id = uuid.uuid4().hex[:10]
        self.uploaded_doc_id = ""
        self.upload_owner_token = ""
        self._tenants: List[Tuple[str, str]] = []
        self._primary: Tuple[str, str] | None = None

    def tenant(self, label: str) -> Tuple[str, str]:
        username = f"rel_{label[:5]}_{self.run_id}_{secrets.token_hex(3)}"
        token, user_id = _authenticate(self.base_url, username, secrets.token_urlsafe(24))
        self._tenants.append((token, user_id))
        return token, user_id

    def primary(self) -> Tuple[str, str]:
        if self._primary is None:
            self._primary = self.tenant("primary")
        return self._primary

    @staticmethod
    def auth_headers(token: str) -> Dict[str, str]:
        return {"Authorization": f"Bearer {token}"}

    def check(self, check_id: str, action: Callable[[], str]) -> None:
        started = time.monotonic()
        try:
            detail = action()
        except Exception as exc:
            self.checks.append({
                "id": check_id,
                "passed": False,
                "duration_ms": int((time.monotonic() - started) * 1000),
                "detail": str(exc)[:500],
            })
            return
        self.checks.append({
            "id": check_id,
            "passed": True,
            "duration_ms": int((time.monotonic() - started) * 1000),
            "detail": detail[:500],
        })

    def status_and_dependencies(self) -> str:
        code, status = _request_json(self.base_url, "GET", "/api/status")
        _require(code == 200 and status.get("status") == "running", "status endpoint is not running")
        disconnected = [
            name
            for name in ("postgresql", "milvus", "elasticsearch", "neo4j", "kafka")
            if status.get(name) != "connected"
        ]
        _require(not disconnected, f"dependencies disconnected: {disconnected}")
        sandbox = status.get("sandbox") or {}
        _require(sandbox.get("available") is True and sandbox.get("backend") == "docker", "Docker sandbox unavailable")
        vector = status.get("vector_search") or {}
        _require(vector.get("ready") is True, f"vector search not ready: {vector.get('reasons')}")
        return "all dependencies connected; Docker sandbox and vector search ready"

    def generic_chat(self) -> str:
        token, user_id = self.primary()
        code, data = _request_json(self.base_url, "POST", "/api/chat", payload={
            "message": "不用知识库，用一句话解释 Python 生成器的作用。",
            "explicit": True,
            "use_rag": False,
            "user_id": user_id,
        }, headers=self.auth_headers(token))
        _require(code == 200 and data.get("success") is True, "generic chat failed")
        _require(data.get("mode") == "chat", f"generic chat routed to {data.get('mode')}")
        _require(not _model_unavailable(data.get("answer", "")), "generic model provider unavailable")
        _require(_contains(data.get("answer", ""), "生成器"), "generic answer lost the requested topic")
        return f"mode=chat; answer_chars={len(data.get('answer') or '')}"

    def intent_and_learning_context(self) -> str:
        token, user_id = self.primary()
        _code, clarified = _request_json(self.base_url, "POST", "/api/chat", payload={
            "message": "帮我制定一个学习计划",
            "user_id": user_id,
        }, headers={"Authorization": f"Bearer {token}"})
        candidates = (clarified.get("intent_result") or {}).get("candidates") or []
        _require(clarified.get("mode") == "clarify" and len(candidates) == 3, "intent clarification did not expose three choices")
        _code, topic_plan = _request_json(self.base_url, "POST", "/api/chat", payload={
            "message": "Docker 和 K8s 怎么学？",
            "user_id": user_id,
        }, headers={"Authorization": f"Bearer {token}"})
        _require(topic_plan.get("mode") == "learning_plan", f"explicit learning topic routed to {topic_plan.get('mode')}")
        _code, plan = _request_json(self.base_url, "POST", "/api/chat", payload={
            "message": "那帮我制定一个三天学习计划",
            "use_rag": True,
            "intent_override": "learning_plan",
            "intent_override_note": "三天学习计划",
            "user_id": user_id,
        }, headers={"Authorization": f"Bearer {token}"})
        answer = plan.get("answer") or ""
        _require(plan.get("mode") == "learning_plan", f"learning plan routed to {plan.get('mode')}")
        _require(not _model_unavailable(answer), "learning-plan model provider unavailable")
        _require(_contains(answer, "Docker", "K8s"), "learning plan did not inherit Docker/K8s context")
        # A freshly reproduced environment intentionally starts with an empty
        # knowledge base. Context inheritance is mandatory; source presence is
        # reported but becomes a quality gate only after benchmark import.
        return f"three choices; explicit topic route; contextual plan sources={len(plan.get('search_results') or [])}"

    def rag_general_fallback(self) -> str:
        # Use a dedicated tenant so previous learning-plan context cannot turn
        # this into a continuation request. Topic switching is covered by a
        # separate conversation-routing suite.
        token, user_id = self.tenant("fallback")
        _code, data = _request_json(self.base_url, "POST", "/api/chat", payload={
            "message": "红烧肉怎么做？请简短回答。",
            "use_rag": True,
            "user_id": user_id,
        }, headers=self.auth_headers(token))
        diagnostics = data.get("rag_diagnostics") or {}
        answer = data.get("answer") or ""
        _require(diagnostics.get("fallback_to_chat") is True, "RAG miss did not fall back to the general model")
        _require(not _model_unavailable(answer), "general model provider unavailable")
        _require(_looks_like_cooking_answer(answer), "general fallback did not answer the cooking question")
        _require("不能可靠回答" not in answer and "知识库中未找到" not in answer, "product fallback still refused the request")
        return f"answer_source={diagnostics.get('answer_source')}; answer_chars={len(answer)}"

    def upload_and_rag(self) -> str:
        token, user_id = self.primary()
        marker = "SABER-ETENDUE-A1"
        title = f"release-optics-{self.run_id}.md"
        content = (
            f"Release marker {marker}. In a lossless passive non-imaging optical system, etendue is conserved. "
            "For a rotationally symmetric concentrator in air, the ideal maximum area concentration ratio is "
            "Cmax = 1 / sin(theta_a)^2, where theta_a is the acceptance half-angle."
        )
        body, content_type = _multipart_markdown(title, content)
        _code, uploaded = _request_json(
            self.base_url,
            "POST",
            "/api/upload",
            data=body,
            headers={"Content-Type": content_type, **self.auth_headers(token)},
        )
        _require(uploaded.get("success") is True and int(uploaded.get("chunk_count") or 0) > 0, "document upload failed")
        self.uploaded_doc_id = str(uploaded.get("doc_id") or "")
        self.upload_owner_token = token
        _require(bool(self.uploaded_doc_id), "upload response has no doc_id")

        _code, answer = _request_json(self.base_url, "POST", "/api/chat", payload={
            "message": f"根据刚上传的 {title}，Cmax 与 theta_a 的关系是什么？",
            "use_rag": True,
            "user_id": user_id,
        }, headers=self.auth_headers(token))
        sources = answer.get("search_results") or []
        _require(not _model_unavailable(answer.get("answer", "")), "uploaded-document model provider unavailable")
        _require(_contains_cmax_formula(answer.get("answer", "")), "uploaded formula was not answered")
        _require(any(item.get("title") == title for item in sources), "uploaded document is absent from sources")

        _code, documents = _request_json(
            self.base_url,
            "GET",
            "/api/uploaded-documents",
            headers=self.auth_headers(token),
        )
        owned = [item for item in documents.get("documents") or [] if str(item.get("doc_id")) == self.uploaded_doc_id]
        _require(owned and owned[0].get("title") == title, "uploaded document is absent from the owner's library")
        return f"doc_id={self.uploaded_doc_id}; chunks={uploaded.get('chunk_count')}; sources={len(sources)}"

    def memory_isolation(self) -> str:
        token_a, user_a = self.tenant("memory_a")
        token_b, user_b = self.tenant("memory_b")
        marker = "SABER-MEMORY-A1"
        _code, stored = _request_json(self.base_url, "POST", "/api/chat", payload={
            "message": f"请记住我的验收代号是 {marker}，只回复已记住。",
            "explicit": True,
            "user_id": user_a,
        }, headers={"Authorization": f"Bearer {token_a}"})
        _require(stored.get("success") is True and stored.get("mode") == "chat", "memory write request failed")
        deadline = time.monotonic() + 15
        memory_a: Dict[str, Any] = {}
        while time.monotonic() < deadline:
            _code, memory_a = _request_json(
                self.base_url,
                "GET",
                f"/api/memory?user_id={user_a}",
                headers={"Authorization": f"Bearer {token_a}"},
            )
            if int(memory_a.get("long_term_count") or 0) > 0 or marker in json.dumps(memory_a, ensure_ascii=False):
                break
            time.sleep(0.2)
        _code, memory_b = _request_json(
            self.base_url,
            "GET",
            f"/api/memory?user_id={user_b}",
            headers={"Authorization": f"Bearer {token_b}"},
        )
        _require(int(memory_a.get("long_term_count") or 0) > 0, "user A memory was not stored")
        _require(marker not in json.dumps(memory_b, ensure_ascii=False), "user A memory leaked into user B")
        return f"user_a_ltm={memory_a.get('long_term_count')}; user_b_ltm={memory_b.get('long_term_count')}"

    def multi_agent(self) -> str:
        token, user_id = self.primary()
        _code, data = _request_json(self.base_url, "POST", "/api/chat", payload={
            "message": "请用多智能体简要比较 Python 和 Go 的并发模型。",
            "explicit": True,
            "user_id": user_id,
        }, headers=self.auth_headers(token))
        answer = data.get("answer") or ""
        _require(data.get("mode") == "subagents", f"multi-agent request routed to {data.get('mode')}")
        _require(len(data.get("steps") or []) >= 3, "multi-agent request did not run all roles")
        _require(not _model_unavailable(answer), "multi-agent model provider unavailable")
        _require("多智能体结果" not in answer and "答复草稿" not in answer, "internal subagent labels leaked")
        return f"steps={len(data.get('steps') or [])}; answer_chars={len(answer)}"

    def external_tools(self) -> str:
        token, user_id = self.primary()
        tool_results = []
        for tool, expected_mode, message, required, extra in (
            ("get_weather", "tool", "杭州天气怎么样？", "杭州", {"use_rag": True}),
            ("search_web", "web", "帮我联网搜索 FastAPI 官方文档中的 Depends。", "FastAPI", {"use_rag": True}),
        ):
            _code, data = _request_json(self.base_url, "POST", "/api/chat", payload={
                "message": message,
                **extra,
                "user_id": user_id,
            }, headers=self.auth_headers(token))
            call = data.get("tool_call") or {}
            actual_mode = data.get("mode")
            _require(
                actual_mode == expected_mode and call.get("success") is True,
                (
                    f"{tool} failed: mode={actual_mode!r}, expected={expected_mode!r}, "
                    f"error_code={call.get('error_code')!r}, error={call.get('error')!r}"
                ),
            )
            _require(required.lower() in (data.get("answer") or "").lower(), f"{tool} answer lost expected topic")
            tool_results.append(tool)
        return "tools=" + ",".join(tool_results)

    def skill_catalog(self) -> str:
        _code, market = _request_json(self.base_url, "GET", "/api/skills/marketplace")
        skill_ids = {item.get("id") for section in ("featured", "github") for item in market.get(section) or []}
        expected = {
            "paper-daily-digest",
            "scientific-brainstorming",
            "literature-review",
            "scientific-visualization",
        }
        _require(expected.issubset(skill_ids), "SkillHub featured catalog incomplete")
        return f"catalog_skills={len(skill_ids)}"

    def cleanup(self) -> None:
        if self.uploaded_doc_id and self.upload_owner_token:
            try:
                _request_json(
                    self.base_url,
                    "DELETE",
                    f"/api/documents/{self.uploaded_doc_id}",
                    headers=self.auth_headers(self.upload_owner_token),
                    timeout=30,
                )
            except Exception:
                pass
        for token, _user_id in reversed(self._tenants):
            try:
                _request_json(
                    self.base_url,
                    "DELETE",
                    "/api/auth/me",
                    headers=self.auth_headers(token),
                    timeout=30,
                )
            except Exception:
                pass


def main() -> int:
    parser = argparse.ArgumentParser(description="Run full AI-GeWu release acceptance.")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--include-external", action="store_true", help="Test live weather and Tavily search.")
    parser.add_argument("--output", default="results/release_acceptance.json")
    args = parser.parse_args()

    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = (Path(__file__).resolve().parents[1] / output_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    run = AcceptanceRun(args.base_url, args.include_external)
    started = time.monotonic()
    try:
        run.check("dependencies", run.status_and_dependencies)
        run.check("generic_chat", run.generic_chat)
        run.check("intent_learning_context", run.intent_and_learning_context)
        run.check("rag_general_fallback", run.rag_general_fallback)
        run.check("upload_document_rag", run.upload_and_rag)
        run.check("memory_isolation", run.memory_isolation)
        run.check("multi_agent", run.multi_agent)
        run.check("skill_catalog", run.skill_catalog)
        if args.include_external:
            run.check("external_tools", run.external_tools)
    finally:
        run.cleanup()

    failed = [item for item in run.checks if not item["passed"]]
    report = {
        "schema_version": 1,
        "run_at": datetime.now(timezone.utc).isoformat(),
        "base_url": args.base_url,
        "include_external": bool(args.include_external),
        "status": "failed" if failed else "passed",
        "duration_ms": int((time.monotonic() - started) * 1000),
        "summary": {
            "checks": len(run.checks),
            "passed": len(run.checks) - len(failed),
            "failed": len(failed),
        },
        "checks": run.checks,
    }
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    for item in run.checks:
        label = "PASS" if item["passed"] else "FAIL"
        print(f"{label}\t{item['id']}\t{item['duration_ms']}ms\t{item['detail']}")
    print(f"output={output_path}")
    if failed:
        print(f"RELEASE_ACCEPTANCE_FAIL {len(failed)} checks failed", file=sys.stderr)
        return 1
    print("RELEASE_ACCEPTANCE_OK")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (AssertionError, error.HTTPError, error.URLError, OSError, TimeoutError, ValueError) as exc:
        print(f"RELEASE_ACCEPTANCE_FAIL {exc}", file=sys.stderr)
        raise SystemExit(1)
