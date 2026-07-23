#!/usr/bin/env python3
"""Run an evidence-to-calculation-to-report research workflow via client APIs."""

from __future__ import annotations

import argparse
import ast
import json
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple
from urllib import error, request


APP_ROOT = Path(__file__).resolve().parents[1]
SOURCE_PATH = APP_ROOT / "data" / "demo" / "non_imaging_optics_cpc.md"
REPORT_TITLE = "CPC Ideal Concentration Research Report"
REPORT_SOURCE = "agi_saber_research_workflow"
AUTH_TOKEN = ""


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
    if AUTH_TOKEN:
        actual_headers["Authorization"] = f"Bearer {AUTH_TOKEN}"
    if payload is not None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        actual_headers["Content-Type"] = "application/json"
    req = request.Request(_url(base_url, path), data=body, headers=actual_headers, method=method)
    try:
        with request.urlopen(req, timeout=timeout) as response:
            return response.status, json.loads(response.read().decode("utf-8") or "{}")
    except error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        return exc.code, json.loads(raw or "{}")


def _multipart_markdown(filename: str, content: str) -> Tuple[bytes, str]:
    boundary = "----agi-saber-research-" + uuid.uuid4().hex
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


def _parse_calculations(stdout: str) -> Dict[str, float]:
    parsed = ast.literal_eval(str(stdout or "").strip())
    if not isinstance(parsed, dict):
        raise ValueError("sandbox output is not a mapping")
    values = {str(key): float(value) for key, value in parsed.items()}
    for angle, expected in {"10": 33.1634, "20": 8.5486, "30": 4.0}.items():
        if abs(values.get(angle, -1.0) - expected) > 0.001:
            raise ValueError(f"unexpected Cmax for {angle} degrees: {values.get(angle)}")
    return values


def _has_cmax_formula(answer: str) -> bool:
    compact = "".join(str(answer or "").lower().split())
    has_cmax = "cmax" in compact or "c_{\\max}" in compact or "c_\\max" in compact
    return has_cmax and "sin" in compact and ("theta" in compact or "接收半角" in compact)


def _find_report_document(base_url: str) -> str:
    code, listed = _request_json(base_url, "GET", "/api/documents?limit=200")
    if code != 200:
        return ""
    for item in listed.get("documents") or []:
        if item.get("title") == REPORT_TITLE and item.get("source") == REPORT_SOURCE:
            return str(item.get("id") or "")
    return ""


def _source_rows(sources: List[Dict[str, Any]], uploaded_title: str) -> List[Dict[str, Any]]:
    selected = [item for item in sources if item.get("title") == uploaded_title]
    return (selected or sources)[:3]


def _build_report(
    *,
    evidence_answer: str,
    sources: List[Dict[str, Any]],
    values: Dict[str, float],
    sandbox_task_id: str,
    sandbox_duration_ms: int,
) -> str:
    source_lines = []
    for index, item in enumerate(sources, start=1):
        excerpt = " ".join(str(item.get("content") or "").split())[:280]
        source_lines.append(
            f"{index}. **{item.get('title') or 'Untitled'}**, chunk {item.get('chunk_idx', 0)} "
            f"(`{item.get('source') or 'unknown'}`): {excerpt}"
        )
    rows = "\n".join(
        f"| {angle} | {values[angle]:.4f} |" for angle in ("10", "20", "30")
    )
    return f"""# {REPORT_TITLE}

## Objective

Use indexed evidence to verify the ideal CPC concentration relation, then run
the numerical comparison inside the restricted Docker sandbox.

## Terminology

CPC stands for **Compound Parabolic Concentrator**（复合抛物面聚光器）. In
non-imaging optics it concentrates rays accepted within a designed angular
range rather than forming an image.

## Retrieved evidence

{evidence_answer.strip()}

### Sources

{chr(10).join(source_lines)}

## Sandbox calculation

The calculation used `Cmax = 1 / sin(theta_a)^2`, with degree-to-radian
conversion performed by Python in the Docker sandbox.

| Acceptance half-angle (degrees) | Ideal Cmax |
| ---: | ---: |
{rows}

- Sandbox task: `{sandbox_task_id}`
- Sandbox duration: `{sandbox_duration_ms} ms`
- Execution policy: network disabled, read-only root filesystem, all Linux
  capabilities dropped, and no-new-privileges enabled.

## Engineering conclusion

Reducing the acceptance half-angle from 30 degrees to 10 degrees raises the
ideal concentration limit from 4.0000 to 33.1634. These values are theoretical
upper bounds. A deployable design still requires ray-tracing validation for
material loss, surface error, truncation, and assembly tolerance.

## Reproducibility

The source document, retrieved chunks, sandbox result, report document version,
and task trace are retained as separate evidence. The temporary uploaded RAG
chunks are deleted after this report is persisted.
"""


def run(base_url: str, output_json: Path, output_report: Path) -> Dict[str, Any]:
    global AUTH_TOKEN
    started = time.monotonic()
    username = f"research_smoke_{uuid.uuid4().hex[:10]}"
    code, auth = _request_json(
        base_url,
        "POST",
        "/api/auth/register",
        payload={"username": username, "password": "ResearchSmoke!2026"},
    )
    _require(code == 200 and auth.get("token") and auth.get("user_id"), "research smoke authentication failed")
    AUTH_TOKEN = str(auth["token"])
    user_id = str(auth["user_id"])
    uploaded_doc_id = ""
    tenant_deleted = False

    source_text = SOURCE_PATH.read_text(encoding="utf-8")
    uploaded_title = f"cpc-research-{uuid.uuid4().hex[:8]}.md"
    body, content_type = _multipart_markdown(uploaded_title, source_text)

    try:
        code, status = _request_json(base_url, "GET", "/api/status")
        sandbox = status.get("sandbox") or {}
        _require(code == 200 and sandbox.get("available") is True, "Docker sandbox is unavailable")
        _require(sandbox.get("backend") == "docker", f"expected Docker sandbox, got {sandbox.get('backend')}")

        code, uploaded = _request_json(
            base_url,
            "POST",
            "/api/upload",
            data=body,
            headers={"Content-Type": content_type},
        )
        uploaded_doc_id = str(uploaded.get("doc_id") or "")
        _require(code == 200 and uploaded.get("success") is True, "research source upload failed")
        _require(uploaded_doc_id and int(uploaded.get("chunk_count") or 0) > 0, "source produced no RAG chunks")

        code, rag = _request_json(base_url, "POST", "/api/chat", payload={
            "message": (
                f"根据刚上传的 {uploaded_title}，说明 CPC 理想最大面积聚光比 Cmax 与接收半角 "
                "theta_a 的关系，并指出计算假设。"
            ),
            "use_rag": True,
            "explicit": True,
            "user_id": user_id,
        })
        sources = _source_rows(rag.get("search_results") or [], uploaded_title)
        _require(code == 200 and rag.get("mode") == "rag", f"evidence query routed to {rag.get('mode')}")
        _require(sources and sources[0].get("title") == uploaded_title, "uploaded source was not retrieved")
        answer = str(rag.get("answer") or "")
        _require(_has_cmax_formula(answer), "retrieved answer lost the optical formula")

        command = (
            'python3 -c "import math\n'
            "angles=[10,20,30]\n"
            "print({str(a):round(1/math.sin(math.radians(a))**2,4) for a in angles})\""
        )
        code, calculation = _request_json(base_url, "POST", "/api/chat", payload={
            "message": "执行命令: " + command,
            "selected_tools": ["exec_command"],
            "explicit": True,
            "user_id": user_id,
        })
        tool_call = calculation.get("tool_call") or {}
        payload_json = tool_call.get("payload_json") or {}
        task_id = str((calculation.get("task") or {}).get("task_id") or "")
        _require(code == 200 and tool_call.get("success") is True, "sandbox calculation failed")
        _require(payload_json.get("backend") == "docker", "calculation did not use Docker")
        _require(payload_json.get("exit_code") == 0 and task_id, "sandbox result or task id is invalid")
        values = _parse_calculations(payload_json.get("stdout") or "")

        code, trace = _request_json(base_url, "GET", f"/api/tasks/{task_id}/trace?user_id={user_id}")
        _require(code == 200 and trace.get("status") == "completed", "sandbox task trace is incomplete")
        _require((trace.get("tool_call") or {}).get("success") is True, "trace lost the successful tool call")

        report_md = _build_report(
            evidence_answer=answer,
            sources=sources,
            values=values,
            sandbox_task_id=task_id,
            sandbox_duration_ms=int(payload_json.get("duration_ms") or 0),
        )
        existing_document_id = _find_report_document(base_url)
        document_payload = {
            "document_id": existing_document_id,
            "title": REPORT_TITLE,
            "doc_type": "research_report",
            "source": REPORT_SOURCE,
            "created_by": "research_workflow",
            "content_md": report_md,
            "summary": "Evidence-grounded CPC ideal concentration comparison executed in Docker.",
            "metadata": {
                "workflow": "evidence_sandbox_report",
                "sandbox_task_id": task_id,
                "source_doc_id": uploaded_doc_id,
                "angles_deg": [10, 20, 30],
            },
            # The report is shown in the technical document library, so it
            # must remain searchable after the temporary source is removed.
            "ingest_to_rag": True,
        }
        code, persisted = _request_json(base_url, "POST", "/api/documents", payload=document_payload)
        report_document = persisted.get("document") or {}
        report_version = persisted.get("version") or {}
        report_document_id = str(report_document.get("id") or "")
        _require(code == 200 and persisted.get("success") is True, "report document was not persisted")
        _require(report_document_id and report_version.get("content_md") == report_md.strip(), "persisted report differs")

        code, loaded = _request_json(base_url, "GET", f"/api/documents/{report_document_id}")
        _require(code == 200 and loaded.get("success") is True, "persisted report cannot be reopened")
        _require(task_id in ((loaded.get("version") or {}).get("content_md") or ""), "report lost trace reference")

        output_report.parent.mkdir(parents=True, exist_ok=True)
        output_report.write_text(report_md, encoding="utf-8")
        result = {
            "schema_version": 1,
            "status": "passed",
            "run_at": datetime.now(timezone.utc).isoformat(),
            "duration_ms": int((time.monotonic() - started) * 1000),
            "source": {
                "tracked_path": str(SOURCE_PATH.relative_to(APP_ROOT)),
                "temporary_doc_id": uploaded_doc_id,
                "retrieved_titles": [item.get("title") for item in sources],
            },
            "retrieval": {
                "mode": rag.get("mode"),
                "result_count": len(rag.get("search_results") or []),
                "active_routes": (rag.get("rag_diagnostics") or {}).get("active_routes") or [],
            },
            "sandbox": {
                "backend": payload_json.get("backend"),
                "task_id": task_id,
                "duration_ms": payload_json.get("duration_ms"),
                "values": values,
                "trace_events": len(trace.get("timeline") or []),
            },
            "artifact": {
                "document_id": report_document_id,
                "version_id": report_version.get("id"),
                "version": report_version.get("version"),
                "local_path": str(output_report),
            },
            "cleanup": {"temporary_rag_chunks_deleted": False},
        }
    finally:
        deleted = 0
        if uploaded_doc_id:
            try:
                _code, cleanup = _request_json(base_url, "DELETE", f"/api/documents/{uploaded_doc_id}", timeout=30)
                deleted = int(cleanup.get("deleted_chunks") or 0)
            except Exception:
                deleted = 0
        try:
            code, account = _request_json(base_url, "DELETE", "/api/auth/me", timeout=30)
            tenant_deleted = code == 200 and account.get("deleted") is True
        except Exception:
            tenant_deleted = False
        AUTH_TOKEN = ""

    _require(deleted > 0, "temporary RAG chunks were not deleted")
    _require(tenant_deleted, "temporary research tenant was not deleted")
    result["cleanup"] = {
        "temporary_rag_chunks_deleted": True,
        "deleted_chunks": deleted,
        "temporary_tenant_deleted": True,
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the AGI-Saber non-imaging optics research workflow.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    parser.add_argument("--output", default="results/research_workflow_smoke.json")
    parser.add_argument("--report", default="results/cpc_research_report.md")
    args = parser.parse_args()
    output_json = Path(args.output)
    output_report = Path(args.report)
    if not output_json.is_absolute():
        output_json = (APP_ROOT / output_json).resolve()
    if not output_report.is_absolute():
        output_report = (APP_ROOT / output_report).resolve()
    try:
        result = run(args.base_url, output_json, output_report)
    except (AssertionError, error.URLError, OSError, TimeoutError, ValueError) as exc:
        print(f"RESEARCH_WORKFLOW_FAIL {exc}", file=sys.stderr)
        return 1
    print("RESEARCH_WORKFLOW_OK " + json.dumps(result, ensure_ascii=False, sort_keys=True))
    print(f"output={output_json}")
    print(f"report={output_report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
