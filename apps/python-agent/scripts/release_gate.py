#!/usr/bin/env python3
"""Run the repeatable local release checks used before every stage push."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from urllib import request
from pathlib import Path
from typing import List


APP_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = APP_ROOT.parents[1]
BASELINE_PATH = APP_ROOT / "config" / "release_baseline.json"
AGENT_EVAL_ROOT = REPO_ROOT / "benchmarks" / "agent-eval"
VUE_ROOT = APP_ROOT / "frontend" / "vue-tools"
VUE_BUILD_ROOT = APP_ROOT / "frontend" / "assets" / "vue-tools"
JAVA_CONTROL_PLANE_ROOT = REPO_ROOT / "apps" / "java-control-plane"
LICENSE_PATH = REPO_ROOT / "LICENSE"


def _run(name: str, command: List[str], cwd: Path) -> str:
    print(f"[release-gate] {name}")
    completed = subprocess.run(command, cwd=cwd, text=True, capture_output=True)
    if completed.stdout:
        print(completed.stdout.rstrip())
    if completed.stderr:
        print(completed.stderr.rstrip(), file=sys.stderr)
    if completed.returncode:
        raise RuntimeError(f"{name} failed with exit code {completed.returncode}")
    return completed.stdout


def _assert_clean_path(name: str, path: Path) -> None:
    relative_path = path.relative_to(REPO_ROOT).as_posix()
    output = _run(
        name,
        ["git", "status", "--short", "--untracked-files=all", "--", relative_path],
        REPO_ROOT,
    )
    if output.strip():
        raise RuntimeError(
            f"{name} failed: regenerate and commit {relative_path} from its Vue source"
        )


def _verify_repository_license() -> None:
    print("[release-gate] repository-license")
    license_text = LICENSE_PATH.read_text(encoding="utf-8")
    required_markers = (
        "Apache License",
        "Version 2.0, January 2004",
        "http://www.apache.org/licenses/",
        "END OF TERMS AND CONDITIONS",
    )
    missing = [marker for marker in required_markers if marker not in license_text]
    if missing:
        raise RuntimeError(f"LICENSE is not a complete Apache-2.0 license: missing {missing}")

    readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    if "Apache License 2.0" not in readme_text:
        raise RuntimeError("README.md must declare Apache License 2.0")

    package_metadata = json.loads((VUE_ROOT / "package.json").read_text(encoding="utf-8"))
    if package_metadata.get("license") != "Apache-2.0":
        raise RuntimeError("Vue package metadata must declare Apache-2.0")
    lock_metadata = json.loads((VUE_ROOT / "package-lock.json").read_text(encoding="utf-8"))
    root_package = lock_metadata.get("packages", {}).get("", {})
    if root_package.get("license") != "Apache-2.0":
        raise RuntimeError("Vue lockfile metadata must declare Apache-2.0")


def _probe_llm_provider(base_url: str) -> None:
    payload = json.dumps({
        "message": "不用知识库，用一句话解释 Python 生成器的作用。",
        "explicit": True,
        "use_rag": False,
    }, ensure_ascii=False).encode("utf-8")
    req = request.Request(
        base_url.rstrip("/") + "/api/chat",
        data=payload,
        headers={
            "Accept": "application/json",
            "Content-Type": "application/json",
            "X-Anonymous-Session": "release-gate-provider-probe",
        },
        method="POST",
    )
    with request.urlopen(req, timeout=90) as response:
        data = json.loads(response.read().decode("utf-8") or "{}")
    answer = str(data.get("answer") or "")
    if "模型服务暂时不可用" in answer or "模拟 LLM 回复" in answer:
        raise RuntimeError("LLM provider unavailable; stop before expensive live gates")
    if not answer.strip():
        raise RuntimeError("LLM provider returned an empty preflight answer")


def _java_test_command() -> List[str]:
    command = [str(JAVA_CONTROL_PLANE_ROOT / "mvnw")]
    settings = os.environ.get("GEWU_MAVEN_SETTINGS", "").strip()
    if settings:
        command.extend(["-s", settings])
    command.append("test")
    return command


def _changed_python_files(base_ref: str) -> List[str]:
    completed = subprocess.run(
        ["git", "diff", "--name-only", "--diff-filter=ACMR", base_ref, "--", "*.py"],
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
    )
    if completed.returncode:
        raise RuntimeError(f"cannot resolve changed Python files from {base_ref}")
    prefix = APP_ROOT.relative_to(REPO_ROOT).as_posix() + "/"
    return [
        path[len(prefix):]
        for path in completed.stdout.splitlines()
        if path.startswith(prefix) and (APP_ROOT / path[len(prefix):]).is_file()
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description="Run AI-GeWu local release gates.")
    parser.add_argument("--base-url", default="", help="Also run live client checks against this URL.")
    parser.add_argument("--rag-quality", action="store_true", help="Run the 49-case direct RAG gate suite.")
    parser.add_argument(
        "--quality-base",
        default="",
        help="Git base ref used to select changed Python files for incremental quality checks.",
    )
    args = parser.parse_args()

    baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    minimum_tests = int(baseline["quality_gates"]["minimum_unit_tests"])
    python = sys.executable

    try:
        _verify_repository_license()
        _run(
            "compile",
            [python, "-m", "compileall", "-q", "config", "internal", "main.py", "scripts"],
            APP_ROOT,
        )
        quality_base = args.quality_base or "HEAD^"
        changed_python = _changed_python_files(quality_base)
        if changed_python:
            _run("ruff-changed", [python, "-m", "ruff", "check", *changed_python], APP_ROOT)
        unit_output = _run("unit-tests", [python, "-m", "pytest", "tests", "-q"], APP_ROOT)
        matched = re.search(r"(\d+) passed", unit_output)
        if not matched or int(matched.group(1)) < minimum_tests:
            raise RuntimeError(f"unit test count is below frozen minimum {minimum_tests}")
        if AGENT_EVAL_ROOT.is_dir():
            _run(
                "agent-eval-tests",
                [python, "-m", "pytest", "tests", "-q"],
                AGENT_EVAL_ROOT,
            )
        else:
            print("[release-gate] agent-eval-tests (local benchmark workspace not present)")
        if JAVA_CONTROL_PLANE_ROOT.is_dir():
            _run("java-control-plane-tests", _java_test_command(), JAVA_CONTROL_PLANE_ROOT)
        _run("vue-tests", ["npm", "test"], VUE_ROOT)
        _run("vue-build", ["npm", "run", "build"], VUE_ROOT)
        _assert_clean_path("vue-build-freshness", VUE_BUILD_ROOT)
        _run("release-baseline", [python, "scripts/verify_release_baseline.py"], APP_ROOT)
        _run("working-tree-whitespace", ["git", "diff", "--check"], REPO_ROOT)
        _run(
            "branch-whitespace",
            ["git", "diff", "--check", quality_base, "HEAD"],
            REPO_ROOT,
        )
        if args.base_url:
            print("[release-gate] provider-preflight")
            _probe_llm_provider(args.base_url)
            _run("client-smoke", [python, "scripts/client_smoke.py", "--base-url", args.base_url], APP_ROOT)
            trace_smoke = APP_ROOT / "scripts" / "trace_recovery_smoke.py"
            if trace_smoke.exists():
                _run(
                    "trace-recovery",
                    [python, str(trace_smoke), "--base-url", args.base_url],
                    APP_ROOT,
                )
            skill_smoke = APP_ROOT / "scripts" / "skill_lifecycle_smoke.py"
            if skill_smoke.exists():
                _run(
                    "skill-lifecycle",
                    [python, str(skill_smoke), "--base-url", args.base_url],
                    APP_ROOT,
                )
            research_smoke = APP_ROOT / "scripts" / "research_workflow_smoke.py"
            if research_smoke.exists():
                _run(
                    "research-workflow",
                    [python, str(research_smoke), "--base-url", args.base_url],
                    APP_ROOT,
                )
            if args.rag_quality:
                _run(
                    "rag-quality",
                    [
                        python,
                        "scripts/eval_user_experience_rag.py",
                        "--base-url",
                        args.base_url,
                        "--retrieve-only",
                        "--fast-retrieve",
                    ],
                    APP_ROOT,
                )
            acceptance = APP_ROOT / "scripts" / "release_acceptance.py"
            if acceptance.exists():
                _run(
                    "release-acceptance",
                    [python, str(acceptance), "--base-url", args.base_url],
                    APP_ROOT,
                )
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"RELEASE_GATE_FAIL {exc}", file=sys.stderr)
        return 1

    print("RELEASE_GATE_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
