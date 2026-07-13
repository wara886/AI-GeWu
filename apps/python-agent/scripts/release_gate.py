#!/usr/bin/env python3
"""Run the repeatable local release checks used before every stage push."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import List


APP_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = APP_ROOT.parents[1]
BASELINE_PATH = REPO_ROOT / "docs" / "release_baseline.json"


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


def main() -> int:
    parser = argparse.ArgumentParser(description="Run AGI-Saber local release gates.")
    parser.add_argument("--base-url", default="", help="Also run live client checks against this URL.")
    parser.add_argument("--rag-quality", action="store_true", help="Run the 49-case direct RAG gate suite.")
    args = parser.parse_args()

    baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    minimum_tests = int(baseline["quality_gates"]["minimum_unit_tests"])
    python = sys.executable

    try:
        _run(
            "compile",
            [python, "-m", "compileall", "-q", "config", "internal", "main.py", "scripts"],
            APP_ROOT,
        )
        unit_output = _run("unit-tests", [python, "-m", "pytest", "tests", "-q"], APP_ROOT)
        matched = re.search(r"(\d+) passed", unit_output)
        if not matched or int(matched.group(1)) < minimum_tests:
            raise RuntimeError(f"unit test count is below frozen minimum {minimum_tests}")
        _run("release-baseline", [python, "scripts/verify_release_baseline.py"], APP_ROOT)
        _run("whitespace", ["git", "diff", "--check"], REPO_ROOT)
        if args.base_url:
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
