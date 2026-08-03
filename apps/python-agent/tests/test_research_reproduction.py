import json

import pytest

from internal.attachments import ParsedArtifact
from internal.attachments.parser import ParsedElement
from internal.research import (
    analyze_paper,
    build_reproduction_plan,
    compare_metrics,
    parse_observed_metrics,
    render_reproduction_report,
)


def _paper(text: str) -> ParsedArtifact:
    return ParsedArtifact(
        filename="paper.pdf",
        kind="pdf",
        mime_type="application/pdf",
        parser="fixture",
        sha256="a" * 64,
        elements=[ParsedElement("page", text, {"page": 1})],
    )


def test_paper_analysis_extracts_auditable_reproduction_evidence():
    analysis = analyze_paper(_paper(
        """Reliable Agent Benchmark
        Code: https://github.com/example/reliable-agent
        Dataset: https://huggingface.co/datasets/example/agent-eval
        Environment uses Python 3.11, PyTorch 2.4 and CUDA 12.1.
        Run: python evaluate.py --seed 7
        The reported F1 score is 92.5% and NDCG is 0.83.
        DOI 10.1234/AGENT.2026.7
        """
    ))

    assert analysis.code_urls == ["https://github.com/example/reliable-agent"]
    assert analysis.dataset_urls == ["https://huggingface.co/datasets/example/agent-eval"]
    assert analysis.environment["python"] == "3.11"
    assert analysis.expected_metrics == {"f1": 92.5, "ndcg": 0.83}
    assert analysis.mentioned_commands == ["python evaluate.py --seed 7"]
    assert analysis.evidence_locators["code"] == [{"page": 1}]


def test_extracted_paper_command_is_never_auto_executed():
    analysis = analyze_paper(_paper(
        "Paper code https://github.com/example/repo\n"
        "python train.py --epochs 100\n"
        "Accuracy 0.9\n" + ("method details " * 30)
    ))

    plan = build_reproduction_plan(analysis, confirm_execution=True)

    assert analysis.mentioned_commands == ["python train.py --epochs 100"]
    assert plan.commands == []
    assert plan.status == "needs_input"
    assert plan.execution_policy["paper_extracted_commands_auto_execute"] is False


def test_missing_code_reference_blocks_reproduction():
    analysis = analyze_paper(_paper(
        "A paper without public implementation. Accuracy 0.9. " + ("details " * 40)
    ))

    plan = build_reproduction_plan(
        analysis,
        commands=['python -c "print(1)"'],
        confirm_execution=True,
    )

    assert plan.status == "blocked"
    assert plan.executable is False
    assert next(row for row in plan.checks if row["name"] == "code_reference")["passed"] is False


def test_user_commands_require_approval_and_are_bounded():
    analysis = analyze_paper(_paper(
        "Code https://github.com/example/repo Accuracy 0.9 " + ("method " * 40)
    ))
    command = 'python -c "print({\\"accuracy\\": 0.9})"'

    waiting = build_reproduction_plan(analysis, commands=[command])
    ready = build_reproduction_plan(analysis, commands=[command], confirm_execution=True)

    assert waiting.status == "approval_required"
    assert ready.status == "ready"
    assert ready.executable is True
    with pytest.raises(ValueError, match="最多允许 3"):
        build_reproduction_plan(
            analysis,
            commands=["echo 1", "echo 2", "echo 3", "echo 4"],
            confirm_execution=True,
        )
    with pytest.raises(ValueError, match="500"):
        build_reproduction_plan(
            analysis,
            commands=["x" * 501],
            confirm_execution=True,
        )


def test_reproduction_plan_uses_supplied_effective_policy_not_theoretical_limit():
    analysis = analyze_paper(_paper(
        "Code https://github.com/example/repo Accuracy 0.9 " + ("method " * 40)
    ))

    plan = build_reproduction_plan(
        analysis,
        commands=['python -c "print(1)"'],
        confirm_execution=True,
        execution_policy={
            "backend": "mock",
            "timeout_s": 11,
            "max_command_chars": 500,
            "max_output": 2048,
            "memory_mb": 160,
            "cpu_percent": 35,
            "max_pids": 16,
            "network_disabled": True,
            "read_only_rootfs": True,
        },
    )

    assert plan.execution_policy["max_timeout_seconds_per_command"] == 11
    assert plan.execution_policy["max_command_chars"] == 500
    assert plan.execution_policy["memory_mb"] == 160


def test_metric_parser_and_comparator_require_all_expected_metrics():
    observed = parse_observed_metrics("log line\n" + json.dumps({"accuracy": 0.91, "f1": 0.8}))

    passed = compare_metrics({"accuracy": 0.9, "f1": 0.8}, observed, tolerance=0.02)
    failed = compare_metrics({"accuracy": 0.9, "ndcg": 0.7}, observed, tolerance=0.02)

    assert passed["passed"] is True
    assert failed["passed"] is False
    assert failed["missing_observed"] == ["ndcg"]


def test_report_states_readiness_and_full_reproduction_limit():
    analysis = analyze_paper(_paper(
        "Code https://github.com/example/repo Accuracy 0.9 " + ("method " * 40)
    ))
    plan = build_reproduction_plan(analysis)

    report = render_reproduction_report(analysis, plan)

    assert "状态：`needs_input`" in report
    assert "不会自动克隆或执行" in report
    assert analysis.sha256 in report
