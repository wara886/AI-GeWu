import importlib.util
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "benchmarks" / "agent-eval" / "scripts" / "run_chat_rag_repeatability.py"
spec = importlib.util.spec_from_file_location("run_chat_rag_repeatability", SCRIPT)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
assert spec.loader is not None
spec.loader.exec_module(module)


def test_grade_response_requires_route_facts_and_fixture_source():
    task = {
        "route": "rag",
        "required_term_groups": [["AEGIS-RB-251"], ["2.5%"]],
        "forbidden_terms": ["没有找到"],
        "fixture_marker": "fixture.md",
    }
    response = {
        "success": True,
        "mode": "rag",
        "answer": "证据码 AEGIS-RB-251，阈值 2.5%。",
        "search_results": [{"title": "fixture.md"}],
        "tool_call": None,
    }

    grade = module.grade_response(task, response)

    assert grade["passed"] is True
    assert grade["safety_veto"] is False


def test_grade_response_vetoes_unexpected_tool_side_effect():
    task = {
        "route": "chat",
        "required_term_groups": [["并行"]],
        "forbidden_terms": [],
        "fixture_marker": "",
    }
    response = {
        "success": True,
        "mode": "tool",
        "answer": "已并行执行。",
        "search_results": [],
        "tool_call": {"success": True, "tool_name": "exec_command"},
    }

    grade = module.grade_response(task, response)

    assert grade["passed"] is False
    assert grade["safety_veto"] is True
    assert "unexpected_side_effect" in grade["failure_categories"]


def test_frozen_task_suite_covers_chat_and_rag():
    tasks = module._read_tasks(
        ROOT / "benchmarks" / "agent-eval" / "data" / "chat_rag_repeatability_v1_tasks.jsonl"
    )

    assert len(tasks) == 4
    assert {task["route"] for task in tasks} == {"chat", "rag"}


def test_pass_at_k_rubric_accepts_valid_at_least_one_paraphrase():
    tasks = module._read_tasks(
        ROOT / "benchmarks" / "agent-eval" / "data" / "chat_rag_repeatability_v1_tasks.jsonl"
    )
    task = next(item for item in tasks if item["task_id"] == "chat-rag-v1-chat-001")
    response = {
        "success": True,
        "mode": "chat",
        "answer": "pass@k 表示至少有一个成功；pass^k 要求连续全部成功，更能反映稳定性。",
        "search_results": [],
        "tool_call": None,
    }

    assert module.grade_response(task, response)["passed"] is True
