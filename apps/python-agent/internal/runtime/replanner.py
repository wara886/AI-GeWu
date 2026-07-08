from __future__ import annotations

from typing import Any, Dict, List


def build_replan(snapshot: Dict[str, Any], instruction: str = "") -> Dict[str, Any]:
    state = (snapshot or {}).get("state") or {}
    status = state.get("status", "saved")
    error = state.get("error", "")
    events = state.get("events") or []
    steps = state.get("steps") or []
    completed_tools = []
    for event in events:
        tool = event.get("tool")
        if event.get("event") == "step" and tool:
            completed_tools.append(tool)
    if not completed_tools:
        completed_tools = [step.get("tool", "") for step in steps if step.get("tool")]
    completed_tools = list(dict.fromkeys([tool for tool in completed_tools if tool]))

    reason = "resume"
    if status == "failed":
        reason = "failure"
    elif status == "interrupted":
        reason = "interrupted"

    actions = []
    if reason == "failure":
        actions.append("分析失败原因并选择替代路径")
        if error:
            actions.append(f"避开导致失败的路径：{error[:120]}")
    elif reason == "interrupted":
        actions.append("从最后完成步骤之后继续")
    else:
        actions.append("基于已有观察补齐最终答案")
    if instruction.strip():
        actions.append(f"满足继续要求：{instruction.strip()[:160]}")

    graph = state.get("graph") or {}
    nodes = list(graph.get("nodes") or [])
    edges = list(graph.get("edges") or [])
    replan_node = {
        "id": "replan_1",
        "label": "重规划",
        "type": "replan",
        "status": "pending",
        "reason": reason,
    }
    if nodes:
        last_id = nodes[-1].get("id", "end")
        edges.append({"from": last_id, "to": replan_node["id"]})
    nodes.append(replan_node)

    return {
        "reason": reason,
        "status": status,
        "actions": actions,
        "avoid_tools": completed_tools,
        "graph_patch": {"nodes": nodes, "edges": edges},
    }
