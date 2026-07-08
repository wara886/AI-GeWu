from __future__ import annotations

from typing import Any, Dict, List, Optional


def _replan_used_count(state: Dict[str, Any]) -> int:
    explicit = state.get("replan_used")
    if isinstance(explicit, int):
        return max(explicit, 0)

    count = 0
    graph = state.get("graph") or {}
    for node in graph.get("nodes") or []:
        if node.get("type") == "replan" or str(node.get("id", "")).startswith("replan_"):
            count += 1
    for event in state.get("events") or []:
        if event.get("event") == "replan":
            count += 1
    return count


def build_replan(snapshot: Dict[str, Any], instruction: str = "", cfg: Optional[Any] = None) -> Dict[str, Any]:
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

    replan_enabled = bool(getattr(cfg, "graph_replan_enabled", True)) if cfg is not None else True
    max_replan = int(getattr(cfg, "graph_max_replan", 2)) if cfg is not None else 2
    replan_on_failed = bool(getattr(cfg, "graph_replan_on_failed", True)) if cfg is not None else True
    used_count = _replan_used_count(state)
    allowed = replan_enabled and used_count < max(0, max_replan)
    limit_reason = ""
    if not replan_enabled:
        allowed = False
        limit_reason = "disabled"
    elif reason == "failure" and not replan_on_failed:
        allowed = False
        limit_reason = "failure_replan_disabled"
    elif used_count >= max(0, max_replan):
        allowed = False
        limit_reason = "max_replan_reached"

    graph = state.get("graph") or {}
    nodes = list(graph.get("nodes") or [])
    edges = list(graph.get("edges") or [])
    if allowed:
        replan_node = {
            "id": f"replan_{used_count + 1}",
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
        "enabled": allowed,
        "limit_reason": limit_reason,
        "used_count": used_count + 1 if allowed else used_count,
        "max_replan": max(0, max_replan),
        "graph_patch": {"nodes": nodes, "edges": edges},
    }
