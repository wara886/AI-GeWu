from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class SubAgentTask:
    task_id: str
    goal: str
    query: str
    upstream: Dict[str, str] = field(default_factory=dict)


class SubAgent:
    name = "sub_agent"
    description = ""

    def __init__(self, agent: Any):
        self.agent = agent

    def run(self, task: SubAgentTask) -> str:
        raise NotImplementedError


class ResearchAgent(SubAgent):
    name = "research_agent"
    description = "检索知识库或整理已有上下文，输出研究摘要。"

    def run(self, task: SubAgentTask) -> str:
        if getattr(self.agent.rag, "loaded", False):
            if hasattr(self.agent, "rag_query_with_diagnostics"):
                answer, results, _diagnostics = self.agent.rag_query_with_diagnostics(task.query)
            else:
                answer, results = self.agent.rag.query(task.query)
            snippets = []
            for item in (results or [])[:3]:
                content = (item.get("content") or item.get("parent_content") or "").strip()
                if content:
                    snippets.append("- " + content[:180])
            evidence = "\n".join(snippets) or "未找到可引用片段。"
            return f"研究摘要：{answer}\n证据：\n{evidence}"
        return f"研究摘要：围绕“{task.query}”整理问题背景，当前未启用知识库检索。"


class WriterAgent(SubAgent):
    name = "writer_agent"
    description = "把研究结果整理为简洁答复。"

    def run(self, task: SubAgentTask) -> str:
        material = "\n\n".join(task.upstream.values()) or task.query
        return f"答复草稿：\n{material}"


class ReviewAgent(SubAgent):
    name = "review_agent"
    description = "审查答复是否清晰、是否缺少证据。"

    def run(self, task: SubAgentTask) -> str:
        material = "\n\n".join(task.upstream.values()) or task.query
        if "未找到" in material:
            return "审查：当前证据不足，回答时需要明确说明限制。"
        return "审查：结构清晰，可直接回复；关键事实仍建议以知识库或工具结果为准。"


def default_subagents(agent: Any) -> Dict[str, SubAgent]:
    agents = [ResearchAgent(agent), WriterAgent(agent), ReviewAgent(agent)]
    return {item.name: item for item in agents}
