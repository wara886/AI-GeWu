from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class IntentCandidate:
    label: str
    intent: str
    description: str = ""
    use_rag: bool = False
    selected_tools: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "label": self.label,
            "intent": self.intent,
            "description": self.description,
            "use_rag": self.use_rag,
            "selected_tools": list(self.selected_tools),
        }


@dataclass
class IntentResult:
    intent: str = "chat"
    confidence: float = 1.0
    need_clarification: bool = False
    reason: str = ""
    status: str = "resolved"
    message: str = ""
    missing_required_fields: List[str] = field(default_factory=list)
    candidates: List[IntentCandidate] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "intent": self.intent,
            "confidence": round(float(self.confidence), 3),
            "need_clarification": bool(self.need_clarification),
            "reason": self.reason,
            "status": self.status,
            "message": self.message,
            "missing_required_fields": list(self.missing_required_fields),
            "candidates": [candidate.to_dict() for candidate in self.candidates],
        }


def classify_intent(
    query: str,
    *,
    use_rag: bool = False,
    selected_tools: List[str] | None = None,
    rag_loaded: bool = False,
) -> IntentResult:
    text = str(query or "").strip()
    compact = re.sub(r"\s+", "", text.lower())
    selected_tools = list(selected_tools or [])

    if not text or selected_tools or use_rag:
        return IntentResult(intent="explicit", confidence=1.0)
    if (
        _is_memory_request(compact)
        or _is_direct_tool_request(text, compact)
        or _is_identity_question(compact)
        or _is_direct_code_request(compact)
    ):
        return IntentResult(intent="deterministic", confidence=1.0)
    if _is_direct_explanation_request(compact):
        return IntentResult(intent="chat", confidence=0.92, reason="direct_explanation")

    candidates: List[IntentCandidate] = []
    signals = set()
    if _is_short_ambiguous(compact):
        signals.add("short_ambiguous")
    if _has_learning_signal(compact):
        signals.add("learning")
    if _has_knowledge_signal(compact):
        signals.add("knowledge")
    if _is_underspecified_action_request(compact):
        signals.add("action")
    if _is_product_policy_question(compact):
        return IntentResult(intent="chat", confidence=0.86)
    if _has_meta_conflict_signal(compact):
        signals.add("meta_conflict")

    if "learning" in signals and not _is_underspecified_learning_request(compact):
        return IntentResult(
            intent="learning_plan" if _requests_learning_plan(compact) else "chat",
            confidence=0.88,
            reason="learning_explicit",
        )
    if "learning" in signals:
        candidates.extend([
            IntentCandidate("直接回答", "chat", "用通用模型简洁解释，不查知识库。"),
            IntentCandidate("查知识库", "rag_query", "自动开启知识库检索，再基于资料回答。", use_rag=True),
            IntentCandidate("制定学习计划", "learning_plan", "按阶段给学习路线；知识库可用时会优先参考资料。", use_rag=rag_loaded),
        ])
    elif "knowledge" in signals and rag_loaded:
        candidates.extend([
            IntentCandidate("直接回答", "chat", "用通用模型回答，不检索知识库。"),
            IntentCandidate("查知识库", "rag_query", "自动开启知识库检索，适合基于文档回答。", use_rag=True),
            IntentCandidate("制定学习计划", "learning_plan", "把问题拆成学习路径和练习。", use_rag=True),
        ])
    elif "short_ambiguous" in signals or "action" in signals:
        candidates.extend([
            IntentCandidate("直接回答", "chat", "解释或给建议，不执行工具。"),
            IntentCandidate("查知识库", "rag_query", "自动检索知识库资料。", use_rag=rag_loaded),
            IntentCandidate("调用工具", "tool", "执行明确工具动作；如命令、天气、搜索等。"),
        ])
    elif "meta_conflict" in signals:
        candidates.extend([
            IntentCandidate("直接回答", "chat", "讨论产品策略或概念，不调用工具。"),
            IntentCandidate("查知识库", "rag_query", "如果你想基于资料回答，自动开启知识库。", use_rag=rag_loaded),
            IntentCandidate("制定学习计划", "learning_plan", "把问题转成学习/优化计划。", use_rag=rag_loaded),
        ])

    candidates = _unique_candidates(candidates)
    if len(candidates) >= 2:
        return IntentResult(
            intent="clarify",
            confidence=0.45 if "short_ambiguous" in signals else 0.58,
            need_clarification=True,
            reason=" / ".join(sorted(signals)) or "ambiguous",
            candidates=candidates[:3],
        )
    return IntentResult(intent="chat", confidence=0.9)


def _unique_candidates(candidates: List[IntentCandidate]) -> List[IntentCandidate]:
    seen = set()
    result: List[IntentCandidate] = []
    for item in candidates:
        if item.intent in seen:
            continue
        seen.add(item.intent)
        result.append(item)
    return result


def _is_short_ambiguous(compact: str) -> bool:
    normalized = re.sub(r"[。！？!?，,；;：:]+$", "", compact)
    return normalized in {"继续", "处理一下", "帮我看看", "看看", "分析一下", "怎么搞", "怎么办", "搞一下"}


def _has_learning_signal(compact: str) -> bool:
    return any(marker in compact for marker in ("怎么学", "学习路线", "学习计划", "入门", "进阶", "路线图"))


def _requests_learning_plan(compact: str) -> bool:
    return any(marker in compact for marker in (
        "怎么学", "如何学习", "如何系统学习", "学习路线", "学习计划", "学习路径", "路线图", "周计划",
    ))


def _is_underspecified_learning_request(compact: str) -> bool:
    normalized = re.sub(r"[。！？!?，,；;：:]+$", "", compact)
    for prefix in ("请", "请你", "麻烦", "麻烦你", "帮我", "给我"):
        if normalized.startswith(prefix):
            normalized = normalized[len(prefix):]
            break
    normalized = re.sub(r"^(?:制定|生成|给出|做)(?:一个|一份)?", "", normalized)
    return normalized in {"怎么学", "学习计划", "学习路线", "学习路径", "路线图", "入门路线"}


def _has_knowledge_signal(compact: str) -> bool:
    return any(marker in compact for marker in ("知识库", "文档", "资料", "基于我的", "已有资料"))


def _has_action_signal(compact: str) -> bool:
    return any(marker in compact for marker in ("帮我处理", "执行", "运行", "调用工具", "自动处理"))


def _is_underspecified_action_request(compact: str) -> bool:
    normalized = re.sub(r"[。！？!?，,；;：:]+$", "", compact)
    for prefix in ("请", "请你", "麻烦", "麻烦你", "帮我"):
        if normalized.startswith(prefix):
            normalized = normalized[len(prefix):]
            break
    if normalized in {
        "处理", "处理一下", "执行", "执行一下", "运行", "运行一下",
        "调用工具", "自动处理", "运行这段代码", "执行这段代码",
    }:
        return True
    return bool(re.fullmatch(
        r"(?:处理|执行|运行|分析|删除)(?:它|这个|该项|该文件|这篇|这份|这段代码)",
        normalized,
    ))


def _has_meta_conflict_signal(compact: str) -> bool:
    return "知识库" in compact and any(marker in compact for marker in ("天气", "工具", "路由", "开关", "客户端"))


def _is_product_policy_question(compact: str) -> bool:
    return (
        any(marker in compact for marker in ("应该怎么处理", "为什么", "怎么设计", "怎么修", "策略", "体验"))
        and any(marker in compact for marker in ("客户端", "知识库", "路由", "开关", "工具"))
    )


def _is_memory_request(compact: str) -> bool:
    return any(marker in compact for marker in ("记住", "帮我记", "请记", "我喜欢", "我叫", "我是"))


def _is_direct_tool_request(text: str, compact: str) -> bool:
    return (
        any(marker in compact for marker in ("今天上海天气", "现在几点", "执行命令", "运行命令", "搜索一下"))
        or _is_plain_exec_command(text)
    )


def _is_plain_exec_command(text: str) -> bool:
    normalized = str(text or "").strip()
    if not normalized:
        return False
    if re.search(r"(?:解释|说明|介绍|为什么|为何|如何|怎么).{0,12}(?:执行|运行|终端|命令)", normalized, re.I):
        return False
    return bool(re.match(
        r"^(?:(?:请|麻烦)(?:你)?|帮我)?\s*(?:执行|运行|跑一下)\s+(?!这段代码\b|以下代码\b)(?=\S).+",
        normalized,
        re.I | re.S,
    ))


def _is_direct_code_request(compact: str) -> bool:
    if any(marker in compact for marker in ("运行这段代码", "执行这段代码", "帮我运行", "帮我执行", "在沙箱")):
        return False
    code_markers = ("代码", "函数", "算法", "leetcode", "两数之和", "python", "java", "c++", "golang")
    authoring_markers = ("实现", "编写", "写一个", "写出", "给出", "生成", "解释", "修复", "可运行")
    return any(marker in compact for marker in code_markers) and any(
        marker in compact for marker in authoring_markers
    )


def _is_direct_explanation_request(compact: str) -> bool:
    explanation_markers = ("解释", "说明", "比较", "区别", "差异", "是什么", "如何工作")
    side_effect_markers = (
        "帮我执行", "请执行", "立即执行", "实际执行", "执行一下",
        "帮我运行", "请运行", "立即运行", "实际运行", "运行一下",
        "调用工具", "删除", "发送", "发布", "支付", "退款",
    )
    asks_how_to_run = bool(re.search(r"(?:如何|怎么).{0,12}(?:运行|执行|终端|命令)", compact))
    return (asks_how_to_run or any(marker in compact for marker in explanation_markers)) and not any(
        marker in compact for marker in side_effect_markers
    )


def _is_identity_question(compact: str) -> bool:
    return any(marker in compact for marker in ("你是谁", "你是什么模型", "当前模型", "是不是mock"))
