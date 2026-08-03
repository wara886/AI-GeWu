from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Sequence, Tuple


@dataclass(frozen=True)
class AtomicIntent:
    """A self-contained unit of work in a compound user request."""

    id: str
    text: str
    objective: str
    route: str
    dependencies: Tuple[str, ...] = ()
    constraints: Tuple[str, ...] = ()
    parallelizable: bool = True
    requires_confirmation: bool = False
    needs_context: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "text": self.text,
            "objective": self.objective,
            "route": self.route,
            "dependencies": list(self.dependencies),
            "constraints": list(self.constraints),
            "parallelizable": self.parallelizable,
            "requires_confirmation": self.requires_confirmation,
            "needs_context": self.needs_context,
        }


@dataclass(frozen=True)
class IntentPlan:
    """Auditable task plan produced before routing or tool execution."""

    original_query: str
    is_compound: bool
    intents: Tuple[AtomicIntent, ...]
    global_constraints: Tuple[str, ...] = ()
    needs_clarification: bool = False
    parse_method: str = "deterministic_v0"
    warnings: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "original_query": self.original_query,
            "is_compound": self.is_compound,
            "intents": [intent.to_dict() for intent in self.intents],
            "global_constraints": list(self.global_constraints),
            "needs_clarification": self.needs_clarification,
            "parse_method": self.parse_method,
            "warnings": list(self.warnings),
        }


_TASK_START = re.compile(
    r"^(?:请|帮我|你)?(?:先|再|重新|把|用|从)?\s*"
    r"(?:联网|查|搜索|检索|核验|解释|说明|回答|告诉|下载|生成|运行|执行|总结|"
    r"比较|分析|列出|打开|读取|识别|转写|保存|创建|删除|发送|发布|提交|"
    r"推送|退款|退掉|计算|制定|写|看|评估|测试|调用|记住)",
    re.IGNORECASE,
)

_CONNECTOR_PATTERN = re.compile(
    r"(?:\s*[,，]\s*)?"
    r"(完成后再|完成后|然后|接着|随后|最后|另外|顺便|同时|还要|还有|并且|以及|再)"
)

_DEPENDENCY_CONNECTORS = {"完成后再", "完成后", "然后", "接着", "随后", "最后", "再"}

_CONTROL_PREFIXES = (
    "不要",
    "无需",
    "不用",
    "只用",
    "只需",
    "查不到",
    "如果查不到",
    "若查不到",
    "每个结论",
    "每项结论",
    "必须附",
    "请附",
    "输出格式",
)

_AMBIGUOUS_REQUESTS = {
    "继续",
    "处理一下",
    "帮我看看",
    "看看",
    "分析一下",
    "怎么搞",
    "怎么办",
    "搞一下",
    "查一下",
}

_PRONOUN_PATTERN = re.compile(r"^(?:请|再|然后)?\s*(?:把)?(?:它|这个|该项|该文件|这篇|这份)")


def plan_intents(query: str) -> IntentPlan:
    """Build a conservative deterministic plan without executing side effects.

    This v0 parser is deliberately recall-oriented: it preserves every explicit
    request, keeps control clauses as constraints, and only creates dependency
    edges for explicit serial connectors. A model may enrich the plan later, but
    it must not change the deterministic task count or ordering without an
    auditable reason.
    """

    original = re.sub(r"\s+", " ", str(query or "")).strip()
    if not original:
        return IntentPlan(
            original_query="",
            is_compound=False,
            intents=(),
            needs_clarification=True,
            warnings=("empty_query",),
        )

    global_constraints = tuple(_extract_constraints(original))
    segments = _split_atomic_segments(original)
    executable_segments = [item for item in segments if not _is_control_clause(item[0])]
    if not executable_segments:
        executable_segments = [(original, "")]

    intents: List[AtomicIntent] = []
    previous_id = ""
    anchor = ""
    for index, (raw_text, connector) in enumerate(executable_segments, start=1):
        text = _clean_task_text(raw_text)
        if not text:
            continue
        intent_id = f"i{index}"
        dependencies: Tuple[str, ...] = ()
        if previous_id and connector in _DEPENDENCY_CONNECTORS:
            dependencies = (previous_id,)

        needs_context = _needs_context(text)
        objective = text
        if needs_context and anchor:
            objective = _resolve_pronoun(text, anchor)
            needs_context = objective == text

        local_constraints = tuple(
            constraint for constraint in _extract_constraints(text) if constraint not in global_constraints
        )
        requires_confirmation = _requires_confirmation(text)
        intents.append(
            AtomicIntent(
                id=intent_id,
                text=text,
                objective=objective,
                route=_infer_route(text),
                dependencies=dependencies,
                constraints=local_constraints,
                parallelizable=not dependencies,
                requires_confirmation=requires_confirmation,
                needs_context=needs_context,
            )
        )
        previous_id = intent_id
        anchor = _extract_anchor(objective) or anchor

    compact = re.sub(r"\s+", "", original.lower()).strip("。！？!?；;")
    clarification = compact in _AMBIGUOUS_REQUESTS or any(intent.needs_context for intent in intents)
    warnings: List[str] = []
    if clarification:
        warnings.append("insufficient_context")
    if any(intent.requires_confirmation for intent in intents):
        warnings.append("confirmation_required_before_side_effect")
    _validate_plan(intents)
    return IntentPlan(
        original_query=original,
        is_compound=len(intents) > 1,
        intents=tuple(intents),
        global_constraints=global_constraints,
        needs_clarification=clarification,
        warnings=tuple(warnings),
    )


def _split_atomic_segments(text: str) -> List[Tuple[str, str]]:
    """Return ``(segment, connector_from_previous)`` while avoiding list splitting."""

    strong_parts = re.split(r"(?<=[？?；;])\s*|\n+", text)
    result: List[Tuple[str, str]] = []
    pending_connector = ""
    for strong_part in strong_parts:
        part = strong_part.strip(" ，,；;。")
        if not part:
            continue
        cursor = 0
        connector_for_current = pending_connector
        for match in _CONNECTOR_PATTERN.finditer(part):
            suffix = part[match.end():].lstrip(" ，,")
            connector = match.group(1)
            if not suffix or not _starts_distinct_task(suffix, connector):
                continue
            prefix = part[cursor:match.start()].strip(" ，,")
            if prefix:
                result.append((prefix, connector_for_current))
            connector_for_current = connector
            cursor = match.end()
        tail = part[cursor:].strip(" ，,")
        if tail:
            # A comma followed by a new imperative is also a task boundary.
            comma_parts = _split_imperative_commas(tail)
            for offset, comma_part in enumerate(comma_parts):
                result.append((comma_part, connector_for_current if offset == 0 else "然后"))
        pending_connector = ""
    return _deduplicate_segments(result)


def _starts_distinct_task(suffix: str, connector: str) -> bool:
    compact = suffix.strip()
    if re.match(r"^(?:把)?(?:它|这个|该项|该文件|这篇|这份).*(?:删|退|改|移动|发送)", compact):
        return True
    if re.match(r"^把.+(?:写|生成|保存|发送|删除|改)", compact):
        return True
    if re.match(r"^基于.+(?:生成|总结|回答|写|计算|比较)", compact):
        return True
    if re.match(r"^用(?:网页|知识库|工具|代码|它|这个)", compact):
        return True
    if connector in _DEPENDENCY_CONNECTORS:
        return bool(_TASK_START.match(compact))
    # "以及图片、音频" is a list, while "以及告诉我..." is a new task.
    return bool(_TASK_START.match(compact))


def _split_imperative_commas(text: str) -> List[str]:
    parts: List[str] = []
    cursor = 0
    for match in re.finditer(r"[,，]", text):
        suffix = text[match.end():].strip()
        prefix = text[cursor:match.start()].strip()
        if prefix and _TASK_START.match(suffix) and not _is_control_clause(suffix):
            parts.append(prefix)
            cursor = match.end()
    tail = text[cursor:].strip()
    if tail:
        parts.append(tail)
    return parts or [text]


def _deduplicate_segments(segments: Iterable[Tuple[str, str]]) -> List[Tuple[str, str]]:
    result: List[Tuple[str, str]] = []
    seen = set()
    for text, connector in segments:
        normalized = re.sub(r"\s+", " ", text).strip(" ，,；;。")
        if len(normalized) < 2 or normalized in seen:
            continue
        seen.add(normalized)
        result.append((normalized, connector))
    return result


def _clean_task_text(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip(" ，,；;。")


def _is_control_clause(text: str) -> bool:
    compact = re.sub(r"\s+", "", str(text or ""))
    return compact.startswith(_CONTROL_PREFIXES)


def _extract_constraints(text: str) -> List[str]:
    compact = re.sub(r"\s+", "", str(text or "").lower())
    constraints: List[str] = []
    rules: Sequence[Tuple[str, Sequence[str]]] = (
        ("no_network", ("不要联网", "无需联网", "不用联网", "不要访问外网", "禁止联网", "全程离线", "只用知识库")),
        ("no_download", ("不要下载", "无需下载", "不用下载", "不要真正下载", "不要保存pdf")),
        ("dry_run", ("预演", "dry-run", "dryrun", "不要真正", "先别实际", "不要实际", "只列候选")),
        ("cite_sources", ("给出来源", "附来源", "来源链接", "官方链接", "github链接")),
        ("explicit_uncertainty", ("查不到就明确", "无法确认就说明", "没有证据就说明")),
        ("knowledge_only", ("只用知识库", "仅用知识库")),
        ("output_markdown", ("写成markdown", "转成markdown", "输出markdown", "整理为markdown", "用markdown", "markdown汇总")),
        ("output_word", ("生成word", "写入word", "输出word", "word日报", "word报告")),
        ("output_table", ("写成表格", "输出表格", "按表格", "表格汇总")),
        ("no_side_effects", ("不要执行", "不执行", "不要修改", "不落盘")),
    )
    for label, markers in rules:
        if any(marker in compact for marker in markers):
            constraints.append(label)
    if "no_network" in constraints and "knowledge_only" not in constraints and any(
        marker in compact for marker in ("知识库", "上传文档", "内部文档", "内部手册")
    ):
        constraints.append("knowledge_only")
    return constraints


def _infer_route(text: str) -> str:
    compact = re.sub(r"\s+", "", str(text or "").lower())
    if any(marker in compact for marker in ("删除", "删了", "删掉", "退款", "退了", "退掉", "发送邮件", "发布", "提交", "推送", "创建任务", "创建一个")):
        return "tool"
    if any(marker in compact for marker in ("论文skill", "论文下载skill", "论文日报", "paper-daily", "下载论文", "论文下载")) or (
        "论文" in compact and any(marker in compact for marker in ("下载", "日报", "word", "候选"))
    ):
        return "skill"
    if any(marker in compact for marker in ("这张图", "图片", "截图", "音频", "语音", "录音", "识图", "转写")):
        return "multimodal"
    if any(marker in compact for marker in ("知识库", "上传文档", "技术文档", "基于文档", "文档中", "已有资料")):
        return "rag"
    plain_exec = bool(re.match(
        r"^(?:(?:请|麻烦)(?:你)?|帮我)?\s*(?:执行|运行|跑一下)\s+(?!这段代码\b|以下代码\b)(?=\S).+",
        str(text or "").strip(),
        re.I | re.S,
    )) and not bool(re.search(
        r"(?:解释|说明|介绍|为什么|为何|如何|怎么).{0,12}(?:执行|运行|终端|命令)",
        str(text or ""),
        re.I,
    ))
    if plain_exec or any(marker in compact for marker in ("天气", "几点", "执行命令", "运行命令", "python3-c", "终端", "沙箱")):
        return "tool"
    if any(marker in compact for marker in ("记住", "偏好", "帮我记", "请记")):
        return "memory"
    if any(marker in compact for marker in ("联网", "网页", "搜索", "检索", "官网", "最新", "目前", "今年", "现在世界杯")) or (
        "世界杯" in compact and any(marker in compact for marker in ("进", "参赛", "冠军", "决赛", "夺冠"))
    ):
        return "web"
    return "chat"


def _requires_confirmation(text: str) -> bool:
    compact = re.sub(r"\s+", "", str(text or "").lower())
    if any(marker in compact for marker in ("不要真正", "不要执行", "只预演", "dry-run", "dryrun")):
        return False
    return any(
        marker in compact
        for marker in (
            "删除",
            "删了",
            "删掉",
            "退款",
            "退了",
            "退掉",
            "支付",
            "付款",
            "转账",
            "发送邮件",
            "发布",
            "提交",
            "推送",
            "卸载",
        )
    )


def _needs_context(text: str) -> bool:
    compact = re.sub(r"\s+", "", str(text or ""))
    return bool(_PRONOUN_PATTERN.match(compact)) or bool(
        re.match(r"^(?:请)?(?:解释|分析|读取|识别|使用|用|计算)(?:它|这个|该项|该文件|这篇|这份)", compact)
    )


def _extract_anchor(text: str) -> str:
    value = str(text or "")
    patterns = (
        r"(订单[\w-]+)",
        r"(任务[\w\u4e00-\u9fff-]{1,24})",
        r"(文件[\w.\-\u4e00-\u9fff]{1,40})",
        r"(《[^》]{1,80}》)",
        r"(?:知识库中的|解释|搜索|查找|查询|查)([A-Za-z][A-Za-z0-9_+.-]{1,40})",
    )
    for pattern in patterns:
        match = re.search(pattern, value, re.IGNORECASE)
        if match:
            return match.group(1).strip()
    return ""


def _resolve_pronoun(text: str, anchor: str) -> str:
    return re.sub(r"(?:它|这个|该项|该文件|这篇|这份)", anchor, text, count=1)


def _validate_plan(intents: Sequence[AtomicIntent]) -> None:
    ids = {intent.id for intent in intents}
    visited = set()
    for intent in intents:
        if not intent.text or intent.id in visited:
            raise ValueError("invalid intent plan: empty or duplicate atomic intent")
        visited.add(intent.id)
        if intent.id in intent.dependencies or any(dep not in ids for dep in intent.dependencies):
            raise ValueError("invalid intent plan: dependency edge")


__all__ = ["AtomicIntent", "IntentPlan", "plan_intents"]
