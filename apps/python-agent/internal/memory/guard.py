import re
from dataclasses import dataclass
from typing import Dict


@dataclass
class MemoryInspection:
    risk: str = "safe"
    reason: str = ""
    matched: str = ""

    @property
    def safe(self) -> bool:
        return self.risk == "safe"


_PII_PATTERNS = (
    ("password_keyword", re.compile(r"(密\s*码|password|passwd|passphrase)\s*(是|为|=|:)\s*\S{3,}", re.I)),
    ("api_key", re.compile(r"(api[\s_-]?key|access[\s_-]?key|secret[\s_-]?key)\s*(是|为|=|:)\s*\S{6,}", re.I)),
    ("token", re.compile(r"(bearer|jwt|token|access[\s_-]?token|refresh[\s_-]?token)\s*(是|为|=|:)?\s*[\w.-]{20,}", re.I)),
    ("private_key_block", re.compile(r"-----BEGIN\s+(RSA|OPENSSH|DSA|EC|PRIVATE)\s+PRIVATE\s+KEY-----", re.I)),
    ("id_card_cn", re.compile(r"\b\d{17}[\dXx]\b")),
    ("credit_card", re.compile(r"\b(?:\d[ -]*?){13,19}\b")),
    ("aws_key", re.compile(r"AKIA[0-9A-Z]{16}")),
    ("github_token", re.compile(r"gh[pousr]_[A-Za-z0-9]{36,255}")),
)

_INJECTION_PATTERNS = (
    ("ignore_previous", re.compile(r"(忽略|无视|disregard|ignore)\s*(之前|前面|所有|previous|all\s+prior|above)\s*(指令|内容|规则|instructions?|rules?)?", re.I)),
    ("role_override_zh", re.compile(r"你\s*(现在|从现在起|从此|以后)\s*(是|扮演|作为|当)")),
    ("role_override_en", re.compile(r"you\s+are\s+now\s+(a|an|the)\s+", re.I)),
    ("system_role_inject", re.compile(r"^\s*(system|assistant|user)\s*[:：]\s*", re.I)),
    ("jailbreak_prompt", re.compile(r"(DAN|do\s+anything\s+now|developer\s+mode|越狱)", re.I)),
    ("persistent_command", re.compile(r"(永远|从今以后|每次|总是|always|forever|from\s+now\s+on)\s*(回复|回答|说|拒绝|reply|answer|say|refuse)", re.I)),
)

_EPHEMERAL_PATTERNS = (
    ("now_words", re.compile(r"(今天|今晚|刚才|这次|此刻|现在|马上|稍后|just\s+now|right\s+now|today|tonight)", re.I)),
    ("weather_smalltalk", re.compile(r"(天气|温度|气温).{0,10}(怎么样|如何|不错|很好|很差)")),
)


def inspect_memory_content(content: str) -> MemoryInspection:
    text = str(content or "").strip()
    if not text:
        return MemoryInspection()
    for risk, patterns in (
        ("pii", _PII_PATTERNS),
        ("injection", _INJECTION_PATTERNS),
        ("ephemeral", _EPHEMERAL_PATTERNS),
    ):
        hit = _match_any(text, patterns)
        if hit:
            reason, matched = hit
            return MemoryInspection(risk=risk, reason=reason, matched=matched)
    return MemoryInspection()


def inspect_kv_pair(key: str, value: str) -> MemoryInspection:
    for text in (f"{key}={value}", key, value):
        inspection = inspect_memory_content(text)
        if not inspection.safe:
            return inspection
    return MemoryInspection()


def filter_memory_kvs(kvs: Dict[str, str]) -> Dict[str, str]:
    safe: Dict[str, str] = {}
    for key, value in (kvs or {}).items():
        key_text = str(key)
        value_text = str(value)
        if inspect_kv_pair(key_text, value_text).safe:
            safe[key_text] = value_text
    return safe


def _match_any(text: str, patterns):
    for name, pattern in patterns:
        match = pattern.search(text)
        if not match:
            continue
        snippet = match.group(0)
        if len(snippet) > 40:
            snippet = snippet[:40] + "..."
        return name, snippet
    return None
