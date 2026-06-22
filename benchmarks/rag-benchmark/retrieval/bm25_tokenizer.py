"""Mixed Chinese/English tokenizer for benchmark BM25 retrieval."""

from __future__ import annotations

import re
from typing import List

import jieba


_TECH_RE = re.compile(
    r"[A-Za-z][A-Za-z0-9_]*(?:[./:-][A-Za-z0-9_]+)+|[A-Za-z][A-Za-z0-9_]*"
)
_PUNCT_RE = re.compile(r"^[\W_]+$", re.UNICODE)
_CHINESE_STOPWORDS = {
    "的",
    "了",
    "和",
    "与",
    "或",
    "在",
    "中",
    "时",
    "为",
    "是",
    "有",
    "什么",
    "如何",
    "哪个",
    "哪些",
    "应该",
    "一个",
    "多个",
    "使用",
    "进行",
    "通过",
}


def _normalize_token(token: str) -> str:
    return token.strip().lower()


def mixed_tokenize(text: str) -> List[str]:
    """Tokenize technical text while preserving code-like English terms."""
    text = text or ""
    tokens: List[str] = []

    protected_spans = []
    for match in _TECH_RE.finditer(text):
        token = _normalize_token(match.group(0))
        if len(token) < 2:
            continue
        tokens.append(token)
        if any(sep in token for sep in (".", "/", ":", "-")):
            tokens.extend(
                part
                for part in re.split(r"[./:-]+", token)
                if len(part) >= 2
            )
        protected_spans.append(match.span())

    chars = list(text)
    for start, end in protected_spans:
        for index in range(start, end):
            chars[index] = " "
    chinese_text = "".join(chars)

    for raw in jieba.cut(chinese_text):
        token = _normalize_token(raw)
        if not token or token in _CHINESE_STOPWORDS:
            continue
        if _PUNCT_RE.match(token):
            continue
        tokens.append(token)

    return tokens
