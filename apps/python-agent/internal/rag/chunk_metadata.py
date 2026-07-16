"""Stable structural metadata for RAG chunks."""

from __future__ import annotations

import hashlib
import posixpath
import re
from typing import Dict, List
from urllib.parse import urlsplit, urlunsplit


HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$", flags=re.MULTILINE)


def section_at(text: str, offset: int, *, fallback_title: str = "") -> Dict[str, object]:
    """Return the Markdown heading path active at a character offset."""
    stack: List[str] = []
    for match in HEADING_RE.finditer(text or ""):
        if match.start() > max(0, int(offset or 0)):
            break
        level = len(match.group(1))
        title = re.sub(r"[`*_]", "", match.group(2)).strip()
        stack = stack[: level - 1]
        stack.append(title)
    if not stack and fallback_title:
        stack = [str(fallback_title).strip()]
    return {
        "section_title_path": stack,
        "section_heading": stack[-1] if stack else "",
    }


def logical_source_id(
    *,
    doc_id: str = "",
    source_path: str = "",
    source_url: str = "",
    repo_url: str = "",
) -> str:
    """Build one stable group key for fragments of the same physical source."""
    path = _normalize_path(source_path)
    # Repository hosts used by the corpus (GitHub/GitLab) treat owner/repo
    # identity case-insensitively; normalize fragments and ref query strings.
    repo = _normalize_url(repo_url).lower()
    url = _normalize_url(source_url)
    if repo and path:
        basis = f"repo:{repo}|path:{path}"
    elif url:
        basis = f"url:{url}"
    elif path and path not in {"upload", "rag", "agent_document"}:
        basis = f"path:{path}"
    else:
        basis = f"doc:{str(doc_id or path or 'unknown').strip().lower()}"
    digest = hashlib.sha256(basis.encode("utf-8")).hexdigest()[:20]
    return f"source_{digest}"


def _normalize_path(value: str) -> str:
    text = str(value or "").strip().replace("\\", "/")
    if not text:
        return ""
    normalized = posixpath.normpath("/" + text).lstrip("/")
    return normalized.lower()


def _normalize_url(value: str) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    parsed = urlsplit(text)
    path = re.sub(r"/{2,}", "/", parsed.path or "/").rstrip("/") or "/"
    return urlunsplit((parsed.scheme.lower(), parsed.netloc.lower(), path, "", ""))
