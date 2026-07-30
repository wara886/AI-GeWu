"""Typed attachment context passed between transport, application and Agent layers.

The parsed file remains an external artifact.  This contract carries only the
bounded, source-addressable context needed by the current run.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping


ACTIVE_ATTACHMENT_LIMIT = 8
ATTACHMENT_KINDS = frozenset({"image", "audio", "document", "video"})
IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp"})
AUDIO_SUFFIXES = frozenset({".mp3", ".wav"})
VIDEO_SUFFIXES = frozenset({".mp4", ".mov", ".webm", ".m4v"})
DOCUMENT_SUFFIXES = frozenset({
    ".txt", ".md", ".markdown", ".rst", ".adoc", ".pdf", ".docx", ".pptx", ".xlsx",
    ".py", ".c", ".h", ".cpp", ".cc", ".hpp", ".m", ".mm", ".java", ".go", ".rs",
    ".js", ".jsx", ".ts", ".tsx", ".vue", ".sql", ".sh", ".json", ".yaml", ".yml",
    ".toml", ".ini", ".cfg",
})


def _bounded(value: Any, limit: int) -> str:
    return str(value or "").strip()[:limit]


def attachment_kind_from_filename(filename: str, mime_type: str = "", document_kind: str = "") -> str:
    mime = str(mime_type or "").strip().lower()
    suffix = Path(str(filename or "")).suffix.lower()
    if document_kind or suffix in DOCUMENT_SUFFIXES:
        return "document"
    if mime.startswith("video/") or suffix in VIDEO_SUFFIXES:
        return "video"
    if mime.startswith("audio/") or suffix in AUDIO_SUFFIXES:
        return "audio"
    if mime.startswith("image/") or suffix in IMAGE_SUFFIXES:
        return "image"
    return "document"


@dataclass(frozen=True)
class AttachmentContext:
    attachment_id: str = ""
    artifact_id: str = ""
    kind: str = "document"
    document_kind: str = ""
    filename: str = "附件"
    mime_type: str = ""
    prompt: str = ""
    answer: str = ""
    parser: str = ""
    sha256: str = ""
    scope: str = "session"

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "AttachmentContext":
        filename = _bounded(value.get("filename") or "附件", 200)
        document_kind = _bounded(value.get("document_kind"), 40).lower()
        mime_type = _bounded(value.get("mime_type"), 120).lower()
        raw_kind = _bounded(value.get("kind"), 20).lower()
        inferred = attachment_kind_from_filename(filename, mime_type, document_kind)
        # Old clients persisted every non-audio item as image.  A document
        # suffix is stronger evidence than that legacy label.
        kind = inferred if inferred != "document" or raw_kind not in ATTACHMENT_KINDS else raw_kind
        if document_kind or Path(filename).suffix.lower() in DOCUMENT_SUFFIXES:
            kind = "document"
        if kind not in ATTACHMENT_KINDS:
            kind = inferred
        scope = _bounded(value.get("scope") or "session", 20).lower()
        return cls(
            attachment_id=_bounded(value.get("attachment_id"), 80),
            artifact_id=_bounded(value.get("artifact_id"), 80),
            kind=kind,
            document_kind=document_kind,
            filename=filename,
            mime_type=mime_type,
            prompt=_bounded(value.get("prompt"), 1200),
            answer=_bounded(value.get("answer"), 6000),
            parser=_bounded(value.get("parser"), 120),
            sha256=_bounded(value.get("sha256"), 64).lower(),
            scope="current_turn" if scope == "current_turn" else "session",
        )

    def to_dict(self) -> Dict[str, str]:
        return asdict(self)

    @property
    def stable_id(self) -> str:
        return self.attachment_id or self.artifact_id or self.sha256 or self.filename

    @property
    def display_kind(self) -> str:
        if self.kind == "audio":
            return "音频"
        if self.kind == "image":
            return "图片"
        if self.kind == "video":
            return "视频"
        suffix = self.document_kind.upper() if self.document_kind else Path(self.filename).suffix.lstrip(".").upper()
        return f"{suffix} 文档" if suffix else "文档"


def normalize_attachment_contexts(
    values: Iterable[Mapping[str, Any]], *, limit: int = ACTIVE_ATTACHMENT_LIMIT,
) -> List[Dict[str, str]]:
    """Normalize, deduplicate and retain the most recent active contexts."""
    normalized: List[AttachmentContext] = []
    positions: Dict[str, int] = {}
    for value in values or []:
        if not isinstance(value, Mapping):
            continue
        item = AttachmentContext.from_mapping(value)
        if not item.answer:
            continue
        key = item.stable_id
        if key in positions:
            normalized[positions[key]] = item
        else:
            positions[key] = len(normalized)
            normalized.append(item)
    return [item.to_dict() for item in normalized[-max(1, int(limit or 1)):]]
