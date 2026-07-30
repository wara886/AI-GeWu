"""Safe, structured attachment parsing."""

from .parser import (
    DOCUMENT_SUFFIXES,
    AttachmentParseError,
    ParsedArtifact,
    StructuredAttachmentParser,
)

__all__ = [
    "DOCUMENT_SUFFIXES",
    "AttachmentParseError",
    "ParsedArtifact",
    "StructuredAttachmentParser",
]
