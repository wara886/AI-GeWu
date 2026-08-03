"""Stable domain contracts shared by application and runtime layers."""

from .attachments import (
    ACTIVE_ATTACHMENT_LIMIT,
    AttachmentContext,
    attachment_kind_from_filename,
    normalize_attachment_contexts,
)
from .errors import ApplicationError, ErrorEnvelope

__all__ = [
    "ACTIVE_ATTACHMENT_LIMIT",
    "AttachmentContext",
    "attachment_kind_from_filename",
    "normalize_attachment_contexts",
    "ApplicationError",
    "ErrorEnvelope",
]
