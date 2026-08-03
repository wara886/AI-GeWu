"""Transport-neutral application error contracts."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict


@dataclass(frozen=True)
class ErrorEnvelope:
    code: str
    message: str
    retryable: bool
    request_id: str = ""
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ApplicationError(Exception):
    """Expected use-case failure that can be mapped to a public response."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        status_code: int = 400,
        retryable: bool = False,
        details: Dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = str(code or "application_error")
        self.message = str(message or "请求处理失败")
        self.status_code = max(400, min(int(status_code or 400), 599))
        self.retryable = bool(retryable)
        self.details = dict(details or {})

    def envelope(self, request_id: str = "") -> ErrorEnvelope:
        return ErrorEnvelope(
            code=self.code,
            message=self.message,
            retryable=self.retryable,
            request_id=str(request_id or ""),
            details=self.details,
        )
