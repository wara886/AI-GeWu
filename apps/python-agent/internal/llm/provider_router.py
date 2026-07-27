"""Capability-aware provider routing for read-only multimodal requests."""

from __future__ import annotations

import base64
import json
import math
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import requests


VISION_SYSTEM_PROMPT = (
    "你是严谨的多模态助手。区分图片中可见事实与推断；无法辨认时明确说明。"
)


@dataclass(frozen=True)
class VisionProviderSpec:
    route_id: str
    provider: str
    api_url: str
    api_key: str = field(repr=False)
    model: str = ""
    timeout_s: int = 120
    reasoning_effort: str = ""
    stream: bool = False

    @property
    def configured(self) -> bool:
        key = str(self.api_key or "").strip()
        return bool(
            str(self.api_url or "").strip()
            and key
            and key.lower() not in {"your-api-key", "changeme", "placeholder"}
            and str(self.model or "").strip()
        )


@dataclass(frozen=True)
class VisionRouteResult:
    text: str
    usage: Dict[str, Any]
    trace: Dict[str, Any]


class ProviderRoutingError(RuntimeError):
    def __init__(self, message: str, attempts: Iterable[Dict[str, Any]]):
        super().__init__(message)
        self.attempts = [dict(item) for item in attempts]


class _ProviderCallError(RuntimeError):
    def __init__(
        self,
        reason: str,
        *,
        failover_allowed: bool,
        open_circuit: bool,
        status_code: int = 0,
    ):
        super().__init__(reason)
        self.reason = reason
        self.failover_allowed = bool(failover_allowed)
        self.open_circuit = bool(open_circuit)
        self.status_code = int(status_code or 0)


class VisionProviderRouter:
    """Route one image request through independently isolated providers."""

    def __init__(
        self,
        providers: Iterable[VisionProviderSpec],
        *,
        circuit_cooldown_s: int = 60,
        post: Optional[Callable[..., Any]] = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.providers = self._deduplicate(providers)
        self.circuit_cooldown_s = max(1, int(circuit_cooldown_s or 60))
        self._post = post or requests.post
        self._clock = clock
        self._lock = threading.RLock()
        self._blocked_until: Dict[str, float] = {}
        self._blocked_reason: Dict[str, str] = {}
        self._last_health: Dict[str, str] = {}

    @classmethod
    def from_config(cls, cfg: Any) -> "VisionProviderRouter":
        order = cls._normalized_order(getattr(cfg, "vision_provider_order", None))
        timeout_s = max(
            1,
            int(getattr(cfg, "vision_timeout_s", 0) or getattr(cfg, "llm_timeout_s", 120) or 120),
        )
        primary_provider = str(
            getattr(cfg, "vision_provider", "") or getattr(cfg, "llm_provider", "") or "openai-compatible"
        ).strip()
        primary_model = str(getattr(cfg, "vision_model", "") or getattr(cfg, "llm_model", "")).strip()
        if "mimo" in primary_provider.lower():
            supported = {"mimo-v2.5", "mimo-v2-omni"}
            if primary_model not in supported:
                primary_model = str(getattr(cfg, "mimo_vision_model", "") or "mimo-v2.5").strip()
        primary_effort = str(
            getattr(cfg, "vision_reasoning_effort", "")
            or getattr(cfg, "llm_reasoning_effort", "")
        ).strip().lower()
        configured_stream = getattr(cfg, "vision_stream", None)
        primary = VisionProviderSpec(
            route_id="primary",
            provider=primary_provider,
            api_url=_chat_completions_url(
                str(getattr(cfg, "vision_api_url", "") or getattr(cfg, "llm_api_url", ""))
            ),
            api_key=str(getattr(cfg, "vision_api_key", "") or getattr(cfg, "llm_api_key", "")),
            model=primary_model,
            timeout_s=timeout_s,
            reasoning_effort=primary_effort,
            stream=bool(primary_effort) if configured_stream is None else bool(configured_stream),
        )
        mimo = VisionProviderSpec(
            route_id="mimo",
            provider="mimo",
            api_url=_chat_completions_url(str(getattr(cfg, "mimo_api_url", ""))),
            api_key=str(getattr(cfg, "mimo_api_key", "")),
            model=str(getattr(cfg, "mimo_vision_model", "") or "mimo-v2.5").strip(),
            timeout_s=timeout_s,
            stream=False,
        )
        known = {"primary": primary, "mimo": mimo}
        return cls(
            [known[item] for item in order if item in known],
            circuit_cooldown_s=int(getattr(cfg, "vision_circuit_cooldown_s", 60) or 60),
        )

    def analyze(self, image: bytes, mime_type: str, prompt: str) -> VisionRouteResult:
        encoded = base64.b64encode(bytes(image)).decode("ascii")
        content = [
            {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{encoded}"}},
            {"type": "text", "text": str(prompt or "请准确描述并分析这张图片。")},
        ]
        attempts: List[Dict[str, Any]] = []
        failed_configured_provider = False
        for spec in self.providers:
            if not spec.configured:
                attempts.append(self._attempt(spec, "skipped", "not_configured"))
                continue
            blocked_for, blocked_reason = self._circuit_state(spec.route_id)
            if blocked_for > 0:
                attempts.append(
                    self._attempt(
                        spec,
                        "circuit_open",
                        blocked_reason or "provider_unavailable",
                        retry_after_s=max(1, int(blocked_for)),
                    )
                )
                failed_configured_provider = True
                continue

            started = self._clock()
            try:
                text, usage = self._call(spec, content)
            except _ProviderCallError as exc:
                latency_ms = max(0, int((self._clock() - started) * 1000))
                attempts.append(
                    self._attempt(
                        spec,
                        "failed",
                        exc.reason,
                        status_code=exc.status_code,
                        latency_ms=latency_ms,
                    )
                )
                failed_configured_provider = True
                if exc.open_circuit:
                    self._open_circuit(spec.route_id, exc.reason)
                if exc.failover_allowed:
                    continue
                raise ProviderRoutingError(
                    f"视觉请求被 {spec.provider or spec.route_id} 拒绝（{exc.reason}）",
                    attempts,
                ) from exc

            latency_ms = max(0, int((self._clock() - started) * 1000))
            attempts.append(self._attempt(spec, "success", "", latency_ms=latency_ms))
            self._close_circuit(spec.route_id)
            return VisionRouteResult(
                text=text,
                usage=usage,
                trace={
                    "capability": "vision",
                    "selected_route": spec.route_id,
                    "selected_provider": spec.provider,
                    "selected_model": spec.model,
                    "fallback_used": failed_configured_provider,
                    "fallback_attempted": failed_configured_provider,
                    "attempts": attempts,
                },
            )

        configured = any(spec.configured for spec in self.providers)
        message = (
            "所有已配置的视觉 Provider 暂时不可用"
            if configured
            else "没有配置可用的视觉 Provider"
        )
        raise ProviderRoutingError(message, attempts)

    def status(self) -> Dict[str, Any]:
        rows: List[Dict[str, Any]] = []
        for spec in self.providers:
            blocked_for, reason = self._circuit_state(spec.route_id)
            if not spec.configured:
                health = "not_configured"
            elif blocked_for > 0:
                health = "circuit_open"
            else:
                health = self._last_health.get(spec.route_id, "unchecked")
            rows.append({
                "route": spec.route_id,
                "provider": spec.provider,
                "model": spec.model,
                "configured": spec.configured,
                "routing_eligible": bool(spec.configured and blocked_for <= 0),
                "health": health,
                "circuit_open": bool(blocked_for > 0),
                "retry_after_s": max(0, int(math.ceil(blocked_for))),
                "reason": reason if blocked_for > 0 else "",
            })
        return {"capability": "vision", "provider_order": [item.route_id for item in self.providers], "providers": rows}

    def _call(self, spec: VisionProviderSpec, content: List[Dict[str, Any]]) -> Tuple[str, Dict[str, Any]]:
        payload: Dict[str, Any] = {
            "model": spec.model,
            "messages": [
                {"role": "system", "content": VISION_SYSTEM_PROMPT},
                {"role": "user", "content": content},
            ],
            "max_completion_tokens": 4096,
        }
        if spec.reasoning_effort in {"low", "medium", "high"}:
            payload["reasoning_effort"] = spec.reasoning_effort
        if spec.stream:
            payload["stream"] = True
            payload["stream_options"] = {"include_usage": True}
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {spec.api_key}"}
        try:
            response = self._post(
                spec.api_url,
                headers=headers,
                json=payload,
                timeout=spec.timeout_s,
                stream=spec.stream,
            )
        except (requests.Timeout, requests.ConnectionError) as exc:
            raise _ProviderCallError(
                "transport_unavailable", failover_allowed=True, open_circuit=True,
            ) from exc
        except requests.RequestException as exc:
            raise _ProviderCallError(
                "provider_unavailable", failover_allowed=True, open_circuit=True,
            ) from exc

        try:
            status_code = int(getattr(response, "status_code", 0) or 0)
            if status_code != 200:
                body = str(getattr(response, "text", "") or "")[:2000]
                raise _classify_http_error(status_code, body)
            if spec.stream:
                return self._parse_stream(response)
            data = response.json()
        except (ValueError, json.JSONDecodeError) as exc:
            raise _ProviderCallError(
                "invalid_provider_response", failover_allowed=True, open_circuit=True,
            ) from exc
        finally:
            close = getattr(response, "close", None)
            if callable(close):
                close()
        return self._parse_response_object(data)

    @staticmethod
    def _parse_stream(response: Any) -> Tuple[str, Dict[str, Any]]:
        chunks: List[str] = []
        usage: Dict[str, Any] = {}
        pending = ""
        for raw_line in response.iter_lines(decode_unicode=False):
            if not raw_line:
                continue
            line = raw_line.decode("utf-8", errors="replace") if isinstance(raw_line, bytes) else str(raw_line)
            line = line.strip()
            if line.startswith("data:"):
                line = line[5:].strip()
            elif line.startswith(":"):
                continue
            if not line:
                continue
            if line == "[DONE]":
                break
            pending += line
            try:
                data = json.loads(pending)
                pending = ""
            except json.JSONDecodeError:
                continue
            if data.get("error"):
                error = data.get("error") or {}
                raise _classify_http_error(0, json.dumps(error, ensure_ascii=False))
            if _content_filtered(data):
                raise _ProviderCallError(
                    "content_rejected", failover_allowed=False, open_circuit=False,
                )
            if isinstance(data.get("usage"), dict):
                usage = dict(data["usage"])
            for choice in data.get("choices") or []:
                value = (choice.get("delta") or {}).get("content")
                if value is None:
                    value = (choice.get("message") or {}).get("content")
                chunks.extend(_content_text(value))
        text = "".join(chunks).strip()
        if not text:
            raise _ProviderCallError(
                "empty_provider_response", failover_allowed=True, open_circuit=True,
            )
        return text, usage

    @staticmethod
    def _parse_response_object(data: Any) -> Tuple[str, Dict[str, Any]]:
        if not isinstance(data, dict):
            raise _ProviderCallError(
                "invalid_provider_response", failover_allowed=True, open_circuit=True,
            )
        if data.get("error"):
            raise _classify_http_error(0, json.dumps(data.get("error"), ensure_ascii=False))
        if _content_filtered(data):
            raise _ProviderCallError(
                "content_rejected", failover_allowed=False, open_circuit=False,
            )
        chunks: List[str] = []
        for choice in data.get("choices") or []:
            chunks.extend(_content_text((choice.get("message") or {}).get("content")))
        text = "".join(chunks).strip()
        if not text:
            raise _ProviderCallError(
                "empty_provider_response", failover_allowed=True, open_circuit=True,
            )
        usage = dict(data.get("usage") or {}) if isinstance(data.get("usage"), dict) else {}
        return text, usage

    def _circuit_state(self, route_id: str) -> Tuple[float, str]:
        with self._lock:
            remaining = float(self._blocked_until.get(route_id, 0.0)) - self._clock()
            if remaining <= 0:
                self._blocked_until.pop(route_id, None)
                self._blocked_reason.pop(route_id, None)
                if self._last_health.get(route_id) == "circuit_open":
                    self._last_health[route_id] = "unchecked"
                return 0.0, ""
            return remaining, self._blocked_reason.get(route_id, "provider_unavailable")

    def _open_circuit(self, route_id: str, reason: str) -> None:
        with self._lock:
            self._blocked_until[route_id] = max(
                self._blocked_until.get(route_id, 0.0),
                self._clock() + self.circuit_cooldown_s,
            )
            self._blocked_reason[route_id] = str(reason or "provider_unavailable")
            self._last_health[route_id] = "circuit_open"

    def _close_circuit(self, route_id: str) -> None:
        with self._lock:
            self._blocked_until.pop(route_id, None)
            self._blocked_reason.pop(route_id, None)
            self._last_health[route_id] = "healthy"

    @staticmethod
    def _attempt(spec: VisionProviderSpec, status: str, reason: str, **extra: Any) -> Dict[str, Any]:
        row = {
            "route": spec.route_id,
            "provider": spec.provider,
            "model": spec.model,
            "status": status,
            "reason": reason,
        }
        row.update({key: value for key, value in extra.items() if value not in {None, "", 0}})
        return row

    @staticmethod
    def _normalized_order(raw: Any) -> List[str]:
        values = raw if isinstance(raw, (list, tuple)) else str(raw or "primary,mimo").split(",")
        aliases = {"main": "primary", "agi": "primary", "terra": "primary"}
        result: List[str] = []
        for value in values:
            item = aliases.get(str(value).strip().lower(), str(value).strip().lower())
            if item in {"primary", "mimo"} and item not in result:
                result.append(item)
        return result or ["primary", "mimo"]

    @staticmethod
    def _deduplicate(providers: Iterable[VisionProviderSpec]) -> List[VisionProviderSpec]:
        result: List[VisionProviderSpec] = []
        seen = set()
        for spec in providers:
            fingerprint = (spec.api_url, spec.model, spec.api_key)
            if spec.configured and fingerprint in seen:
                continue
            if spec.configured:
                seen.add(fingerprint)
            result.append(spec)
        return result


def _chat_completions_url(value: str) -> str:
    url = str(value or "").strip().rstrip("/")
    if not url or url.endswith("/chat/completions"):
        return url
    return f"{url}/chat/completions"


def _content_text(value: Any) -> List[str]:
    if isinstance(value, str):
        return [value]
    if not isinstance(value, list):
        return []
    result: List[str] = []
    for item in value:
        if isinstance(item, dict) and item.get("type") in {"text", "output_text"}:
            text = item.get("text")
            if text:
                result.append(str(text))
    return result


def _content_filtered(data: Dict[str, Any]) -> bool:
    blocked_reasons = {"content_filter", "content_filtered", "safety", "blocked"}
    return any(
        str((choice or {}).get("finish_reason") or "").strip().lower() in blocked_reasons
        for choice in data.get("choices") or []
        if isinstance(choice, dict)
    )


def _classify_http_error(status_code: int, body: str) -> _ProviderCallError:
    status = int(status_code or 0)
    lowered = str(body or "").lower()
    if any(marker in lowered for marker in ("content policy", "safety policy", "moderation", "content_filter")):
        return _ProviderCallError(
            "content_rejected", failover_allowed=False, open_circuit=False, status_code=status,
        )
    if any(marker in lowered for marker in ("invalid api key", "authentication", "unauthorized")):
        return _ProviderCallError(
            "authentication_rejected", failover_allowed=True, open_circuit=True, status_code=status,
        )
    if any(marker in lowered for marker in ("insufficient_quota", "insufficient balance", "quota exhausted")):
        return _ProviderCallError(
            "insufficient_balance", failover_allowed=True, open_circuit=True, status_code=status,
        )
    if any(marker in lowered for marker in ("rate limit", "rate_limit", "too many requests")):
        return _ProviderCallError(
            "rate_limited", failover_allowed=True, open_circuit=True, status_code=status,
        )
    if status == 401:
        return _ProviderCallError(
            "authentication_rejected", failover_allowed=True, open_circuit=True, status_code=status,
        )
    if status == 402:
        return _ProviderCallError(
            "insufficient_balance", failover_allowed=True, open_circuit=True, status_code=status,
        )
    if status == 403:
        return _ProviderCallError(
            "access_forbidden", failover_allowed=True, open_circuit=True, status_code=status,
        )
    if status == 429:
        return _ProviderCallError(
            "rate_limited", failover_allowed=True, open_circuit=True, status_code=status,
        )
    if status in {404, 408, 409, 425} or 500 <= status <= 599:
        return _ProviderCallError(
            "provider_unavailable", failover_allowed=True, open_circuit=True, status_code=status,
        )
    capability_markers = (
        "does not support image",
        "image input is not supported",
        "vision not supported",
        "multimodal not supported",
        "unsupported content type: image_url",
        "model does not support",
    )
    if any(marker in lowered for marker in capability_markers):
        return _ProviderCallError(
            "vision_unsupported", failover_allowed=True, open_circuit=True, status_code=status,
        )
    return _ProviderCallError(
        "invalid_request", failover_allowed=False, open_circuit=False, status_code=status,
    )
