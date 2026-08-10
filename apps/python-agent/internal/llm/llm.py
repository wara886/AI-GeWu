# llm — LLM 客户端（OpenAI 兼容 Chat Completions + Embedding，与 main 分支 Go 版协议对齐）
import json
import base64
import logging
import os
import re
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional

import requests

from config.config import APIConfig
from internal.llm.codex_responses_cli import (
    CODEX_RESPONSES_CLI_TRANSPORT,
    CodexResponsesCLI,
)
from internal.llm.local_embedding import LocalBGEEmbedder
from internal.llm.provider_router import ProviderRoutingError, VisionProviderRouter
from internal.promptctx import TokenBudgetManager

logger = logging.getLogger(__name__)


@dataclass
class Message:
    role: str
    content: str


# Mock 向量维度（无 API Key 时使用）；务必与 cfg.rag_milvus_dim / config.yaml 中真实模型维度区分
MOCK_EMBED_DIM = 768
MODEL_UNAVAILABLE_MESSAGE = "模型服务暂时不可用，请检查账户状态或稍后重试。"


class Client:
    """LLM 客户端封装：OpenAI 兼容 Chat Completions + 火山方舟多模态 Embedding。"""

    def __init__(self, cfg: APIConfig):
        self.cfg = cfg
        self._timeout = max(1, int(getattr(cfg, "llm_timeout_s", 60) or 60))
        self._local_embedder: Optional[LocalBGEEmbedder] = None
        self._usage_local = threading.local()
        self._usage_lock = threading.RLock()
        self._provider_state_lock = threading.RLock()
        self._provider_blocked_until = 0.0
        self._provider_block_reason = ""
        self._vision_router = VisionProviderRouter.from_config(cfg)
        self._codex_cli = (
            CodexResponsesCLI(
                executable=str(getattr(cfg, "codex_cli_path", "") or ""),
                model=str(getattr(cfg, "llm_model", "") or ""),
                api_url=str(getattr(cfg, "llm_api_url", "") or ""),
                reasoning_effort=str(getattr(cfg, "llm_reasoning_effort", "") or ""),
                timeout_s=self._timeout,
            )
            if self._uses_codex_cli()
            else None
        )
        self._vision_route_local = threading.local()
        self._context_budget = TokenBudgetManager(
            model=str(getattr(cfg, "llm_model", "") or ""),
            context_window_tokens=int(getattr(cfg, "llm_context_window_tokens", 32768) or 32768),
            reserved_output_tokens=int(getattr(cfg, "llm_reserved_output_tokens", 4096) or 4096),
            enabled=bool(getattr(cfg, "context_budget_enabled", True)),
        )
        self._usage_totals = {
            "input_tokens": 0,
            "output_tokens": 0,
            "cached_tokens": 0,
            "estimated_cost": 0.0,
            "cost_configured": self._cost_configured(),
            "calls": 0,
            "components": {},
            "context_budget_calls": 0,
            "context_trimmed_tokens": 0,
        }
        self._mock_responses = {
            "你是谁": "我是一个全能 AI 助手，具备知识库、工具调用、推理、记忆和稳定执行能力。",
            "后端工程师": "后端工程师负责服务器端逻辑开发：API 设计、数据库、业务逻辑、系统架构、性能优化。",
        }

    # ── Chat ────────────────────────────────────────────────────────────────

    def chat(self, messages: List[Message], system_prompt: str = "") -> str:
        """OpenAI 兼容 /chat/completions 调用。"""
        system_prompt, messages, budget = self._prepare_text_request(system_prompt, messages)
        if not self.cfg.is_real_llm():
            answer = self._mock(messages)
            self._record_api_usage(None, messages, system_prompt, answer, context_budget=budget)
            return answer
        if self._provider_is_blocked():
            return MODEL_UNAVAILABLE_MESSAGE
        try:
            if self._codex_cli is not None:
                return self._call_codex_cli(system_prompt, messages, context_budget=budget)
            # Reasoning gateways may terminate a long non-streaming request
            # before the model produces its first byte (for example HTTP 524).
            # Aggregate SSE internally for ordinary chat while keeping the
            # strict JSON path non-streaming.
            if str(getattr(self.cfg, "llm_reasoning_effort", "") or "").strip():
                streamed = "".join(self._call_chat_stream(
                    system_prompt,
                    messages,
                    context_budget=budget,
                ))
                if streamed.strip():
                    return streamed
            return self._call_chat(system_prompt, messages, context_budget=budget)
        except Exception as e:
            logger.error("LLM API 调用失败: %s", e)
            return MODEL_UNAVAILABLE_MESSAGE

    def chat_strict(self, messages: List[Message], system_prompt: str = "") -> str:
        """Call the text provider without converting transport failures into user text."""
        system_prompt, messages, budget = self._prepare_text_request(system_prompt, messages)
        if not self.cfg.is_real_llm():
            answer = self._mock(messages)
            self._record_api_usage(None, messages, system_prompt, answer, context_budget=budget)
            return answer
        self._raise_if_provider_blocked()
        if self._codex_cli is not None:
            return self._call_codex_cli(system_prompt, messages, context_budget=budget)
        return self._call_chat(system_prompt, messages, context_budget=budget)

    def chat_json(
        self,
        messages: List[Message],
        system_prompt: str = "",
        *,
        max_completion_tokens: int = 4096,
        temperature: Optional[float] = None,
        json_schema: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Request a strict JSON object and surface transport failures to callers."""
        input_budget = max(
            512,
            int(getattr(self.cfg, "llm_context_window_tokens", 32768) or 32768)
            - max(256, int(max_completion_tokens or 4096)),
        )
        system_prompt, messages, budget = self._prepare_text_request(
            system_prompt,
            messages,
            budget_tokens=input_budget,
        )
        if not self.cfg.is_real_llm():
            answer = self._mock(messages)
            self._record_api_usage(None, messages, system_prompt, answer, context_budget=budget)
            return answer
        if self._codex_cli is not None:
            return self._call_codex_cli(
                system_prompt,
                messages,
                json_schema=json_schema,
                json_output=True,
                context_budget=budget,
            )
        response_format = {"type": "json_object"}
        if json_schema:
            response_format = {
                "type": "json_schema",
                "json_schema": {
                    "name": "structured_response",
                    "strict": True,
                    "schema": json_schema,
                },
            }
        return self._call_chat(
            system_prompt,
            messages,
            response_format=response_format,
            max_completion_tokens=max(512, int(max_completion_tokens or 4096)),
            disable_thinking=True,
            temperature=temperature,
            context_budget=budget,
        )

    def stream_chat(self, messages: List[Message], system_prompt: str = "") -> Iterator[str]:
        """Yield OpenAI-compatible streaming chat deltas, with non-stream fallback."""
        system_prompt, messages, budget = self._prepare_text_request(system_prompt, messages)
        if not self.cfg.is_real_llm():
            answer = self._mock(messages)
            self._record_api_usage(None, messages, system_prompt, answer, context_budget=budget)
            yield from _chunk_text(answer)
            return
        if self._provider_is_blocked():
            yield from _chunk_text(MODEL_UNAVAILABLE_MESSAGE)
            return
        try:
            if self._codex_cli is not None:
                answer = self._call_codex_cli(system_prompt, messages, context_budget=budget)
                yield from _chunk_text(answer)
                return
            yielded = False
            for chunk in self._call_chat_stream(
                system_prompt,
                messages,
                context_budget=budget,
            ):
                yielded = True
                yield chunk
            if yielded:
                return
        except Exception as e:
            logger.warning("LLM 流式 API 调用失败，回退到普通生成: %s", e)
            if self._provider_is_blocked():
                yield from _chunk_text(MODEL_UNAVAILABLE_MESSAGE)
                return

        try:
            answer = self._call_chat(system_prompt, messages, context_budget=budget)
        except Exception as e:
            logger.error("LLM 普通生成也失败: %s", e)
            answer = MODEL_UNAVAILABLE_MESSAGE
        yield from _chunk_text(answer)

    def chat_context(self, ctx, system_prompt: str, messages: List[Message]) -> str:
        """兼容主分支 Go 版 ChatContext。"""
        if getattr(ctx, "cancelled", False):
            return "[已中断]"
        return self.chat(messages, system_prompt=system_prompt)

    def analyze_image(self, image: bytes, mime_type: str, prompt: str) -> str:
        """Analyze an image through the configured capability-aware provider pool."""
        self._vision_route_local.last = {}
        try:
            result = self._vision_router.analyze(image, mime_type, prompt)
        except ProviderRoutingError as exc:
            self._vision_route_local.last = {
                "capability": "vision",
                "selected_route": "",
                "selected_provider": "",
                "selected_model": "",
                "fallback_used": False,
                "fallback_attempted": len([
                    item for item in exc.attempts
                    if item.get("status") in {"failed", "circuit_open"}
                ]) > 1,
                "attempts": exc.attempts,
            }
            raise RuntimeError(str(exc)) from exc
        self._vision_route_local.last = dict(result.trace)
        self._record_api_usage(
            result.usage,
            [Message(role="user", content=str(prompt or "图片分析"))],
            "视觉模型图片解析",
            result.text,
        )
        return result.text

    def last_vision_route(self) -> Dict[str, Any]:
        trace = getattr(self._vision_route_local, "last", None)
        return dict(trace) if isinstance(trace, dict) else {}

    def vision_provider_status(self) -> Dict[str, Any]:
        return self._vision_router.status()

    def transcribe_audio(self, audio: bytes, mime_type: str, *, language: str = "auto") -> str:
        """Transcribe one local MP3/WAV with the dedicated MiMo ASR model."""
        if not self.cfg.is_real_llm() or "mimo" not in str(getattr(self.cfg, "llm_provider", "") or "").lower():
            raise RuntimeError("语音转写需要配置有效的 MIMO_API_KEY")
        normalized_language = str(language or "auto").lower()
        if normalized_language not in {"auto", "zh", "en"}:
            raise ValueError("language 仅支持 auto、zh 或 en")
        encoded = base64.b64encode(bytes(audio)).decode("ascii")
        payload = {
            "model": str(os.environ.get("MIMO_ASR_MODEL") or "mimo-v2.5-asr"),
            "messages": [{
                "role": "user",
                "content": [{
                    "type": "input_audio",
                    "input_audio": {"data": f"data:{mime_type};base64,{encoded}"},
                }],
            }],
            "asr_options": {"language": normalized_language},
        }
        return self._post_content_payload(payload, usage_text="语音转写")

    def _call_content_parts(
        self,
        *,
        model: str,
        content: List[Dict[str, Any]],
        system_prompt: str,
        usage_text: str,
        max_completion_tokens: int,
    ) -> str:
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": content},
            ],
            "temperature": self.cfg.temperature,
            "max_completion_tokens": int(max_completion_tokens),
        }
        return self._post_content_payload(payload, usage_text=usage_text, system_prompt=system_prompt)

    def _post_content_payload(self, payload: Dict[str, Any], *, usage_text: str, system_prompt: str = "") -> str:
        self._raise_if_provider_blocked()
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.cfg.llm_api_key}",
        }
        resp = requests.post(self.cfg.llm_api_url, headers=headers, json=payload, timeout=self._timeout)
        if resp.status_code != 200:
            self._remember_terminal_provider_failure(resp.status_code, resp.text)
            raise RuntimeError(f"多模态 API 返回错误状态 {resp.status_code}, body: {resp.text[:1000]}")
        data = resp.json()
        if data.get("error"):
            raise RuntimeError(f"多模态 API 错误: {(data['error'] or {}).get('message')}")
        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError("多模态 API 返回空结果")
        answer = str((choices[0].get("message") or {}).get("content") or "").strip()
        if not answer:
            raise RuntimeError("多模态 API 未返回可读文本")
        self._record_api_usage(
            data.get("usage"),
            [Message(role="user", content=usage_text)],
            system_prompt,
            answer,
        )
        return answer

    def _call_chat(
        self,
        system_prompt: str,
        messages: List[Message],
        *,
        response_format: Optional[Dict[str, Any]] = None,
        max_completion_tokens: Optional[int] = None,
        disable_thinking: bool = False,
        temperature: Optional[float] = None,
        context_budget: Optional[Dict[str, Any]] = None,
    ) -> str:
        self._raise_if_provider_blocked()
        msgs: List[Dict[str, str]] = []
        if system_prompt:
            msgs.append({"role": "system", "content": system_prompt})
        msgs.extend({"role": m.role, "content": m.content} for m in messages)

        payload = {
            "model": self.cfg.llm_model,
            "messages": msgs,
            "temperature": self.cfg.temperature if temperature is None else max(0.0, min(2.0, float(temperature))),
        }
        self._apply_reasoning_effort(payload)
        if response_format:
            payload["response_format"] = response_format
        if max_completion_tokens:
            payload["max_completion_tokens"] = int(max_completion_tokens)
        if disable_thinking and "mimo" in str(self.cfg.llm_model or "").lower():
            payload["thinking"] = {"type": "disabled"}
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.cfg.llm_api_key}",
        }
        resp = requests.post(self.cfg.llm_api_url, headers=headers, json=payload, timeout=self._timeout)
        if resp.status_code != 200:
            self._remember_terminal_provider_failure(resp.status_code, resp.text)
            raise RuntimeError(f"API 返回错误状态 {resp.status_code}, body: {resp.text}")
        data = resp.json()
        if data.get("error"):
            raise RuntimeError(f"API 错误: {data['error'].get('message')}")
        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError(f"API 返回空结果, body: {resp.text}")
        answer = choices[0].get("message", {}).get("content", "")
        self._record_api_usage(
            data.get("usage"),
            messages,
            system_prompt,
            answer,
            context_budget=context_budget,
        )
        return answer

    def _call_chat_stream(
        self,
        system_prompt: str,
        messages: List[Message],
        *,
        context_budget: Optional[Dict[str, Any]] = None,
    ) -> Iterator[str]:
        self._raise_if_provider_blocked()
        msgs: List[Dict[str, str]] = []
        if system_prompt:
            msgs.append({"role": "system", "content": system_prompt})
        msgs.extend({"role": m.role, "content": m.content} for m in messages)

        payload = {
            "model": self.cfg.llm_model,
            "messages": msgs,
            "temperature": self.cfg.temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        self._apply_reasoning_effort(payload)
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.cfg.llm_api_key}",
        }
        with requests.post(
            self.cfg.llm_api_url,
            headers=headers,
            json=payload,
            timeout=self._timeout,
            stream=True,
        ) as resp:
            if resp.status_code != 200:
                self._remember_terminal_provider_failure(resp.status_code, resp.text)
                raise RuntimeError(f"API 返回错误状态 {resp.status_code}, body: {resp.text}")
            pending = ""
            collected: List[str] = []
            final_usage: Optional[Dict[str, Any]] = None
            for raw_line in resp.iter_lines(decode_unicode=False):
                if not raw_line:
                    continue
                if isinstance(raw_line, bytes):
                    line = raw_line.decode("utf-8", errors="replace").strip()
                else:
                    line = str(raw_line).strip()
                if line.startswith("data:"):
                    line = line[5:].strip()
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
                    raise RuntimeError(f"API 错误: {data['error'].get('message')}")
                if isinstance(data.get("usage"), dict):
                    final_usage = data["usage"]
                for choice in data.get("choices") or []:
                    delta = choice.get("delta") or {}
                    content = delta.get("content")
                    if content is None:
                        content = (choice.get("message") or {}).get("content")
                    if content:
                        text = str(content)
                        collected.append(text)
                        yield text
        self._record_api_usage(
            final_usage,
            messages,
            system_prompt,
            "".join(collected),
            context_budget=context_budget,
        )

    def _prepare_text_request(
        self,
        system_prompt: str,
        messages: List[Message],
        *,
        budget_tokens: int = 0,
    ) -> tuple[str, List[Message], Dict[str, Any]]:
        bounded_system, bounded_rows, diagnostics = self._context_budget.prepare_chat(
            system_prompt,
            messages,
            budget_tokens=budget_tokens,
        )
        bounded_messages = [Message(role=role, content=content) for role, content in bounded_rows]
        return bounded_system, bounded_messages, diagnostics

    def _apply_reasoning_effort(self, payload: Dict[str, Any]) -> None:
        """Attach an OpenAI-compatible reasoning level only when explicitly configured."""
        effort = str(getattr(self.cfg, "llm_reasoning_effort", "") or "").strip().lower()
        if effort in {"low", "medium", "high"}:
            payload["reasoning_effort"] = effort

    def _uses_codex_cli(self) -> bool:
        return (
            str(getattr(self.cfg, "llm_transport", "chat-completions") or "")
            .strip()
            .lower()
            == CODEX_RESPONSES_CLI_TRANSPORT
        )

    def _call_codex_cli(
        self,
        system_prompt: str,
        messages: List[Message],
        *,
        json_schema: Optional[Dict[str, Any]] = None,
        json_output: bool = False,
        context_budget: Optional[Dict[str, Any]] = None,
    ) -> str:
        if self._codex_cli is None:
            raise RuntimeError("Codex Responses CLI transport is not configured")
        result = self._codex_cli.complete(
            system_prompt=system_prompt,
            messages=[{"role": item.role, "content": item.content} for item in messages],
            json_schema=json_schema,
            json_output=json_output,
        )
        self._record_api_usage(
            result.usage,
            messages,
            system_prompt,
            result.text,
            context_budget=context_budget,
        )
        return result.text

    def _provider_is_blocked(self) -> bool:
        with self._provider_state_lock:
            return time.monotonic() < float(self._provider_blocked_until or 0.0)

    def _raise_if_provider_blocked(self) -> None:
        with self._provider_state_lock:
            remaining = float(self._provider_blocked_until or 0.0) - time.monotonic()
            reason = self._provider_block_reason or "provider unavailable"
        if remaining > 0:
            raise RuntimeError(f"LLM provider circuit open ({reason}); retry after {remaining:.0f}s")

    def _remember_terminal_provider_failure(self, status_code: int, body: str = "") -> None:
        """Short-circuit repeated calls for credentials/balance failures.

        401/402/403 are not transient transport errors. A bounded circuit keeps
        one failed user turn or release gate from issuing many doomed calls,
        while automatically allowing a retry after account configuration is
        corrected without restarting the process.
        """
        status = int(status_code or 0)
        if status not in {401, 402, 403}:
            return
        reason = {
            401: "authentication rejected",
            402: "insufficient account balance",
            403: "provider access forbidden",
        }[status]
        with self._provider_state_lock:
            self._provider_block_reason = reason
            self._provider_blocked_until = max(self._provider_blocked_until, time.monotonic() + 60.0)

    def begin_usage(self) -> None:
        self._usage_local.current = {
            "input_tokens": 0,
            "output_tokens": 0,
            "cached_tokens": 0,
            "estimated_cost": 0.0,
            "cost_configured": self._cost_configured(),
            "calls": 0,
            "estimated": False,
            "components": {},
            "context_budgets": [],
        }

    def current_usage(self) -> Dict[str, Any]:
        value = getattr(self._usage_local, "current", None)
        if not isinstance(value, dict):
            self.begin_usage()
            value = self._usage_local.current
        return dict(value)

    def usage_totals(self) -> Dict[str, Any]:
        with self._usage_lock:
            return dict(self._usage_totals)

    def _record_api_usage(
        self,
        usage: Optional[Dict[str, Any]],
        messages: List[Message],
        system_prompt: str,
        answer: str,
        *,
        context_budget: Optional[Dict[str, Any]] = None,
    ) -> None:
        estimated_prompt = self._estimate_input(messages, system_prompt)
        if isinstance(usage, dict):
            prompt = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
            completion = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
            details = usage.get("prompt_tokens_details") or usage.get("input_tokens_details") or {}
            cached = int(details.get("cached_tokens") or 0) if isinstance(details, dict) else 0
            if prompt > 0:
                self._context_budget.calibrate(estimated_prompt, prompt)
            self._record_context_budget(context_budget, actual_prompt_tokens=prompt)
            self._record_usage(prompt, completion, cached_tokens=cached, estimated=False)
            return
        self._record_context_budget(context_budget, actual_prompt_tokens=0)
        self._record_usage(
            estimated_prompt,
            self._estimate_tokens(answer),
            estimated=True,
        )

    def _record_context_budget(
        self,
        diagnostics: Optional[Dict[str, Any]],
        *,
        actual_prompt_tokens: int,
    ) -> None:
        if not isinstance(diagnostics, dict):
            return
        row = dict(diagnostics)
        row["actual_prompt_tokens"] = max(0, int(actual_prompt_tokens or 0))
        row["calibration_ratio_after"] = round(self._context_budget.calibration_ratio, 4)
        current = getattr(self._usage_local, "current", None)
        if not isinstance(current, dict):
            self.begin_usage()
            current = self._usage_local.current
        current.setdefault("context_budgets", []).append(row)
        trimmed = max(0, int(row.get("trimmed_tokens") or 0))
        with self._usage_lock:
            self._usage_totals["context_budget_calls"] += 1
            self._usage_totals["context_trimmed_tokens"] += trimmed

    def _record_usage(self, input_tokens: int, output_tokens: int, *, cached_tokens: int = 0, estimated: bool) -> None:
        current = getattr(self._usage_local, "current", None)
        if not isinstance(current, dict):
            self.begin_usage()
            current = self._usage_local.current
        current["input_tokens"] += max(0, int(input_tokens or 0))
        current["output_tokens"] += max(0, int(output_tokens or 0))
        current["cached_tokens"] += max(0, int(cached_tokens or 0))
        current["calls"] += 1
        current["estimated"] = bool(current["estimated"] or estimated)
        input_rate = float(getattr(self.cfg, "llm_input_cost_per_million", 0.0) or 0.0)
        output_rate = float(getattr(self.cfg, "llm_output_cost_per_million", 0.0) or 0.0)
        billable_input = max(0, int(input_tokens or 0) - int(cached_tokens or 0))
        current["estimated_cost"] = round(
            float(current["estimated_cost"]) + billable_input * input_rate / 1_000_000 + int(output_tokens or 0) * output_rate / 1_000_000,
            8,
        )
        with self._usage_lock:
            self._usage_totals["input_tokens"] += max(0, int(input_tokens or 0))
            self._usage_totals["output_tokens"] += max(0, int(output_tokens or 0))
            self._usage_totals["cached_tokens"] += max(0, int(cached_tokens or 0))
            self._usage_totals["calls"] += 1
            self._usage_totals["estimated_cost"] = round(
                float(self._usage_totals["estimated_cost"])
                + billable_input * input_rate / 1_000_000
                + int(output_tokens or 0) * output_rate / 1_000_000,
                8,
            )

    def _cost_configured(self) -> bool:
        return bool(
            float(getattr(self.cfg, "llm_input_cost_per_million", 0.0) or 0.0) > 0
            or float(getattr(self.cfg, "llm_output_cost_per_million", 0.0) or 0.0) > 0
            or float(getattr(self.cfg, "embedding_cost_per_million_tokens", 0.0) or 0.0) > 0
            or float(getattr(self.cfg, "reranker_cost_per_1000_candidates", 0.0) or 0.0) > 0
            or float(getattr(self.cfg, "search_cost_per_request", 0.0) or 0.0) > 0
        )

    def record_component_usage(self, name: str, *, calls: int = 1, units: int = 0, tokens: int = 0, duration_ms: int = 0, cost: float = 0.0) -> None:
        component = str(name or "other")
        cost_configured = self._component_cost_configured(component)
        current = getattr(self._usage_local, "current", None)
        if not isinstance(current, dict):
            self.begin_usage()
            current = self._usage_local.current
        current.setdefault("components", {})
        row = current["components"].setdefault(component, {"calls": 0, "units": 0, "tokens": 0, "duration_ms": 0, "estimated_cost": 0.0, "cost_configured": cost_configured})
        row["cost_configured"] = bool(row.get("cost_configured") or cost_configured)
        row["calls"] += max(0, int(calls))
        row["units"] += max(0, int(units))
        row["tokens"] += max(0, int(tokens))
        row["duration_ms"] += max(0, int(duration_ms))
        row["estimated_cost"] = round(float(row["estimated_cost"]) + max(0.0, float(cost)), 8)
        current["estimated_cost"] = round(float(current.get("estimated_cost") or 0.0) + max(0.0, float(cost)), 8)
        with self._usage_lock:
            self._usage_totals.setdefault("components", {})
            total = self._usage_totals["components"].setdefault(component, {"calls": 0, "units": 0, "tokens": 0, "duration_ms": 0, "estimated_cost": 0.0, "cost_configured": cost_configured})
            total["cost_configured"] = bool(total.get("cost_configured") or cost_configured)
            for key, value in (("calls", calls), ("units", units), ("tokens", tokens), ("duration_ms", duration_ms)):
                total[key] += max(0, int(value))
            total["estimated_cost"] = round(float(total["estimated_cost"]) + max(0.0, float(cost)), 8)
            self._usage_totals["estimated_cost"] = round(float(self._usage_totals.get("estimated_cost") or 0.0) + max(0.0, float(cost)), 8)

    def _component_cost_configured(self, name: str) -> bool:
        rate_fields = {
            "embedding": "embedding_cost_per_million_tokens",
            "reranker": "reranker_cost_per_1000_candidates",
            "web_search": "search_cost_per_request",
        }
        field = rate_fields.get(str(name or ""))
        return bool(field and float(getattr(self.cfg, field, 0.0) or 0.0) > 0)

    def _estimate_input(self, messages: List[Message], system_prompt: str) -> int:
        text = system_prompt + "\n" + "\n".join(message.content for message in messages)
        return self._estimate_tokens(text) + len(messages) * 4

    @staticmethod
    def _estimate_tokens(text: str) -> int:
        try:
            import tiktoken

            return len(tiktoken.get_encoding("cl100k_base").encode(str(text or "")))
        except Exception:
            value = str(text or "")
            cjk = sum(1 for char in value if "\u4e00" <= char <= "\u9fff")
            return cjk + (max(0, len(value) - cjk) + 3) // 4

    # ── Embedding ───────────────────────────────────────────────────────────

    def embed(self, text: str, purpose: str = "document") -> List[float]:
        """文本向量化；未配置时返回 Mock，本地模型配置错误时显式抛错。"""
        started = time.monotonic()
        tokens = self._estimate_tokens(text)
        try:
            if self.cfg.embedding_provider == "local":
                return self._call_local_embed(text, purpose=purpose)
            if self.cfg.embedding_provider == "mock" or not self.cfg.is_real_embedding():
                return self._mock_embed(text)
            try:
                return self._call_embed(text)
            except Exception as e:
                logger.error("Embedding API 调用失败: %s，回退到 Mock", e)
                return self._mock_embed(text)
        finally:
            rate = float(getattr(self.cfg, "embedding_cost_per_million_tokens", 0.0) or 0.0)
            self.record_component_usage(
                "embedding", calls=1, tokens=tokens, units=1,
                duration_ms=int((time.monotonic() - started) * 1000), cost=tokens * rate / 1_000_000,
            )

    def _call_local_embed(self, text: str, purpose: str = "document") -> List[float]:
        if self._local_embedder is None:
            self._local_embedder = LocalBGEEmbedder(
                model_path=self.cfg.embedding_model_path,
                device=self.cfg.embedding_device,
                batch_size=self.cfg.embedding_batch_size,
            )
        if purpose == "query":
            return self._local_embedder.embed_query(text)
        return self._local_embedder.embed_documents([text])[0]

    def _call_embed(self, text: str) -> List[float]:
        api_url = self.cfg.embedding_api_url
        is_multimodal = "/embeddings/multimodal" in api_url

        # 火山方舟多模态 embedding 端点：input 为结构化数组，data 为单对象
        if is_multimodal:
            input_payload = [{"type": "text", "text": text}]
        else:
            input_payload = text

        payload = {"model": self.cfg.embedding_model, "input": input_payload}
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.cfg.embedding_api_key}",
        }
        resp = requests.post(api_url, headers=headers, json=payload, timeout=self._timeout)
        if resp.status_code != 200:
            raise RuntimeError(f"embedding API 返回错误状态 {resp.status_code}, body: {resp.text}")
        result = resp.json()
        if result.get("error"):
            raise RuntimeError(f"embedding API 错误: {result['error'].get('message')}")

        if is_multimodal:
            embedding = (result.get("data") or {}).get("embedding") or []
        else:
            data_list = result.get("data") or []
            if not data_list:
                raise RuntimeError("embedding 返回空结果")
            embedding = data_list[0].get("embedding") or []

        if not embedding:
            raise RuntimeError("embedding 返回空向量")
        return embedding

    def _mock_embed(self, text: str) -> List[float]:
        h = hash(text)
        return [((h * (i + 1)) % 1000) / 1000.0 for i in range(MOCK_EMBED_DIM)]

    # ── Preference Extraction ──────────────────────────────────────────────

    def extract_preferences(self, msg: str) -> Dict[str, str]:
        """对齐 main 分支：优先用 LLM 抽取偏好 JSON，失败时规则兜底。"""
        if not msg:
            return {}
        if not self.cfg.is_real_llm():
            return _extract_rule_based(msg)

        prompt = (
            "从下面这句用户消息中，提取所有用户的个人信息和偏好，"
            "输出 JSON 对象（key 为中文名称，value 为具体值）。"
            "如果没有任何偏好信息，输出 {}。只输出 JSON，不要有其他内容。\n\n"
            f"消息：{msg}"
        )
        try:
            raw = self._call_chat("", [Message(role="user", content=prompt)])
        except Exception:
            return _extract_rule_based(msg)

        raw = raw.strip()
        for prefix in ("```json", "```"):
            if raw.startswith(prefix):
                raw = raw[len(prefix):].strip()
        if raw.endswith("```"):
            raw = raw[:-3].strip()
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                return {str(k): str(v) for k, v in parsed.items()}
        except Exception:
            pass
        return _extract_rule_based(msg)

    # ── Mock ────────────────────────────────────────────────────────────────

    def _mock(self, messages: List[Message]) -> str:
        user_query = ""
        for m in messages:
            if m.role == "user":
                user_query = m.content
        q = user_query.lower()
        for key, response in self._mock_responses.items():
            if key in q:
                return response
        return f"收到：「{user_query}」——这是模拟 LLM 回复，接入真实 API 后会更智能。"


def _chunk_text(text: str, size: int = 36) -> Iterator[str]:
    if not text:
        return
    step = max(1, int(size))
    for i in range(0, len(text), step):
        yield text[i:i + step]


def _extract_rule_based(msg: str) -> Dict[str, str]:
    """规则兜底，与 Go 版 extractRuleBased 一致。"""
    result: Dict[str, str] = {}
    preference_match = re.search(
        r"我(?:最喜欢的|的首选|偏好的)([^，。！？:：]{1,20})(?:是|为|：|:)([^，。！？]{1,80})",
        msg,
    )
    if preference_match:
        key = preference_match.group(1).strip()
        value = preference_match.group(2).strip()
        if key and value:
            result[key] = value
    if "我喜欢" in msg:
        parts = msg.split("喜欢", 1)
        if len(parts) == 2 and parts[1].strip():
            result["喜好"] = parts[1].strip()
    elif "我爱" in msg:
        parts = msg.split("爱", 1)
        if len(parts) == 2 and parts[1].strip():
            result["喜好"] = parts[1].strip()
    if "我叫" in msg:
        parts = msg.split("叫", 1)
        if len(parts) == 2 and parts[1].strip():
            result["姓名"] = parts[1].strip()
    return result
