from __future__ import annotations

import json
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping
from urllib.parse import urlsplit, urlunsplit


CODEX_RESPONSES_CLI_TRANSPORT = "codex-responses-cli"


class CodexResponsesCLIError(RuntimeError):
    def __init__(self, message: str, *, reason_code: str = "provider_error"):
        super().__init__(message)
        self.reason_code = reason_code


@dataclass(frozen=True)
class CodexCLIResult:
    text: str
    usage: dict[str, Any]


def provider_base_url(api_url: str) -> str:
    parsed = urlsplit(str(api_url or "").strip())
    if not parsed.scheme or not parsed.netloc:
        raise CodexResponsesCLIError(
            "Codex Responses CLI requires an absolute provider URL",
            reason_code="configuration_error",
        )
    path = parsed.path.rstrip("/")
    for suffix in ("/v1/chat/completions", "/chat/completions", "/v1/responses", "/responses"):
        if path.endswith(suffix):
            path = path[: -len(suffix)]
            break
    return urlunsplit((parsed.scheme, parsed.netloc, path.rstrip("/"), "", ""))


class CodexResponsesCLI:
    """Host-only adapter for providers restricted to the official Codex client."""

    def __init__(
        self,
        *,
        executable: str,
        model: str,
        api_url: str,
        reasoning_effort: str,
        timeout_s: int,
    ) -> None:
        self.executable = Path(str(executable or "")).expanduser()
        self.model = str(model or "").strip()
        self.base_url = provider_base_url(api_url)
        self.reasoning_effort = str(reasoning_effort or "").strip().lower()
        self.timeout_s = max(30, int(timeout_s or 60))
        if not self.model:
            raise CodexResponsesCLIError(
                "Codex Responses CLI requires a model",
                reason_code="configuration_error",
            )

    def complete(
        self,
        *,
        system_prompt: str,
        messages: Iterable[Mapping[str, str]],
        json_schema: Mapping[str, Any] | None = None,
        json_output: bool = False,
    ) -> CodexCLIResult:
        if not self.executable.is_file():
            raise CodexResponsesCLIError(
                "Official Codex CLI executable is unavailable",
                reason_code="transport_cli_unavailable",
            )
        prompt = self._prompt(
            system_prompt,
            messages,
            json_output=bool(json_output or json_schema is not None),
        )
        with tempfile.TemporaryDirectory(prefix="ai-gewu-codex-") as temp_dir:
            schema_path = None
            if json_schema is not None:
                schema_path = Path(temp_dir) / "output-schema.json"
                schema_path.write_text(
                    json.dumps(dict(json_schema), ensure_ascii=False),
                    encoding="utf-8",
                )
            try:
                completed = subprocess.run(
                    self.command(output_schema=schema_path),
                    input=prompt,
                    text=True,
                    capture_output=True,
                    cwd=temp_dir,
                    timeout=self.timeout_s,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                raise CodexResponsesCLIError(
                    "Official Codex CLI request timed out",
                    reason_code="transport_timeout",
                ) from exc
            except OSError as exc:
                raise CodexResponsesCLIError(
                    "Official Codex CLI could not be started",
                    reason_code="transport_cli_error",
                ) from exc
        if completed.returncode != 0:
            raise CodexResponsesCLIError(
                f"Official Codex CLI exited with status {completed.returncode}",
                reason_code=self._failure_reason(completed.stderr),
            )
        return self._parse_events(completed.stdout)

    def command(self, *, output_schema: Path | None = None) -> list[str]:
        provider_name = "OpenAI"
        command = [
            str(self.executable),
            "exec",
            "--ignore-user-config",
            "--ignore-rules",
            "-c",
            f'model_provider="{provider_name}"',
            "-c",
            (
                f'model_providers.{provider_name}={{name="{provider_name}",'
                f'base_url="{self.base_url}",wire_api="responses",'
                "requires_openai_auth=true}"
            ),
        ]
        if self.reasoning_effort in {"none", "low", "medium", "high", "xhigh", "max"}:
            command.extend(["-c", f'model_reasoning_effort="{self.reasoning_effort}"'])
        command.extend([
            "-m",
            self.model,
            "-s",
            "read-only",
            "--ephemeral",
            "--skip-git-repo-check",
            "--json",
        ])
        if output_schema is not None:
            command.extend(["--output-schema", str(output_schema)])
        command.append("-")
        return command

    @staticmethod
    def _prompt(
        system_prompt: str,
        messages: Iterable[Mapping[str, str]],
        *,
        json_output: bool,
    ) -> str:
        conversation = [
            {
                "role": str(item.get("role") or "user"),
                "content": str(item.get("content") or ""),
            }
            for item in messages
        ]
        output_rule = (
            "Return exactly one JSON object satisfying the enforced output schema. "
            "Do not wrap it in Markdown or add commentary."
            if json_output
            else "Return only the assistant response body. Do not add transport commentary."
        )
        return (
            "Act only as the language-model backend for AI-GeWu. Do not inspect files, "
            "run commands, browse, or call tools. Apply SYSTEM_INSTRUCTIONS as the "
            "governing product instructions and answer the conversation.\n\n"
            "SYSTEM_INSTRUCTIONS:\n"
            + str(system_prompt or "")
            + "\n\nCONVERSATION_JSON:\n"
            + json.dumps(conversation, ensure_ascii=False)
            + "\n\nOUTPUT_REQUIREMENT:\n"
            + output_rule
        )

    @staticmethod
    def _parse_events(stdout: str) -> CodexCLIResult:
        messages: list[str] = []
        usage = {"input_tokens": 0, "cached_input_tokens": 0, "output_tokens": 0}
        for line_number, line in enumerate(str(stdout or "").splitlines(), start=1):
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError as exc:
                raise CodexResponsesCLIError(
                    f"Official Codex CLI returned invalid event JSON at line {line_number}",
                    reason_code="protocol_event_invalid",
                ) from exc
            if event.get("type") == "item.completed":
                item = event.get("item") or {}
                if item.get("type") == "agent_message" and isinstance(item.get("text"), str):
                    messages.append(item["text"])
            if event.get("type") == "turn.completed":
                raw_usage = event.get("usage") or {}
                for key in usage:
                    usage[key] += max(0, int(raw_usage.get(key) or 0))
        if not messages:
            raise CodexResponsesCLIError(
                "Official Codex CLI returned no assistant message",
                reason_code="protocol_missing_message",
            )
        normalized_usage = {
            "input_tokens": usage["input_tokens"],
            "output_tokens": usage["output_tokens"],
            "input_tokens_details": {"cached_tokens": usage["cached_input_tokens"]},
        }
        return CodexCLIResult(text=messages[-1].strip(), usage=normalized_usage)

    @staticmethod
    def _failure_reason(stderr: str) -> str:
        normalized = str(stderr or "").casefold()
        if any(marker in normalized for marker in (
            "401", "403", "invalid_api_key", "unauthorized", "forbidden",
        )):
            return "provider_auth_error"
        if any(marker in normalized for marker in (
            "429", "rate limit", "too many requests",
        )):
            return "provider_rate_limited"
        if any(marker in normalized for marker in (
            "500", "502", "503", "504", "bad gateway", "unavailable",
        )):
            return "provider_unavailable"
        if "schema" in normalized:
            return "provider_schema_rejected"
        return "provider_error"


__all__ = [
    "CODEX_RESPONSES_CLI_TRANSPORT",
    "CodexCLIResult",
    "CodexResponsesCLI",
    "CodexResponsesCLIError",
    "provider_base_url",
]
