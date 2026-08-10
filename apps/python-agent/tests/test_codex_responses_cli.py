from __future__ import annotations

import json
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

from config.config import APIConfig, default_config
from internal.llm.codex_responses_cli import (
    CodexCLIResult,
    CodexResponsesCLI,
    CodexResponsesCLIError,
    provider_base_url,
)
from internal.llm.llm import Client, Message


def _events(message: str = "OK") -> str:
    return "\n".join([
        json.dumps({
            "type": "item.completed",
            "item": {"type": "agent_message", "text": message},
        }),
        json.dumps({
            "type": "turn.completed",
            "usage": {"input_tokens": 21, "cached_input_tokens": 8, "output_tokens": 3},
        }),
    ])


def _adapter(tmp_path: Path) -> CodexResponsesCLI:
    executable = tmp_path / "codex"
    executable.touch()
    return CodexResponsesCLI(
        executable=str(executable),
        model="gpt-5.6-terra",
        api_url="https://api.example.test/v1/chat/completions",
        reasoning_effort="medium",
        timeout_s=45,
    )


def test_provider_base_url_removes_openai_wire_endpoint_only():
    assert provider_base_url("https://api.example.test/v1/chat/completions") == "https://api.example.test"
    assert provider_base_url("https://api.example.test/proxy/v1/responses") == "https://api.example.test/proxy"
    with pytest.raises(CodexResponsesCLIError, match="absolute provider URL"):
        provider_base_url("api.example.test")


def test_codex_cli_command_is_ephemeral_read_only_and_keeps_reasoning(tmp_path: Path):
    command = _adapter(tmp_path).command()

    assert command[1] == "exec"
    assert "--ignore-user-config" in command
    assert "--ignore-rules" in command
    assert "read-only" in command
    assert "--ephemeral" in command
    assert "gpt-5.6-terra" in command
    assert 'model_reasoning_effort="medium"' in command
    assert all("api-key" not in item.lower() and "bearer" not in item.lower() for item in command)


def test_codex_cli_completion_enforces_schema_and_normalizes_usage(tmp_path: Path):
    adapter = _adapter(tmp_path)
    schema = {
        "type": "object",
        "additionalProperties": False,
        "properties": {"ok": {"type": "boolean"}},
        "required": ["ok"],
    }

    def fake_run(command, **kwargs):
        schema_path = Path(command[command.index("--output-schema") + 1])
        assert json.loads(schema_path.read_text(encoding="utf-8")) == schema
        assert kwargs["cwd"].startswith("/var/") or kwargs["cwd"].startswith("/tmp/")
        assert "SYSTEM_INSTRUCTIONS" in kwargs["input"]
        assert "Do not inspect files" in kwargs["input"]
        return subprocess.CompletedProcess(command, 0, stdout=_events('{"ok":true}'), stderr="")

    with patch("internal.llm.codex_responses_cli.subprocess.run", side_effect=fake_run):
        result = adapter.complete(
            system_prompt="Return JSON.",
            messages=[{"role": "user", "content": "status"}],
            json_schema=schema,
        )

    assert result.text == '{"ok":true}'
    assert result.usage == {
        "input_tokens": 21,
        "output_tokens": 3,
        "input_tokens_details": {"cached_tokens": 8},
    }


def test_codex_cli_failure_does_not_echo_provider_stderr(tmp_path: Path):
    adapter = _adapter(tmp_path)
    failed = subprocess.CompletedProcess(
        adapter.command(),
        9,
        stdout="",
        stderr="secret prompt and credential details",
    )
    with patch("internal.llm.codex_responses_cli.subprocess.run", return_value=failed):
        with pytest.raises(CodexResponsesCLIError, match="status 9") as raised:
            adapter.complete(system_prompt="system", messages=[])
    assert "secret" not in str(raised.value)
    assert raised.value.reason_code == "provider_error"


@pytest.mark.parametrize(
    ("stderr", "expected"),
    [
        ("unexpected status 401 unauthorized private", "provider_auth_error"),
        ("unexpected status 429 rate limit private", "provider_rate_limited"),
        ("unexpected status 502 bad gateway private", "provider_unavailable"),
        ("output schema rejected private", "provider_schema_rejected"),
        ("opaque provider failure private", "provider_error"),
    ],
)
def test_codex_cli_provider_reason_is_specific_and_message_stays_redacted(
    tmp_path: Path,
    stderr: str,
    expected: str,
):
    adapter = _adapter(tmp_path)
    failed = subprocess.CompletedProcess(adapter.command(), 1, stdout="", stderr=stderr)
    with patch("internal.llm.codex_responses_cli.subprocess.run", return_value=failed):
        with pytest.raises(CodexResponsesCLIError) as raised:
            adapter.complete(system_prompt="system", messages=[])

    assert raised.value.reason_code == expected
    assert "private" not in str(raised.value)


def test_codex_cli_protocol_reason_codes_are_distinct(tmp_path: Path):
    adapter = _adapter(tmp_path)
    with pytest.raises(CodexResponsesCLIError) as invalid:
        adapter._parse_events("not-json")
    with pytest.raises(CodexResponsesCLIError) as missing:
        adapter._parse_events(json.dumps({"type": "turn.completed", "usage": {}}))

    assert invalid.value.reason_code == "protocol_event_invalid"
    assert missing.value.reason_code == "protocol_missing_message"


def test_product_client_routes_chat_json_and_stream_through_codex_cli():
    cfg = APIConfig()
    cfg.llm_api_url = "https://api.example.test/v1/chat/completions"
    cfg.llm_api_key = "configured"
    cfg.llm_model = "gpt-5.6-terra"
    cfg.llm_provider = "openai-compatible"
    cfg.llm_transport = "codex-responses-cli"
    cfg.llm_reasoning_effort = "medium"
    cfg.codex_cli_path = "/Applications/ChatGPT.app/Contents/Resources/codex"
    cfg.llm_input_cost_per_million = 0
    cfg.llm_output_cost_per_million = 0

    with patch("internal.llm.llm.CodexResponsesCLI") as adapter_type:
        adapter = adapter_type.return_value
        adapter.complete.side_effect = [
            CodexCLIResult("chat", {"input_tokens": 4, "output_tokens": 1}),
            CodexCLIResult('{"ok":true}', {"input_tokens": 5, "output_tokens": 2}),
            CodexCLIResult("stream", {"input_tokens": 4, "output_tokens": 1}),
        ]
        client = Client(cfg)
        assert client.chat([Message(role="user", content="hello")]) == "chat"
        assert client.chat_json(
            [Message(role="user", content="json")],
            json_schema=None,
        ) == '{"ok":true}'
        assert "".join(client.stream_chat([Message(role="user", content="stream")])) == "stream"

    assert adapter.complete.call_count == 3
    assert adapter.complete.call_args_list[1].kwargs["json_schema"] is None
    assert adapter.complete.call_args_list[1].kwargs["json_output"] is True
    assert client.current_usage()["calls"] == 3


def test_codex_transport_config_is_explicit_and_invalid_value_fails_closed(monkeypatch):
    monkeypatch.setenv("AGI_LLM_TRANSPORT", "codex-responses-cli")
    monkeypatch.setenv("AGI_CODEX_CLI_PATH", "/opt/codex")
    cfg = default_config()
    assert cfg.llm_transport == "codex-responses-cli"
    assert cfg.codex_cli_path == "/opt/codex"

    monkeypatch.setenv("AGI_LLM_TRANSPORT", "implicit-magic")
    assert default_config().llm_transport == "chat-completions"
