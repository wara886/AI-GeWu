"""Chat model config helpers for OpenAI-compatible benchmark judges."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Mapping, Any


_ENV_PLACEHOLDER_RE = re.compile(r"^\$\{([^}]+)\}$")


@dataclass(frozen=True)
class ChatModelConfig:
    name: str
    model: str
    api_base: str
    api_key: str
    api_key_env: str
    max_tokens: int = 1024
    temperature: float = 0.2
    timeout: float = 120.0
    retry: int = 2
    trust_env: bool = True


def choose_chat_model_name(config, requested: str = "") -> str:
    """Choose an enabled chat model, preferring explicit request then config default."""

    chat_models = config.chat_models
    if requested:
        return requested

    ragas_cfg = config.get("ragas", {}) if hasattr(config, "get") else {}
    if isinstance(ragas_cfg, Mapping):
        preferred = str(
            ragas_cfg.get("llm_for_judge")
            or ragas_cfg.get("chat_model")
            or ""
        )
        if preferred:
            return preferred

    if "mimo_flash" in chat_models:
        return "mimo_flash"
    if "doubao_seed" in chat_models:
        return "doubao_seed"
    if chat_models:
        return next(iter(chat_models))
    raise SystemExit("No enabled chat model found in config/settings.yaml")


def resolve_chat_model_config(
    chat_models: Mapping[str, Mapping[str, Any]],
    name: str,
) -> ChatModelConfig:
    """Resolve a named chat model into concrete OpenAI-compatible settings."""

    if name not in chat_models:
        available = ", ".join(sorted(chat_models)) or "<none>"
        raise SystemExit(f"Chat model {name!r} is not enabled. Available: {available}")

    cfg = chat_models[name]
    model = str(cfg.get("endpoint_id") or cfg.get("model_name") or cfg.get("model") or "").strip()
    api_base = str(cfg.get("api_base") or cfg.get("base_url") or "").strip().rstrip("/")
    if not model:
        raise SystemExit(f"Chat model {name!r} has no endpoint_id/model_name configured")
    if not api_base:
        raise SystemExit(f"Chat model {name!r} has no api_base configured")

    api_key, api_key_env = _resolve_api_key(cfg)
    return ChatModelConfig(
        name=name,
        model=model,
        api_base=api_base,
        api_key=api_key,
        api_key_env=api_key_env,
        max_tokens=int(cfg.get("max_tokens", 1024)),
        temperature=float(cfg.get("temperature", 0.2)),
        timeout=float(cfg.get("timeout", 120)),
        retry=int(cfg.get("retry", 2)),
        trust_env=bool(cfg.get("trust_env", True)),
    )


def _resolve_api_key(cfg: Mapping[str, Any]) -> tuple[str, str]:
    raw_key = str(cfg.get("api_key") or "").strip()
    api_key_env = str(cfg.get("api_key_env") or "").strip()
    match = _ENV_PLACEHOLDER_RE.match(raw_key)
    if match:
        api_key_env = api_key_env or match.group(1)
        raw_key = ""

    if raw_key and "${" not in raw_key:
        return raw_key, api_key_env

    if api_key_env:
        env_key = os.environ.get(api_key_env, "").strip()
        if env_key:
            return env_key, api_key_env
        raise SystemExit(
            f"{api_key_env} is required for chat model "
            f"{cfg.get('name') or cfg.get('endpoint_id') or cfg.get('model_name') or '<unknown>'}. "
            f"Set: export {api_key_env}='your_key'"
        )

    raise SystemExit("API key is required for selected chat model")


def build_openai_client(chat_model_config: ChatModelConfig):
    """Build an OpenAI-compatible client, optionally ignoring system proxies."""

    from openai import OpenAI

    if chat_model_config.trust_env:
        return OpenAI(
            api_key=chat_model_config.api_key,
            base_url=chat_model_config.api_base,
        )

    import httpx

    return OpenAI(
        api_key=chat_model_config.api_key,
        base_url=chat_model_config.api_base,
        http_client=httpx.Client(
            trust_env=False,
            timeout=chat_model_config.timeout,
        ),
    )
