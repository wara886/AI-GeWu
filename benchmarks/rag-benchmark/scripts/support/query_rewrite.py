"""Query rewrite cache helpers for retrieval experiments."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import List, Optional


def _load_cache(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            rows.append(json.loads(line))
    return rows


def _dedupe_limit(raw, max_rewrites: int) -> List[str]:
    rewrites = []
    for item in raw:
        text = str(item).strip()
        text = re.sub(r"^\s*[-*]\s*", "", text).strip()
        text = re.sub(r"^\s*\d+[\.)]\s*", "", text).strip()
        if text and text not in rewrites:
            rewrites.append(text)
        if len(rewrites) >= max_rewrites:
            break
    return rewrites


def _json_candidates(content: str) -> list[str]:
    candidates = [content.strip()]
    for match in re.finditer(r"```(?:json)?\s*(.*?)```", content, flags=re.DOTALL | re.IGNORECASE):
        block = match.group(1).strip()
        if block:
            candidates.insert(0, block)
    return candidates


def parse_rewrite_response(content: str, max_rewrites: int) -> tuple[List[str], str]:
    """Parse a rewrite response and return (rewrites, status)."""
    parsed_json = False
    for candidate in _json_candidates(content):
        try:
            payload = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        parsed_json = True
        raw = payload.get("rewrites", [])
        if not isinstance(raw, list):
            return [], "parse_error"
        rewrites = _dedupe_limit(raw, max_rewrites)
        return (rewrites, "ok") if rewrites else ([], "empty")

    raw = [
        line.strip()
        for line in content.splitlines()
        if line.strip() and not line.strip().startswith("{")
    ]
    rewrites = _dedupe_limit(raw, max_rewrites)
    if rewrites:
        return rewrites, "ok"
    return [], "empty" if parsed_json else "parse_error"


def _parse_rewrites(content: str, max_rewrites: int) -> List[str]:
    rewrites, _status = parse_rewrite_response(content, max_rewrites)
    return rewrites


def _cached_rewrites(
    rows: list[dict],
    qid: str,
    query: str,
    *,
    force_empty: bool,
) -> Optional[List[str]]:
    matches = [
        row
        for row in rows
        if row.get("qid") == qid and row.get("query") == query
    ]
    if not matches:
        return None
    latest = matches[-1]
    status = str(latest.get("status") or ("ok" if latest.get("rewrites") else "empty"))
    if status == "ok":
        return [str(item) for item in latest.get("rewrites", [])]
    if force_empty and status in {"empty", "parse_error"}:
        return None
    return []


def _append_cache_row(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _build_prompt(query: str) -> str:
    return (
        "Rewrite the Chinese technical retrieval query into exactly two concise "
        "English technical keyword queries. Return strict JSON only, with this "
        'shape: {"rewrites":["keyword query 1","keyword query 2"]}. '
        "Do not return an empty array. Include concrete technology nouns, API "
        "names, class names, metrics, error names, and English aliases when "
        "present.\n"
        f"Query: {query}"
    )


def _response_content(response) -> str:
    return str(response.choices[0].message.content or "")


def _request_rewrite(client, model: str, query: str):
    try:
        return client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "You generate retrieval query rewrites."},
                {"role": "user", "content": _build_prompt(query)},
            ],
            temperature=0.0,
            max_tokens=256,
        )
    except TypeError:
        return client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "You generate retrieval query rewrites."},
                {"role": "user", "content": _build_prompt(query)},
            ],
            temperature=0.0,
        )


def get_query_rewrites(
    qid: str,
    query: str,
    cache_path: str | Path,
    *,
    client,
    model: str,
    max_rewrites: int = 2,
    force_empty: bool = False,
    cache_readonly: bool = False,
) -> List[str]:
    """Return cached rewrites, or call an OpenAI-compatible client and cache them."""
    path = Path(cache_path)
    cached = _cached_rewrites(
        _load_cache(path),
        qid,
        query,
        force_empty=force_empty,
    )
    if cached is not None:
        return cached

    if cache_readonly:
        return []

    if client is None:
        raise RuntimeError(
            "MIMO_API_KEY is required to create missing query rewrite cache entries"
        )

    response = _request_rewrite(client, model, query)
    content = _response_content(response)
    rewrites, status = parse_rewrite_response(content, max_rewrites=max_rewrites)

    _append_cache_row(path, {
        "qid": qid,
        "query": query,
        "model": model,
        "rewrites": rewrites,
        "status": status,
        "raw_response": content,
    })
    return rewrites
