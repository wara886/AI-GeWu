"""Query rewrite cache helpers for retrieval experiments."""

from __future__ import annotations

import json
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


def _parse_rewrites(content: str, max_rewrites: int) -> List[str]:
    try:
        payload = json.loads(content)
        raw = payload.get("rewrites", [])
    except json.JSONDecodeError:
        raw = [
            line.strip("- ").strip()
            for line in content.splitlines()
            if line.strip()
        ]
    rewrites = []
    for item in raw:
        text = str(item).strip()
        if text and text not in rewrites:
            rewrites.append(text)
        if len(rewrites) >= max_rewrites:
            break
    return rewrites


def get_query_rewrites(
    qid: str,
    query: str,
    cache_path: str | Path,
    *,
    client,
    model: str,
    max_rewrites: int = 2,
) -> List[str]:
    """Return cached rewrites, or call an OpenAI-compatible client and cache them."""
    path = Path(cache_path)
    for row in _load_cache(path):
        if row.get("qid") == qid and row.get("query") == query:
            return [str(item) for item in row.get("rewrites", [])]

    if client is None:
        raise RuntimeError(
            "MIMO_API_KEY is required to create missing query rewrite cache entries"
        )

    prompt = (
        "Rewrite the Chinese technical retrieval query into concise English "
        "technical keyword queries. Return strict JSON: "
        '{"rewrites":["..."]}.\n'
        f"Query: {query}"
    )
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "You generate retrieval query rewrites."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.1,
        max_tokens=256,
    )
    content = response.choices[0].message.content
    rewrites = _parse_rewrites(content, max_rewrites=max_rewrites)

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({
            "qid": qid,
            "query": query,
            "model": model,
            "rewrites": rewrites,
        }, ensure_ascii=False) + "\n")
    return rewrites
