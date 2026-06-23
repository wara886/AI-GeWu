"""Reproducible collection and normalization of official documentation."""

from __future__ import annotations

import fnmatch
import hashlib
import html
import json
import re
import subprocess
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import yaml

from benchmark_data import (
    ALLOWED_LICENSES,
    DocumentRecord,
    file_sha256,
    load_chunks,
    load_documents,
    load_golden_queries,
    records_sha256,
    sha256_text,
    stable_doc_id,
    validate_query_references,
    write_jsonl,
)
from benchmark_policy import get_policy, resolve_project_path


TEXT_SUFFIXES = {".md", ".mdx", ".markdown", ".rst", ".html", ".sgml", ".adoc"}
HEADING_RE = re.compile(r"^\s*(#{1,4}|={1,4})\s+(.+?)\s*$")
RST_UNDERLINE_RE = re.compile(r"^[=\-~^\"'`:+*#<>_]{3,}\s*$")


@dataclass(frozen=True)
class SourceSpec:
    source_id: str
    repo_url: str
    web_url: str
    license_spdx: str
    domain: str
    language: str
    quota: int
    sparse_paths: Tuple[str, ...]
    include: Tuple[str, ...]
    exclude: Tuple[str, ...]
    attribution: str


def _run(args: Sequence[str], cwd: Path | None = None) -> str:
    result = subprocess.run(
        list(args),
        cwd=str(cwd) if cwd else None,
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    return result.stdout.strip()


def load_source_registry(path: str | Path) -> List[SourceSpec]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    sources: List[SourceSpec] = []
    for entry in raw.get("sources", []):
        license_spdx = str(entry["license_spdx"])
        if license_spdx not in ALLOWED_LICENSES:
            raise ValueError(f"{entry['id']}: unsupported license {license_spdx}")
        sources.append(
            SourceSpec(
                source_id=str(entry["id"]),
                repo_url=str(entry["repo_url"]),
                web_url=str(entry.get("web_url") or entry["repo_url"].removesuffix(".git")),
                license_spdx=license_spdx,
                domain=str(entry["domain"]),
                language=str(entry["language"]),
                quota=int(entry["quota"]),
                sparse_paths=tuple(entry["sparse_paths"]),
                include=tuple(entry["include"]),
                exclude=tuple(entry.get("exclude", [])),
                attribution=str(entry["attribution"]),
            )
        )
    if not sources:
        raise ValueError(f"{path}: no sources configured")
    return sources


def _resolve_head(repo_url: str) -> str:
    output = _run(["git", "ls-remote", repo_url, "HEAD"])
    sha = output.split()[0] if output else ""
    if len(sha) != 40:
        raise RuntimeError(f"could not resolve HEAD for {repo_url}")
    return sha


def resolve_source_lock(
    specs: Sequence[SourceSpec],
    lock_path: Path,
    *,
    refresh: bool = False,
) -> Dict[str, str]:
    if lock_path.exists() and not refresh:
        raw = yaml.safe_load(lock_path.read_text(encoding="utf-8")) or {}
        locked = {
            str(item["id"]): str(item["commit_sha"])
            for item in raw.get("sources", [])
        }
        missing = [spec.source_id for spec in specs if spec.source_id not in locked]
        if not missing:
            return locked

    locked = {spec.source_id: _resolve_head(spec.repo_url) for spec in specs}
    payload = {
        "schema_version": 1,
        "resolved_at": datetime.now(timezone.utc).isoformat(),
        "sources": [
            {
                "id": spec.source_id,
                "repo_url": spec.repo_url,
                "commit_sha": locked[spec.source_id],
                "license_spdx": spec.license_spdx,
            }
            for spec in specs
        ],
    }
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return locked


def prepare_repository(spec: SourceSpec, commit_sha: str, cache_root: Path) -> Path:
    repo_dir = cache_root / spec.source_id
    if not (repo_dir / ".git").exists():
        repo_dir.parent.mkdir(parents=True, exist_ok=True)
        _run(
            [
                "git",
                "clone",
                "--filter=blob:none",
                "--no-checkout",
                spec.repo_url,
                str(repo_dir),
            ]
        )

    try:
        _run(["git", "cat-file", "-e", f"{commit_sha}^{{commit}}"], cwd=repo_dir)
    except subprocess.CalledProcessError:
        _run(["git", "fetch", "--depth", "1", "origin", commit_sha], cwd=repo_dir)

    _run(["git", "sparse-checkout", "init", "--cone"], cwd=repo_dir)
    _run(["git", "sparse-checkout", "set", *spec.sparse_paths], cwd=repo_dir)
    _run(["git", "checkout", "--detach", "--force", commit_sha], cwd=repo_dir)
    return repo_dir


def _matches(path: str, patterns: Sequence[str]) -> bool:
    for pattern in patterns:
        if fnmatch.fnmatch(path, pattern):
            return True
        # fnmatch treats "**/" as requiring at least one nested directory.
        # Also test the zero-directory form expected by repository glob configs.
        if "/**/" in pattern and fnmatch.fnmatch(path, pattern.replace("/**/", "/")):
            return True
    return False


def discover_files(repo_dir: Path, spec: SourceSpec) -> List[Path]:
    paths: List[Path] = []
    for sparse_path in spec.sparse_paths:
        root = repo_dir / sparse_path
        if root.is_file():
            candidates = [root]
        elif root.exists():
            candidates = root.rglob("*")
        else:
            continue
        for path in candidates:
            if not path.is_file() or path.suffix.lower() not in TEXT_SUFFIXES:
                continue
            relative = path.relative_to(repo_dir).as_posix()
            if not _matches(relative, spec.include):
                continue
            if spec.exclude and _matches(relative, spec.exclude):
                continue
            paths.append(path)
    return sorted(set(paths))


def _frontmatter_title(raw: str) -> str:
    if not raw.startswith("---"):
        return ""
    match = re.match(r"^---\s*\n(.*?)\n---\s*\n", raw, flags=re.DOTALL)
    if not match:
        return ""
    title = re.search(r"(?m)^title:\s*[\"']?(.+?)[\"']?\s*$", match.group(1))
    return title.group(1).strip() if title else ""


def _markup_to_heading_lines(raw: str, suffix: str) -> List[str]:
    raw = re.sub(
        r"<(?:h[1-4]|title)[^>]*>(.*?)</(?:h[1-4]|title)>",
        lambda match: f"\n# {re.sub(r'<[^>]+>', '', match.group(1))}\n",
        raw,
        flags=re.IGNORECASE | re.DOTALL,
    )
    raw = re.sub(
        r"<(?:sect[1-4]|chapter|section)[^>]*>\s*<title[^>]*>(.*?)</title>",
        lambda match: f"\n# {re.sub(r'<[^>]+>', '', match.group(1))}\n",
        raw,
        flags=re.IGNORECASE | re.DOTALL,
    )
    lines = raw.splitlines()
    if suffix == ".rst":
        converted: List[str] = []
        index = 0
        while index < len(lines):
            if index + 1 < len(lines) and RST_UNDERLINE_RE.match(lines[index + 1]):
                converted.append(f"# {lines[index].strip()}")
                index += 2
            else:
                converted.append(lines[index])
                index += 1
        return converted
    return lines


def normalize_markup(raw: str) -> str:
    raw = re.sub(r"^---\s*\n.*?\n---\s*\n", "", raw, count=1, flags=re.DOTALL)
    raw = re.sub(r"<!--.*?-->", "", raw, flags=re.DOTALL)
    raw = re.sub(r"\{\{[%<].*?[%>]\}\}", "", raw, flags=re.DOTALL)
    raw = re.sub(r"(?m)^\s*(?:import|export)\s+.*$", "", raw)
    raw = re.sub(r"!\[([^\]]*)\]\([^)]+\)", r"\1", raw)
    raw = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", raw)
    raw = re.sub(r":(?:class|func|meth|mod|ref):`([^`]+)`", r"\1", raw)
    raw = re.sub(r"(?m)^\s*\.\.\s+(?:_[^:]+:|[a-z-]+::).*$", "", raw)
    raw = re.sub(r"(?m)^\s*:[a-z_-]+:\s*.*$", "", raw)
    raw = re.sub(r"(?m)^\s*:[a-zA-Z0-9_-]+:\s*$", "", raw)
    raw = re.sub(r"<script\b.*?</script>", "", raw, flags=re.IGNORECASE | re.DOTALL)
    raw = re.sub(r"<style\b.*?</style>", "", raw, flags=re.IGNORECASE | re.DOTALL)
    raw = re.sub(r"<[^>]+>", " ", raw)
    raw = html.unescape(raw)
    raw = re.sub(r"(?m)^\s*(?:\[[^\]]+\]|:[a-zA-Z0-9_-]+:.*|\.\w+\s*=.*)$", "", raw)
    raw = re.sub(r"(?m)^\s*```[a-zA-Z0-9_-]*\s*$", "", raw)
    raw = re.sub(r"[ \t]+", " ", raw)
    raw = re.sub(r"\n{3,}", "\n\n", raw)
    return raw.strip()


def _split_long_text(text: str, max_chars: int) -> List[str]:
    paragraphs = [item.strip() for item in re.split(r"\n\s*\n", text) if item.strip()]
    if not paragraphs:
        return []
    parts: List[str] = []
    current = ""
    for paragraph in paragraphs:
        if len(paragraph) > max_chars:
            sentences = re.split(r"(?<=[。！？.!?])\s+", paragraph)
        else:
            sentences = [paragraph]
        for sentence in sentences:
            if current and len(current) + len(sentence) + 2 > max_chars:
                parts.append(current.strip())
                current = ""
            if len(sentence) > max_chars:
                for offset in range(0, len(sentence), max_chars):
                    piece = sentence[offset : offset + max_chars].strip()
                    if piece:
                        if current:
                            parts.append(current.strip())
                            current = ""
                        parts.append(piece)
            else:
                current = f"{current}\n\n{sentence}".strip()
    if current:
        parts.append(current.strip())
    return parts


def extract_document_units(
    raw: str,
    suffix: str,
    fallback_title: str,
    *,
    min_chars: int = 500,
    max_chars: int = 2400,
) -> List[Tuple[str, str, str]]:
    title_hint = _frontmatter_title(raw) or fallback_title
    lines = _markup_to_heading_lines(raw, suffix)
    sections: List[Tuple[str, List[str]]] = []
    current_title = title_hint
    current_lines: List[str] = []

    for line in lines:
        heading = HEADING_RE.match(line)
        if heading:
            if current_lines:
                sections.append((current_title, current_lines))
            current_title = re.sub(r"[`*_]", "", heading.group(2)).strip()
            current_lines = [current_title]
        else:
            current_lines.append(line)
    if current_lines:
        sections.append((current_title, current_lines))

    normalized = [
        (title or title_hint, normalize_markup("\n".join(body)))
        for title, body in sections
    ]
    normalized = [(title, text) for title, text in normalized if text]
    if not normalized:
        return []

    combined: List[Tuple[str, str]] = []
    buffer_title = normalized[0][0]
    buffer = ""
    for title, text in normalized:
        if buffer and len(buffer) + len(text) + 2 > max_chars:
            combined.append((buffer_title, buffer))
            buffer_title = title
            buffer = text
        else:
            if not buffer:
                buffer_title = title
            buffer = f"{buffer}\n\n{text}".strip()
    if buffer:
        combined.append((buffer_title, buffer))

    units: List[Tuple[str, str, str]] = []
    fragment_index = 0
    for title, text in combined:
        for part in _split_long_text(text, max_chars):
            if len(part) < min_chars:
                if units and len(units[-1][1]) + len(part) + 2 <= max_chars:
                    old_title, old_text, old_fragment = units[-1]
                    units[-1] = (old_title, f"{old_text}\n\n{part}", old_fragment)
                continue
            units.append((title, part, f"fragment-{fragment_index:04d}"))
            fragment_index += 1
    return units


def _token_features(text: str) -> List[str]:
    lowered = text.lower()
    words = re.findall(r"[a-z0-9_+-]{2,}", lowered)
    chinese = re.findall(r"[\u4e00-\u9fff]", lowered)
    features = words + [
        "".join(chinese[index : index + 2])
        for index in range(max(0, len(chinese) - 1))
    ]
    return features or [lowered[index : index + 3] for index in range(max(1, len(lowered) - 2))]


def simhash64(text: str) -> int:
    weights = [0] * 64
    for feature in set(_token_features(text)):
        value = int(hashlib.sha256(feature.encode("utf-8")).hexdigest()[:16], 16)
        for bit in range(64):
            weights[bit] += 1 if value & (1 << bit) else -1
    result = 0
    for bit, weight in enumerate(weights):
        if weight >= 0:
            result |= 1 << bit
    return result


def simhash_similarity(left: int, right: int) -> float:
    return 1.0 - (bin(left ^ right).count("1") / 64.0)


def _candidate_order(source_id: str, candidates: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return sorted(
        candidates,
        key=lambda item: sha256_text(
            f"{source_id}\0{item['source_path']}\0{item['metadata']['fragment']}"
        ),
    )


def _read_text(path: Path) -> str:
    raw = path.read_bytes()
    if b"\x00" in raw:
        return ""
    return raw.decode("utf-8", errors="replace")


def collect_source_candidates(
    repo_dir: Path,
    spec: SourceSpec,
    commit_sha: str,
    collected_at: str,
) -> List[Dict[str, Any]]:
    candidates: List[Dict[str, Any]] = []
    for path in discover_files(repo_dir, spec):
        raw = _read_text(path)
        if not raw or raw.count("\ufffd") > 5:
            continue
        relative = path.relative_to(repo_dir).as_posix()
        fallback_title = path.stem.replace("-", " ").replace("_", " ").strip()
        for title, text, fragment in extract_document_units(
            raw, path.suffix.lower(), fallback_title
        ):
            non_space = max(1, len(re.sub(r"\s", "", text)))
            code_like = len(re.findall(r"[{};]|=>|::|^\s{4}\S", text, flags=re.MULTILINE))
            if code_like / non_space > 0.18:
                continue
            source_url = f"{spec.web_url}/blob/{commit_sha}/{relative}"
            content_hash = sha256_text(text)
            candidates.append(
                DocumentRecord(
                    doc_id=stable_doc_id(spec.repo_url, commit_sha, relative, fragment),
                    title=title,
                    text=text,
                    source=spec.source_id,
                    source_url=source_url,
                    repo_url=spec.repo_url,
                    source_path=relative,
                    commit_sha=commit_sha,
                    license_spdx=spec.license_spdx,
                    language=spec.language,
                    domain=spec.domain,
                    content_sha256=content_hash,
                    collected_at=collected_at,
                    metadata={
                        "fragment": fragment,
                        "attribution": spec.attribution,
                        "source_file_sha256": sha256_text(raw),
                    },
                ).to_dict()
            )
    return _candidate_order(spec.source_id, candidates)


def build_official_corpus(
    registry_path: str | Path,
    lock_path: str | Path,
    output_path: str | Path,
    cache_root: str | Path,
    *,
    refresh_lock: bool = False,
    near_duplicate_threshold: float = 0.90,
) -> Dict[str, Any]:
    specs = load_source_registry(registry_path)
    lock_path = Path(lock_path)
    locked = resolve_source_lock(specs, lock_path, refresh=refresh_lock)
    lock_data = yaml.safe_load(lock_path.read_text(encoding="utf-8")) or {}
    collected_at = str(lock_data.get("resolved_at") or "")
    if not collected_at:
        raise ValueError(f"{lock_path}: missing resolved_at")
    accepted: List[Dict[str, Any]] = []
    seen_hashes: set[str] = set()
    seen_simhashes: Dict[str, List[int]] = {}
    source_counts: Counter[str] = Counter()
    rejected = Counter()

    for spec in specs:
        repo_dir = prepare_repository(spec, locked[spec.source_id], Path(cache_root))
        candidates = collect_source_candidates(
            repo_dir, spec, locked[spec.source_id], collected_at
        )
        for candidate in candidates:
            if source_counts[spec.source_id] >= spec.quota:
                break
            content_hash = candidate["content_sha256"]
            if content_hash in seen_hashes:
                rejected["exact_duplicate"] += 1
                continue
            fingerprint = simhash64(candidate["text"])
            language_hashes = seen_simhashes.setdefault(candidate["language"], [])
            if any(
                simhash_similarity(fingerprint, previous) >= near_duplicate_threshold
                for previous in language_hashes
            ):
                rejected["near_duplicate"] += 1
                continue
            seen_hashes.add(content_hash)
            language_hashes.append(fingerprint)
            accepted.append(candidate)
            source_counts[spec.source_id] += 1

        if source_counts[spec.source_id] < spec.quota:
            rejected[f"shortfall:{spec.source_id}"] = (
                spec.quota - source_counts[spec.source_id]
            )

    accepted.sort(key=lambda item: item["doc_id"])
    write_jsonl(output_path, accepted)
    load_documents(output_path, formal=True)
    return {
        "documents": len(accepted),
        "target": sum(spec.quota for spec in specs),
        "by_source": dict(sorted(source_counts.items())),
        "by_language": dict(sorted(Counter(item["language"] for item in accepted).items())),
        "by_domain": dict(sorted(Counter(item["domain"] for item in accepted).items())),
        "rejected": dict(sorted(rejected.items())),
        "documents_sha256": file_sha256(output_path),
    }


def validate_release(
    project_root: str | Path,
    *,
    require_queries: bool = True,
    benchmark_version: str = "v1",
    queries_path: str | Path | None = None,
    min_documents: int = 1400,
    max_documents: int = 1600,
    min_chunks: int = 10000,
    max_chunks: int = 25000,
) -> Dict[str, Any]:
    root = Path(project_root)
    policy = get_policy(benchmark_version)
    documents_path = root / "data/corpus/documents.jsonl"
    chunks_path = root / "data/chunks/chunks.jsonl"
    query_file = (
        resolve_project_path(root, queries_path)
        if queries_path is not None
        else root / policy.default_queries
    )

    documents = load_documents(documents_path, formal=True)
    chunks = load_chunks(chunks_path, formal=True)
    if not min_documents <= len(documents) <= max_documents:
        raise ValueError(
            f"document count {len(documents)} outside [{min_documents}, {max_documents}]"
        )
    if not min_chunks <= len(chunks) <= max_chunks:
        raise ValueError(f"chunk count {len(chunks)} outside [{min_chunks}, {max_chunks}]")

    known_docs = {item["doc_id"] for item in documents}
    missing_docs = sorted({item["doc_id"] for item in chunks} - known_docs)
    if missing_docs:
        raise ValueError(f"chunks reference unknown documents: {missing_docs[:5]}")

    result: Dict[str, Any] = {
        "benchmark_version": policy.version,
        "documents": len(documents),
        "chunks": len(chunks),
        "documents_sha256": file_sha256(documents_path),
        "chunks_sha256": file_sha256(chunks_path),
        "reviewed_queries": 0,
    }
    if require_queries:
        if not query_file.exists():
            raise ValueError(
                f"golden queries not found: {query_file}; "
                "run generation and human review before formal release"
            )
        queries = load_golden_queries(query_file)
        validate_query_references(chunks, queries)
        if len(queries) != policy.query_count:
            raise ValueError(
                f"expected {policy.query_count} golden queries, found {len(queries)}"
            )
        expected_types = {
            query_type: sum(origins.values())
            for query_type, origins in policy.query_plan.items()
        }
        actual_types = Counter(query["query_type"] for query in queries)
        if dict(actual_types) != expected_types:
            raise ValueError(
                f"golden query type distribution must be {expected_types}, "
                f"found {dict(actual_types)}"
            )
        expected_origins = Counter()
        for origins in policy.query_plan.values():
            expected_origins.update(origins)
        origins = Counter(
            query.get("metadata", {}).get("query_origin") for query in queries
        )
        if origins != expected_origins:
            raise ValueError(
                f"golden query origins must be {dict(expected_origins)}; "
                f"found {dict(origins)}"
            )
        reviewed = sum(1 for query in queries if query["reviewed"])
        if reviewed < policy.min_reviewed:
            raise ValueError(
                f"expected at least {policy.min_reviewed} reviewed queries, found {reviewed}"
            )
        avg_relevant_chunks = sum(
            len(query.get("relevant_chunks", {})) for query in queries
        ) / len(queries)
        if avg_relevant_chunks < policy.min_avg_relevant_chunks:
            raise ValueError(
                "average relevant chunks per query is "
                f"{avg_relevant_chunks:.2f}; expected at least {policy.min_avg_relevant_chunks:.2f}"
            )
        ambiguous_unreviewed = [
            query["qid"]
            for query in queries
            if query.get("metadata", {}).get("ambiguous") and not query["reviewed"]
        ]
        if ambiguous_unreviewed:
            raise ValueError(
                f"ambiguous queries require human review: {ambiguous_unreviewed[:10]}"
            )
        agreements = [
            float(query.get("metadata", {}).get("human_label_agreement"))
            for query in queries
            if query["reviewed"]
            and query.get("metadata", {}).get("human_label_agreement") is not None
        ]
        if len(agreements) != reviewed:
            raise ValueError("all reviewed queries must record human_label_agreement")
        agreement_rate = sum(agreements) / len(agreements)
        if agreement_rate < 0.85:
            if reviewed < 20:
                raise ValueError(
                    f"label agreement is {agreement_rate:.1%}; review at least 20 queries"
                )
            raise ValueError(
                f"label agreement remains {agreement_rate:.1%} after 20 reviews"
            )
        if any(not query["reference_answer"].strip() for query in queries):
            raise ValueError("all golden queries must have a reference_answer")
        chunks_by_id = {chunk["chunk_id"]: chunk for chunk in chunks}
        for query in queries:
            if query["source"] != "llm_assisted":
                raise ValueError(f"{query['qid']}: source must be llm_assisted")
            metadata = query.get("metadata", {})
            for field_name in ("labeler", "judge_model", "prompt_version", "generated_at"):
                if not str(metadata.get(field_name) or ""):
                    raise ValueError(f"{query['qid']}: missing metadata {field_name}")
            expected_urls = {
                chunks_by_id[chunk_id]["source_url"]
                for chunk_id in query["relevant_chunks"]
            }
            actual_urls = set(query.get("reference_sources") or [])
            if not actual_urls or not actual_urls.issubset(expected_urls):
                raise ValueError(
                    f"{query['qid']}: reference_sources must map to relevant chunks"
                )
        result.update(
            {
                "queries": len(queries),
                "reviewed_queries": reviewed,
                "human_label_agreement": agreement_rate,
                "avg_relevant_chunks_per_query": avg_relevant_chunks,
                "queries_sha256": file_sha256(query_file),
            }
        )
    return result
