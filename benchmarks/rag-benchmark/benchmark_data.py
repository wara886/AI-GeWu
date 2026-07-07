"""Canonical data contracts and validation for the RAG benchmark."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence


SCHEMA_VERSION = 2
FORMAL_CORPUS_TYPE = "official"
DISALLOWED_FORMAL_SOURCES = {"", "unknown", "synthetic", "generated", "manual"}
ALLOWED_LICENSES = {
    "Apache-2.0",
    "BSD-3-Clause",
    "CC-BY-4.0",
    "MIT",
    "PostgreSQL",
    "PSF-2.0",
}


class DataValidationError(ValueError):
    """Raised when benchmark input cannot be normalized safely."""


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def stable_doc_id(repo_url: str, commit_sha: str, source_path: str, fragment: str = "") -> str:
    identity = "\0".join((repo_url, commit_sha, source_path, fragment))
    return f"doc_{sha256_text(identity)[:20]}"


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def records_sha256(records: Sequence[Mapping[str, Any]]) -> str:
    digest = hashlib.sha256()
    for record in records:
        encoded = json.dumps(
            dict(record), ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )
        digest.update(encoded.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def _required_text(data: Mapping[str, Any], *keys: str) -> str:
    for key in keys:
        value = data.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()
    raise DataValidationError(f"missing non-empty field; expected one of: {', '.join(keys)}")


def _formal_provenance(record: Mapping[str, Any], kind: str) -> None:
    source = str(record.get("source") or "").strip().lower()
    if source in DISALLOWED_FORMAL_SOURCES:
        raise DataValidationError(f"{kind}: disallowed formal source {source!r}")
    if str(record.get("corpus_type") or "") != FORMAL_CORPUS_TYPE:
        raise DataValidationError(f"{kind}: corpus_type must be {FORMAL_CORPUS_TYPE!r}")

    for field_name in (
        "source_url",
        "repo_url",
        "source_path",
        "commit_sha",
        "license_spdx",
        "language",
        "domain",
        "content_sha256",
    ):
        if not str(record.get(field_name) or "").strip():
            raise DataValidationError(f"{kind}: missing provenance field {field_name}")

    license_spdx = str(record["license_spdx"])
    if license_spdx not in ALLOWED_LICENSES:
        raise DataValidationError(
            f"{kind}: license {license_spdx!r} is not in the formal allowlist"
        )
    commit_sha = str(record["commit_sha"])
    if len(commit_sha) != 40 or any(c not in "0123456789abcdef" for c in commit_sha.lower()):
        raise DataValidationError(f"{kind}: commit_sha must be a full 40-character Git SHA")


@dataclass
class DocumentRecord:
    doc_id: str
    title: str
    text: str
    source: str
    source_url: str
    repo_url: str
    source_path: str
    commit_sha: str
    license_spdx: str
    language: str
    domain: str
    content_sha256: str
    collected_at: str
    corpus_type: str = FORMAL_CORPUS_TYPE
    metadata: Dict[str, Any] = field(default_factory=dict)
    schema_version: int = SCHEMA_VERSION

    @classmethod
    def from_dict(
        cls, data: Mapping[str, Any], *, formal: bool = False
    ) -> "DocumentRecord":
        record = cls(
            doc_id=_required_text(data, "doc_id"),
            title=_required_text(data, "title"),
            text=_required_text(data, "text", "content"),
            source=str(data.get("source") or ""),
            source_url=str(data.get("source_url") or ""),
            repo_url=str(data.get("repo_url") or ""),
            source_path=str(data.get("source_path") or ""),
            commit_sha=str(data.get("commit_sha") or ""),
            license_spdx=str(data.get("license_spdx") or ""),
            language=str(data.get("language") or ""),
            domain=str(data.get("domain") or ""),
            content_sha256=str(data.get("content_sha256") or ""),
            collected_at=str(data.get("collected_at") or ""),
            corpus_type=str(data.get("corpus_type") or FORMAL_CORPUS_TYPE),
            metadata=dict(data.get("metadata") or {}),
            schema_version=int(data.get("schema_version") or SCHEMA_VERSION),
        )
        if formal:
            _formal_provenance(record.to_dict(), "document")
            if record.content_sha256 != sha256_text(record.text):
                raise DataValidationError(
                    f"document {record.doc_id}: content_sha256 does not match text"
                )
        return record

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ChunkRecord:
    chunk_id: str
    doc_id: str
    text: str
    source: str = ""
    title: str = ""
    source_url: str = ""
    repo_url: str = ""
    source_path: str = ""
    commit_sha: str = ""
    license_spdx: str = ""
    language: str = ""
    domain: str = ""
    content_sha256: str = ""
    corpus_type: str = ""
    parent_content: str = ""
    parent_chunk_idx: int | None = None
    section_title_path: List[str] = field(default_factory=list)
    section_heading: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)
    schema_version: int = SCHEMA_VERSION

    @classmethod
    def from_dict(
        cls, data: Mapping[str, Any], *, formal: bool = False
    ) -> "ChunkRecord":
        metadata = dict(data.get("metadata") or {})
        record = cls(
            chunk_id=_required_text(data, "chunk_id"),
            doc_id=_required_text(data, "doc_id", "document_id"),
            text=_required_text(data, "text", "content"),
            source=str(data.get("source") or metadata.get("source") or ""),
            title=str(data.get("title") or metadata.get("title") or ""),
            source_url=str(data.get("source_url") or metadata.get("source_url") or ""),
            repo_url=str(data.get("repo_url") or metadata.get("repo_url") or ""),
            source_path=str(data.get("source_path") or metadata.get("source_path") or ""),
            commit_sha=str(data.get("commit_sha") or metadata.get("commit_sha") or ""),
            license_spdx=str(
                data.get("license_spdx") or metadata.get("license_spdx") or ""
            ),
            language=str(data.get("language") or metadata.get("language") or ""),
            domain=str(data.get("domain") or metadata.get("domain") or ""),
            content_sha256=str(
                data.get("content_sha256") or metadata.get("content_sha256") or ""
            ),
            corpus_type=str(data.get("corpus_type") or metadata.get("corpus_type") or ""),
            parent_content=str(
                data.get("parent_content") or metadata.get("parent_content") or ""
            ),
            parent_chunk_idx=_optional_int(
                data.get("parent_chunk_idx", metadata.get("parent_chunk_idx"))
            ),
            section_title_path=[
                str(item)
                for item in (
                    data.get("section_title_path")
                    or metadata.get("section_title_path")
                    or []
                )
                if str(item).strip()
            ],
            section_heading=str(
                data.get("section_heading") or metadata.get("section_heading") or ""
            ),
            metadata=metadata,
            schema_version=int(data.get("schema_version") or SCHEMA_VERSION),
        )
        if formal:
            _formal_provenance(record.to_dict(), "chunk")
        return record

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        if not data["parent_content"]:
            data.pop("parent_content")
        if data["parent_chunk_idx"] is None:
            data.pop("parent_chunk_idx")
        if not data["section_title_path"]:
            data.pop("section_title_path")
        if not data["section_heading"]:
            data.pop("section_heading")
        return data


def _optional_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


@dataclass
class GoldenQuery:
    qid: str
    query: str
    relevant_chunks: Dict[str, int]
    reference_answer: str = ""
    reference_sources: List[str] = field(default_factory=list)
    query_type: str = ""
    source: str = ""
    reviewed: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)
    schema_version: int = SCHEMA_VERSION

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "GoldenQuery":
        raw_relevant = data.get("relevant_chunks")
        if raw_relevant is None:
            raw_relevant = data.get("expected_chunk_ids", {})

        relevant: Dict[str, int] = {}
        if isinstance(raw_relevant, Mapping):
            for chunk_id, score in raw_relevant.items():
                numeric_score = int(score)
                if numeric_score > 0:
                    relevant[str(chunk_id)] = numeric_score
        elif isinstance(raw_relevant, list):
            for item in raw_relevant:
                if isinstance(item, Mapping):
                    chunk_id = _required_text(item, "chunk_id")
                    score = int(item.get("relevance", item.get("score", 1)))
                else:
                    chunk_id = str(item)
                    score = 1
                if score > 0:
                    relevant[chunk_id] = score
        else:
            raise DataValidationError("relevant_chunks must be an object or list")

        if not relevant:
            raise DataValidationError("golden query must contain at least one relevant chunk")

        reference = (
            data.get("reference_answer")
            or data.get("reference")
            or data.get("ground_truth_answer")
            or ""
        )
        return cls(
            qid=_required_text(data, "qid", "query_id"),
            query=_required_text(data, "query", "question"),
            relevant_chunks=relevant,
            reference_answer=str(reference),
            reference_sources=[str(item) for item in data.get("reference_sources", [])],
            query_type=str(data.get("query_type") or data.get("domain") or ""),
            source=str(data.get("source") or ""),
            reviewed=bool(data.get("reviewed", False)),
            metadata=dict(data.get("metadata") or {}),
            schema_version=int(data.get("schema_version") or SCHEMA_VERSION),
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RetrievalResult:
    chunk_id: str
    doc_id: str
    text: str
    score: float
    rank: int
    source: str = ""
    scores: Dict[str, float] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    schema_version: int = SCHEMA_VERSION

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def read_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise DataValidationError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            if not isinstance(value, dict):
                raise DataValidationError(f"{path}:{line_number}: expected a JSON object")
            records.append(value)
    return records


def write_jsonl(path: str | Path, records: Iterable[Mapping[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(dict(record), ensure_ascii=False) + "\n")


def _reject_duplicate_ids(records: Sequence[Mapping[str, Any]], key: str, path: str | Path) -> None:
    values = [str(record[key]) for record in records]
    if len(values) != len(set(values)):
        raise DataValidationError(f"{path}: duplicate {key} values")


def load_documents(path: str | Path, *, formal: bool = False) -> List[Dict[str, Any]]:
    documents = [
        DocumentRecord.from_dict(record, formal=formal).to_dict()
        for record in read_jsonl(path)
    ]
    _reject_duplicate_ids(documents, "doc_id", path)
    hashes = [document["content_sha256"] for document in documents if document["content_sha256"]]
    if formal and len(hashes) != len(set(hashes)):
        raise DataValidationError(f"{path}: duplicate document content_sha256 values")
    return documents


def load_chunks(path: str | Path, *, formal: bool = False) -> List[Dict[str, Any]]:
    chunks = [
        ChunkRecord.from_dict(record, formal=formal).to_dict()
        for record in read_jsonl(path)
    ]
    _reject_duplicate_ids(chunks, "chunk_id", path)
    return chunks


def load_golden_queries(path: str | Path) -> List[Dict[str, Any]]:
    queries = [GoldenQuery.from_dict(record).to_dict() for record in read_jsonl(path)]
    _reject_duplicate_ids(queries, "qid", path)
    return queries


def validate_query_references(
    chunks: Iterable[Mapping[str, Any]],
    queries: Iterable[Mapping[str, Any]],
) -> None:
    chunk_ids = {str(chunk["chunk_id"]) for chunk in chunks}
    missing: Dict[str, List[str]] = {}
    for query in queries:
        unknown = sorted(set(query["relevant_chunks"]) - chunk_ids)
        if unknown:
            missing[str(query["qid"])] = unknown
    if missing:
        preview = "; ".join(
            f"{qid}: {', '.join(ids[:5])}" for qid, ids in list(missing.items())[:5]
        )
        raise DataValidationError(f"golden queries reference unknown chunks: {preview}")
