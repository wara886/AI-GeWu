"""Hash-bound artifact manifests for indexes, results, and releases."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Mapping

from benchmark_data import DataValidationError, file_sha256


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def manifest_path(artifact_path: str | Path) -> Path:
    artifact = Path(artifact_path)
    return artifact.with_name(f"{artifact.name}.manifest.json")


def _portable_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return path.name


def write_artifact_manifest(
    artifact_path: str | Path,
    chunks_path: str | Path,
    *,
    artifact_type: str,
    metadata: Mapping[str, Any] = None,
) -> Dict[str, Any]:
    artifact = Path(artifact_path)
    chunks = Path(chunks_path)
    payload: Dict[str, Any] = {
        "schema_version": 1,
        "artifact_type": artifact_type,
        "created_at": utc_now(),
        "artifact_path": _portable_path(artifact),
        "artifact_sha256": file_sha256(artifact),
        "chunks_path": _portable_path(chunks),
        "chunks_sha256": file_sha256(chunks),
    }
    payload.update(dict(metadata or {}))
    target = manifest_path(artifact)
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload


def load_artifact_manifest(artifact_path: str | Path) -> Dict[str, Any]:
    path = manifest_path(artifact_path)
    if not path.exists():
        raise DataValidationError(f"artifact manifest not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def artifact_is_current(artifact_path: str | Path, chunks_path: str | Path) -> bool:
    artifact = Path(artifact_path)
    chunks = Path(chunks_path)
    if not artifact.exists() or not manifest_path(artifact).exists():
        return False
    try:
        manifest = load_artifact_manifest(artifact)
        return (
            manifest.get("artifact_sha256") == file_sha256(artifact)
            and manifest.get("chunks_sha256") == file_sha256(chunks)
        )
    except (OSError, ValueError, DataValidationError):
        return False


def assert_artifact_current(artifact_path: str | Path, chunks_path: str | Path) -> None:
    if not artifact_is_current(artifact_path, chunks_path):
        raise DataValidationError(
            f"stale or untracked artifact: {artifact_path}; rebuild it for {chunks_path}"
        )
