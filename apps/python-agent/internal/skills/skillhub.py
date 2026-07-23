import hashlib
import json
import os
import re
import shutil
import tempfile
import time
from dataclasses import dataclass, field
from math import sqrt
from typing import Any, Callable, Dict, List, Optional

import requests

from .catalog_registry import build_marketplace


_MAX_REMOTE_SKILL_BYTES = 64 * 1024
_REMOTE_DOWNLOAD_ATTEMPTS = 3
_GLOBAL_ADAPTER_MAX_CHARS = 900
_SKILL_ADAPTER_MAX_CHARS = 700
_TRUSTED_REMOTE_SKILL_PREFIXES = (
    "https://raw.githubusercontent.com/anthropics/skills/",
    "https://raw.githubusercontent.com/obra/superpowers/d884ae04edebef577e82ff7c4e143debd0bbec99/skills/systematic-debugging/",
)


@dataclass(frozen=True)
class SkillManifest:
    id: str
    name: str
    description: str
    tags: List[str] = field(default_factory=list)
    triggers: List[str] = field(default_factory=list)
    source_url: str = ""
    official: bool = False
    stars: int = 0
    body: str = ""
    remote_skill_url: str = ""
    source_ref: str = ""
    version: str = "1.0.0"
    permissions: List[str] = field(default_factory=list)
    network_required: bool = False
    input_schema: Dict[str, Any] = field(default_factory=dict)
    output_schema: Dict[str, Any] = field(default_factory=dict)
    conflict_group: str = ""
    catalog_path: str = ""
    semantic_terms: List[str] = field(default_factory=list)

    def to_dict(self, installed: bool = False, enabled: bool = False) -> Dict[str, Any]:
        installable = bool(self.body or self.remote_skill_url or self.catalog_path)
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "tags": list(self.tags),
            "triggers": list(self.triggers),
            "source_url": self.source_url,
            "official": self.official,
            "stars": self.stars,
            "installed": installed,
            "enabled": enabled,
            "has_instructions": installable,
            "installable": installable,
            "source_ref": self.source_ref,
            "version": self.version,
            "permissions": list(self.permissions),
            "network_required": self.network_required,
            "input_schema": dict(self.input_schema),
            "output_schema": dict(self.output_schema),
            "conflict_group": self.conflict_group,
        }


class SkillHubService:
    """Curated SkillHub with per-user lifecycle state and progressive disclosure."""

    def __init__(
        self,
        data_dir: str,
        enabled: bool = True,
        embed_fn: Optional[Callable[[str], List[float]]] = None,
        state_store: Any = None,
    ):
        self.enabled = bool(enabled)
        self.data_dir = os.path.abspath(os.path.expanduser(data_dir))
        self.state_path = os.path.join(self.data_dir, "installed.json")
        self.skills_dir = os.path.join(self.data_dir, "skills")
        self.embed_fn = embed_fn
        self.state_store = state_store
        self.adapter_dir = os.path.join(os.path.dirname(__file__), "adapters")
        self._manifest_embeddings: Dict[str, List[float]] = {}
        self.marketplace = build_marketplace(SkillManifest)

    def installed(self, user_id: str = "default_user") -> Dict[str, Any]:
        state = self._read_state(user_id)
        skills = []
        for skill_id, item in sorted(state.items(), key=lambda pair: pair[1].get("installed_at", 0), reverse=True):
            manifest = self.marketplace.get(skill_id)
            if not manifest:
                continue
            skills.append({
                **manifest.to_dict(installed=True, enabled=bool(item.get("enabled", True))),
                "installed_at": int(item.get("installed_at") or 0),
                "local_path": os.path.join(self._skill_dir(skill_id, user_id), "SKILL.md"),
            })
        return {"ok": True, "success": True, "skills": skills}

    def marketplace_payload(self, user_id: str = "default_user") -> Dict[str, Any]:
        state = self._read_state(user_id)
        featured, github = [], []
        for manifest in self.marketplace.values():
            payload = manifest.to_dict(
                installed=manifest.id in state,
                enabled=bool(state.get(manifest.id, {}).get("enabled", True)),
            )
            (featured if manifest.official else github).append(payload)
        github.sort(key=lambda item: int(item.get("stars") or 0), reverse=True)
        return {
            "ok": True,
            "success": True,
            "hub_status": "ok" if self.enabled else "disabled",
            "featured": featured,
            "github": github,
        }

    def install(self, skill_id: str, user_id: str = "default_user") -> Dict[str, Any]:
        clean_id = self._normalize_id(skill_id)
        manifest = self.marketplace.get(clean_id)
        if not self.enabled:
            raise ValueError("SkillHub 已关闭")
        if not manifest:
            raise ValueError("未知 skill_id，当前只允许安装精选清单中的 Skill")
        if not (manifest.body or manifest.remote_skill_url or manifest.catalog_path):
            raise ValueError("该项目仅供参考，请先查看 GitHub 并完成安全审计")
        body = self._load_install_body(manifest)
        state = self._read_state(user_id)
        state[clean_id] = {
            "enabled": True,
            "installed_at": int(state.get(clean_id, {}).get("installed_at") or time.time()),
            "path": self._skill_dir(clean_id, user_id),
            "version": manifest.version,
        }
        self._write_skill_files(manifest, body, user_id)
        self._write_state(state, user_id)
        return {"ok": True, "success": True, "skill": manifest.to_dict(installed=True, enabled=True)}

    def uninstall(self, skill_id: str, user_id: str = "default_user") -> Dict[str, Any]:
        clean_id = self._normalize_id(skill_id)
        state = self._read_state(user_id)
        removed = clean_id in state
        state.pop(clean_id, None)
        self._write_state(state, user_id)
        target = self._skill_dir(clean_id, user_id)
        if os.path.isdir(target):
            shutil.rmtree(target)
        return {"ok": True, "success": True, "removed": removed, "skill_id": clean_id}

    def toggle(self, skill_id: str, enabled: bool, user_id: str = "default_user") -> Dict[str, Any]:
        clean_id = self._normalize_id(skill_id)
        if clean_id not in self.marketplace:
            raise ValueError("未知 skill_id")
        state = self._read_state(user_id)
        if clean_id not in state:
            raise ValueError("Skill 尚未安装")
        state[clean_id]["enabled"] = bool(enabled)
        self._write_state(state, user_id)
        return {"ok": True, "success": True, "skill_id": clean_id, "enabled": bool(enabled)}

    def purge_user(self, user_id: str) -> None:
        """Remove filesystem state after an authenticated account deletion."""
        target = os.path.realpath(self._user_root(user_id))
        root = os.path.realpath(self.data_dir)
        if target != root and os.path.commonpath([root, target]) == root:
            shutil.rmtree(target, ignore_errors=True)

    def active_instructions(
        self,
        query: str,
        *,
        user_id: str = "default_user",
        max_skills: int = 2,
        max_chars: int = 2400,
        allow_embedding: bool = True,
    ) -> List[Dict[str, Any]]:
        query_text = str(query or "").lower().strip()
        state = self._read_state(user_id)
        candidates = []
        eligible: List[SkillManifest] = []
        for skill_id, item in state.items():
            if not bool(item.get("enabled", True)):
                continue
            manifest = self.marketplace.get(skill_id)
            if not manifest:
                continue
            eligible.append(manifest)
            score, triggers, reason = self._match_score(manifest, query_text, allow_embedding=False)
            if score > 0:
                candidates.append((score, manifest, triggers, reason))
        # Embeddings are a second-stage fallback only: one query embedding, then
        # compare against cached manifest vectors. This keeps explicit requests fast.
        if allow_embedding and not candidates and self.embed_fn and len(query_text) >= 6:
            try:
                query_vector = self.embed_fn(query_text)
            except Exception:
                query_vector = None
            if query_vector:
                for manifest in eligible:
                    score, triggers, reason = self._match_score(
                        manifest,
                        query_text,
                        query_vector=query_vector,
                        allow_embedding=True,
                    )
                    if score > 0:
                        candidates.append((score, manifest, triggers, reason))
        candidates.sort(key=lambda value: value[0], reverse=True)

        matches: List[Dict[str, Any]] = []
        conflict_groups: set[str] = set()
        for score, manifest, triggers, reason in candidates:
            if manifest.conflict_group and manifest.conflict_group in conflict_groups:
                continue
            content = self._read_skill_body(manifest, user_id)
            if not content:
                continue
            adapters = self._load_adapters(manifest.id)
            matches.append({
                "id": manifest.id,
                "name": manifest.name,
                "description": manifest.description,
                "path": os.path.join(self._skill_dir(manifest.id, user_id), "SKILL.md"),
                "matched_triggers": triggers,
                "match_score": round(score, 4),
                "match_reason": reason,
                "version": manifest.version,
                "permissions": list(manifest.permissions),
                "content_chars": len(content),
                "content": content[:max_chars],
                "adapter_chars": sum(int(item.get("loaded_chars") or 0) for item in adapters),
                "adapters": adapters,
            })
            if manifest.conflict_group:
                conflict_groups.add(manifest.conflict_group)
            if len(matches) >= max(1, max_skills):
                break
        return matches

    def _load_adapters(self, skill_id: str) -> List[Dict[str, Any]]:
        clean_id = self._normalize_id(skill_id)
        specs = (
            ("global", os.path.join(self.adapter_dir, "global.md"), _GLOBAL_ADAPTER_MAX_CHARS),
            (clean_id, os.path.join(self.adapter_dir, f"{clean_id}.md"), _SKILL_ADAPTER_MAX_CHARS),
        )
        adapters: List[Dict[str, Any]] = []
        for adapter_id, path, max_chars in specs:
            try:
                with open(path, "r", encoding="utf-8") as handle:
                    content = handle.read(16 * 1024).strip()
            except FileNotFoundError:
                continue
            if not content:
                continue
            loaded = content[:max_chars]
            adapters.append({
                "id": adapter_id,
                "path": path,
                "content_chars": len(content),
                "loaded_chars": len(loaded),
                "content": loaded,
            })
        return adapters

    def _user_root(self, user_id: str) -> str:
        value = str(user_id or "default_user")
        if value == "default_user":
            return self.data_dir
        digest = hashlib.sha256(value.encode("utf-8")).hexdigest()[:24]
        return os.path.join(self.data_dir, "users", digest)

    def _read_state(self, user_id: str = "default_user") -> Dict[str, Dict[str, Any]]:
        if self.state_store is not None and getattr(self.state_store, "_pg", None) is not None:
            try:
                return dict(self.state_store.load_skill_state(user_id) or {})
            except Exception:
                pass
        try:
            with open(os.path.join(self._user_root(user_id), "installed.json"), "r", encoding="utf-8") as handle:
                data = json.load(handle)
        except (FileNotFoundError, json.JSONDecodeError):
            return {}
        if not isinstance(data, dict):
            return {}
        return {str(key): value for key, value in data.items() if isinstance(value, dict)}

    def _write_state(self, state: Dict[str, Dict[str, Any]], user_id: str = "default_user") -> None:
        user_root = self._user_root(user_id)
        os.makedirs(user_root, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(prefix="installed-", suffix=".json", dir=user_root)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(state, handle, ensure_ascii=False, indent=2, sort_keys=True)
            os.replace(tmp_path, os.path.join(user_root, "installed.json"))
            if self.state_store is not None and getattr(self.state_store, "_pg", None) is not None:
                self.state_store.replace_skill_state(user_id, state)
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

    def _skill_dir(self, skill_id: str, user_id: str = "default_user") -> str:
        return os.path.join(self._user_root(user_id), "skills", skill_id)

    def _write_skill_files(self, manifest: SkillManifest, content: str, user_id: str = "default_user") -> None:
        target = self._skill_dir(manifest.id, user_id)
        os.makedirs(target, exist_ok=True)
        if manifest.catalog_path and os.path.isdir(manifest.catalog_path):
            shutil.copytree(manifest.catalog_path, target, dirs_exist_ok=True)
        body = str(content or "").strip() + "\n"
        metadata = {
            "id": manifest.id,
            "name": manifest.name,
            "description": manifest.description,
            "tags": manifest.tags,
            "triggers": manifest.triggers,
            "source_url": manifest.source_url,
            "source_ref": manifest.source_ref,
            "remote_skill_url": manifest.remote_skill_url,
            "version": manifest.version,
            "permissions": manifest.permissions,
            "network_required": manifest.network_required,
            "input_schema": manifest.input_schema,
            "output_schema": manifest.output_schema,
            "conflict_group": manifest.conflict_group,
            "sha256": hashlib.sha256(body.encode("utf-8")).hexdigest(),
        }
        with open(os.path.join(target, "skill.json"), "w", encoding="utf-8") as handle:
            json.dump(metadata, handle, ensure_ascii=False, indent=2, sort_keys=True)
        with open(os.path.join(target, "SKILL.md"), "w", encoding="utf-8") as handle:
            handle.write(body)

    def _read_skill_body(self, manifest: SkillManifest, user_id: str = "default_user") -> str:
        for path in (
            os.path.join(self._skill_dir(manifest.id, user_id), "SKILL.md"),
            os.path.join(manifest.catalog_path, "SKILL.md") if manifest.catalog_path else "",
        ):
            if not path:
                continue
            try:
                with open(path, "r", encoding="utf-8") as handle:
                    return handle.read(12000).strip()
            except FileNotFoundError:
                continue
        return manifest.body.strip()

    @staticmethod
    def _load_install_body(manifest: SkillManifest) -> str:
        if manifest.body.strip():
            return manifest.body.strip()
        if manifest.catalog_path:
            with open(os.path.join(manifest.catalog_path, "SKILL.md"), "r", encoding="utf-8") as handle:
                return handle.read(_MAX_REMOTE_SKILL_BYTES).strip()
        url = str(manifest.remote_skill_url or "").strip()
        if not any(url.startswith(prefix) for prefix in _TRUSTED_REMOTE_SKILL_PREFIXES):
            raise ValueError("远程 Skill 来源不在允许列表中")
        response = None
        last_error: Optional[requests.RequestException] = None
        for attempt in range(_REMOTE_DOWNLOAD_ATTEMPTS):
            try:
                response = requests.get(url, timeout=(3, 15))
                response.raise_for_status()
                last_error = None
                break
            except requests.RequestException as exc:
                last_error = exc
                if attempt + 1 < _REMOTE_DOWNLOAD_ATTEMPTS:
                    time.sleep(0.25 * (attempt + 1))
        if response is None or last_error is not None:
            raise ValueError(f"下载 Skill 失败：{last_error}") from last_error
        content = response.content
        if not content or len(content) > _MAX_REMOTE_SKILL_BYTES:
            raise ValueError("远程 Skill 内容为空或超过 64KB 限制")
        text = content.decode("utf-8", errors="strict").strip()
        if "# " not in text or "name:" not in text[:1200]:
            raise ValueError("远程文件不是有效的 SKILL.md")
        return text

    def _match_score(
        self,
        manifest: SkillManifest,
        query_text: str,
        *,
        query_vector: Optional[List[float]] = None,
        allow_embedding: bool = True,
    ) -> tuple[float, List[str], str]:
        explicit = [manifest.id.lower(), manifest.name.lower(), f"${manifest.id.lower()}"]
        explicit_hits = [value for value in explicit if value and value in query_text]
        if explicit_hits:
            return 1.0, explicit_hits, "explicit"
        matched = [term for term in manifest.triggers if term and term.lower() in query_text]
        if matched:
            return min(0.99, 0.9 + 0.02 * len(matched)), matched, "keyword"
        aliases = [term for term in manifest.semantic_terms if term and term.lower() in query_text]
        if aliases:
            return min(0.89, 0.78 + 0.02 * len(aliases)), aliases, "semantic_alias"
        if not allow_embedding or not self.embed_fn or len(query_text) < 6:
            return 0.0, [], "none"
        try:
            if query_vector is None:
                query_vector = self.embed_fn(query_text)
            manifest_vector = self._manifest_embeddings.get(manifest.id)
            if manifest_vector is None:
                manifest_vector = self.embed_fn(" ".join([manifest.name, manifest.description, *manifest.triggers, *manifest.semantic_terms]))
                self._manifest_embeddings[manifest.id] = manifest_vector
            similarity = self._cosine(query_vector, manifest_vector)
            # Embedding matching is only a last-resort recall path.  A lower
            # threshold made unrelated short requests (songs, algorithms,
            # generic recall questions) activate research skills.
            if similarity >= 0.82:
                return min(0.77, similarity), [], "embedding"
        except Exception:
            pass
        return 0.0, [], "none"

    @staticmethod
    def _cosine(a: List[float], b: List[float]) -> float:
        if not a or len(a) != len(b):
            return 0.0
        denominator = sqrt(sum(value * value for value in a)) * sqrt(sum(value * value for value in b))
        if denominator <= 0:
            return 0.0
        return sum(x * y for x, y in zip(a, b)) / denominator

    @staticmethod
    def _normalize_id(skill_id: str) -> str:
        value = str(skill_id or "").strip().lower()
        if not re.fullmatch(r"[a-z0-9][a-z0-9._-]{1,80}", value):
            raise ValueError("无效 skill_id")
        return value
