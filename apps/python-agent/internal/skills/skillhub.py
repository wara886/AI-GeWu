import json
import os
import re
import tempfile
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass(frozen=True)
class SkillManifest:
    id: str
    name: str
    description: str
    tags: List[str] = field(default_factory=list)
    source_url: str = ""
    official: bool = False
    stars: int = 0

    def to_dict(self, installed: bool = False, enabled: bool = False) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "tags": list(self.tags),
            "source_url": self.source_url,
            "official": self.official,
            "stars": self.stars,
            "installed": installed,
            "enabled": enabled,
        }


class SkillHubService:
    """Small local SkillHub registry.

    It mirrors the Go API shape, but intentionally avoids arbitrary remote
    installation. A skill_id must exist in the curated marketplace before it can
    be installed into local state.
    """

    def __init__(self, data_dir: str, enabled: bool = True):
        self.enabled = bool(enabled)
        self.data_dir = os.path.abspath(os.path.expanduser(data_dir))
        self.state_path = os.path.join(self.data_dir, "installed.json")
        self.marketplace = self._default_marketplace()

    def installed(self) -> Dict[str, Any]:
        state = self._read_state()
        skills = []
        for skill_id, item in sorted(state.items(), key=lambda pair: pair[1].get("installed_at", 0), reverse=True):
            manifest = self.marketplace.get(skill_id)
            if not manifest:
                continue
            skills.append({
                **manifest.to_dict(installed=True, enabled=bool(item.get("enabled", True))),
                "installed_at": int(item.get("installed_at") or 0),
            })
        return {"ok": True, "success": True, "skills": skills}

    def marketplace_payload(self) -> Dict[str, Any]:
        state = self._read_state()
        featured = []
        github = []
        for manifest in self.marketplace.values():
            payload = manifest.to_dict(
                installed=manifest.id in state,
                enabled=bool(state.get(manifest.id, {}).get("enabled", True)),
            )
            if manifest.official:
                featured.append(payload)
            else:
                github.append(payload)
        github.sort(key=lambda item: int(item.get("stars") or 0), reverse=True)
        return {
            "ok": True,
            "success": True,
            "hub_status": "ok" if self.enabled else "disabled",
            "featured": featured,
            "github": github,
        }

    def install(self, skill_id: str) -> Dict[str, Any]:
        clean_id = self._normalize_id(skill_id)
        manifest = self.marketplace.get(clean_id)
        if not self.enabled:
            raise ValueError("SkillHub 已关闭")
        if not manifest:
            raise ValueError("未知 skill_id，当前只允许安装官方清单中的 Skill")
        state = self._read_state()
        state[clean_id] = {
            "enabled": True,
            "installed_at": int(state.get(clean_id, {}).get("installed_at") or time.time()),
        }
        self._write_state(state)
        return {"ok": True, "success": True, "skill": manifest.to_dict(installed=True, enabled=True)}

    def uninstall(self, skill_id: str) -> Dict[str, Any]:
        clean_id = self._normalize_id(skill_id)
        state = self._read_state()
        removed = clean_id in state
        state.pop(clean_id, None)
        self._write_state(state)
        return {"ok": True, "success": True, "removed": removed, "skill_id": clean_id}

    def toggle(self, skill_id: str, enabled: bool) -> Dict[str, Any]:
        clean_id = self._normalize_id(skill_id)
        if clean_id not in self.marketplace:
            raise ValueError("未知 skill_id")
        state = self._read_state()
        if clean_id not in state:
            raise ValueError("Skill 尚未安装")
        state[clean_id]["enabled"] = bool(enabled)
        self._write_state(state)
        return {"ok": True, "success": True, "skill_id": clean_id, "enabled": bool(enabled)}

    def _read_state(self) -> Dict[str, Dict[str, Any]]:
        try:
            with open(self.state_path, "r", encoding="utf-8") as handle:
                data = json.load(handle)
        except FileNotFoundError:
            return {}
        except json.JSONDecodeError:
            return {}
        if not isinstance(data, dict):
            return {}
        return {str(k): v for k, v in data.items() if isinstance(v, dict)}

    def _write_state(self, state: Dict[str, Dict[str, Any]]) -> None:
        os.makedirs(self.data_dir, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(prefix="installed-", suffix=".json", dir=self.data_dir)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(state, handle, ensure_ascii=False, indent=2, sort_keys=True)
            os.replace(tmp_path, self.state_path)
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

    @staticmethod
    def _normalize_id(skill_id: str) -> str:
        value = str(skill_id or "").strip().lower()
        if not re.fullmatch(r"[a-z0-9][a-z0-9._-]{1,80}", value):
            raise ValueError("无效 skill_id")
        return value

    @staticmethod
    def _default_marketplace() -> Dict[str, SkillManifest]:
        items = [
            SkillManifest(
                id="rag-benchmark",
                name="RAG Benchmark",
                description="评估知识库检索、证据覆盖和回答质量，适合持续压测学习资料库。",
                tags=["RAG", "评测"],
                source_url="https://github.com/explodinggradients/ragas",
                official=True,
            ),
            SkillManifest(
                id="docker-sandbox",
                name="Docker Sandbox",
                description="把命令执行、代码运行和外部 IO 放进受限沙箱，降低 Agent 执行风险。",
                tags=["沙箱", "安全"],
                source_url="https://docs.docker.com/engine/security/",
                official=True,
            ),
            SkillManifest(
                id="openai-agents-sdk",
                name="OpenAI Agents SDK",
                description="参考 Agent 工具调用、handoff、guardrail 和 tracing 的工程化设计。",
                tags=["Agent", "工具"],
                source_url="https://github.com/openai/openai-agents-python",
                stars=19000,
            ),
            SkillManifest(
                id="mcp-servers",
                name="MCP Servers",
                description="参考 MCP 工具生态，把外部数据源和开发工具接入客户端。",
                tags=["MCP", "生态"],
                source_url="https://github.com/modelcontextprotocol/servers",
                stars=28000,
            ),
        ]
        return {item.id: item for item in items}
