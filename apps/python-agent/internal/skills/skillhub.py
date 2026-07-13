import hashlib
import json
import os
import re
import shutil
import tempfile
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List

import requests


_ANTHROPIC_SKILLS_REF = "9d2f1ae187231d8199c64b5b762e1bdf2244733d"
_MAX_REMOTE_SKILL_BYTES = 64 * 1024
_REMOTE_DOWNLOAD_ATTEMPTS = 3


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

    def to_dict(self, installed: bool = False, enabled: bool = False) -> Dict[str, Any]:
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
            "has_instructions": bool(self.body or self.remote_skill_url),
            "installable": bool(self.body or self.remote_skill_url),
            "source_ref": self.source_ref,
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
        self.skills_dir = os.path.join(self.data_dir, "skills")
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
                "local_path": os.path.join(self._skill_dir(skill_id), "SKILL.md"),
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
        if not (manifest.body or manifest.remote_skill_url):
            raise ValueError("该项目仅供参考，不包含可安装的 Skill 指令")
        body = self._load_install_body(manifest)
        state = self._read_state()
        state[clean_id] = {
            "enabled": True,
            "installed_at": int(state.get(clean_id, {}).get("installed_at") or time.time()),
            "path": self._skill_dir(clean_id),
        }
        self._write_skill_files(manifest, body)
        self._write_state(state)
        return {"ok": True, "success": True, "skill": manifest.to_dict(installed=True, enabled=True)}

    def uninstall(self, skill_id: str) -> Dict[str, Any]:
        clean_id = self._normalize_id(skill_id)
        state = self._read_state()
        removed = clean_id in state
        state.pop(clean_id, None)
        self._write_state(state)
        target = self._skill_dir(clean_id)
        if os.path.isdir(target):
            shutil.rmtree(target)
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

    def active_instructions(self, query: str, *, max_skills: int = 2, max_chars: int = 2400) -> List[Dict[str, Any]]:
        query_text = str(query or "").lower()
        state = self._read_state()
        matches: List[Dict[str, Any]] = []
        for skill_id, item in state.items():
            if not bool(item.get("enabled", True)):
                continue
            manifest = self.marketplace.get(skill_id)
            if not manifest:
                continue
            if not self._matches_query(manifest, query_text):
                continue
            content = self._read_skill_body(manifest)
            if not content:
                continue
            matches.append({
                "id": manifest.id,
                "name": manifest.name,
                "description": manifest.description,
                "path": os.path.join(self._skill_dir(manifest.id), "SKILL.md"),
                "matched_triggers": [t for t in manifest.triggers if t and t.lower() in query_text],
                "content_chars": len(content),
                "content": content[:max_chars],
            })
            if len(matches) >= max(1, max_skills):
                break
        return matches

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

    def _skill_dir(self, skill_id: str) -> str:
        return os.path.join(self.skills_dir, skill_id)

    def _write_skill_files(self, manifest: SkillManifest, content: str) -> None:
        target = self._skill_dir(manifest.id)
        os.makedirs(target, exist_ok=True)
        body = str(content or "").strip() + "\n"
        manifest_json = {
            "id": manifest.id,
            "name": manifest.name,
            "description": manifest.description,
            "tags": manifest.tags,
            "triggers": manifest.triggers,
            "source_url": manifest.source_url,
            "source_ref": manifest.source_ref,
            "remote_skill_url": manifest.remote_skill_url,
            "sha256": hashlib.sha256(body.encode("utf-8")).hexdigest(),
        }
        with open(os.path.join(target, "skill.json"), "w", encoding="utf-8") as handle:
            json.dump(manifest_json, handle, ensure_ascii=False, indent=2, sort_keys=True)
        with open(os.path.join(target, "SKILL.md"), "w", encoding="utf-8") as handle:
            handle.write(body)

    def _read_skill_body(self, manifest: SkillManifest) -> str:
        path = os.path.join(self._skill_dir(manifest.id), "SKILL.md")
        try:
            with open(path, "r", encoding="utf-8") as handle:
                content = handle.read(12000)
        except FileNotFoundError:
            return manifest.body.strip()
        return content.strip()

    @staticmethod
    def _load_install_body(manifest: SkillManifest) -> str:
        if manifest.body.strip():
            return manifest.body.strip()
        url = str(manifest.remote_skill_url or "").strip()
        if not url.startswith("https://raw.githubusercontent.com/anthropics/skills/"):
            raise ValueError("远程 Skill 来源不在允许列表中")
        response = None
        last_error: requests.RequestException | None = None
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

    @staticmethod
    def _matches_query(manifest: SkillManifest, query_text: str) -> bool:
        haystack = query_text.lower()
        for trigger in manifest.triggers:
            if trigger and trigger.lower() in haystack:
                return True
        return False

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
                id="python-style",
                name="Python Code Style",
                description="用户没有指定语言时，代码题默认用 Python，并保留代码块、行号友好的结构。",
                tags=["Python", "代码"],
                triggers=["代码", "算法", "leetcode", "两数之和", "写一个函数", "实现一个"],
                source_url="https://github.com/wara886/AGI-saber",
                official=True,
                body="""# Python Code Style

Use this skill only for coding, algorithm, or implementation questions.

Instructions:
- If the user does not specify a programming language, answer with Python.
- Keep runnable code inside fenced Markdown code blocks with language `python`.
- For LeetCode-style questions, provide a short idea, Python solution, and complexity.
- Preserve JSON or code structure; do not rewrite code into plain prose.
- Avoid Java/C++/Go/JavaScript unless the user explicitly asks for them.
""",
            ),
            SkillManifest(
                id="concise-answer",
                name="Concise Technical Answer",
                description="普通技术问题默认短答，减少铺垫和目录式长文。",
                tags=["简洁", "回答风格"],
                triggers=["简洁", "短一点", "直接说", "概念", "是什么", "解释一下"],
                source_url="https://github.com/wara886/AGI-saber",
                official=True,
                body="""# Concise Technical Answer

Use this skill only when the user asks for a concept explanation or explicitly wants a concise answer.

Instructions:
- Start with the direct answer.
- Prefer 2-5 sentences or 3-5 bullets.
- Do not add long headings, tables, or background unless the user asks.
- If the topic has tradeoffs, mention only the most important one.
""",
            ),
            SkillManifest(
                id="anthropic-frontend-design",
                name="Anthropic Frontend Design",
                description="为界面改版提供有主题依据的配色、排版、布局和自检流程，避免模板化 UI。",
                tags=["前端", "设计"],
                triggers=["前端设计", "界面设计", "UI设计", "优化界面", "美化页面", "视觉改版"],
                source_url="https://github.com/anthropics/skills/tree/main/skills/frontend-design",
                stars=0,
                remote_skill_url=(
                    "https://raw.githubusercontent.com/anthropics/skills/"
                    f"{_ANTHROPIC_SKILLS_REF}/skills/frontend-design/SKILL.md"
                ),
                source_ref=_ANTHROPIC_SKILLS_REF,
            ),
            SkillManifest(
                id="anthropic-doc-coauthoring",
                name="Anthropic Doc Co-authoring",
                description="用上下文收集、分段共创和读者测试三阶段流程协作撰写技术文档。",
                tags=["文档", "协作"],
                triggers=["写技术文档", "撰写方案", "设计文档", "写PRD", "写RFC", "决策文档"],
                source_url="https://github.com/anthropics/skills/tree/main/skills/doc-coauthoring",
                stars=0,
                remote_skill_url=(
                    "https://raw.githubusercontent.com/anthropics/skills/"
                    f"{_ANTHROPIC_SKILLS_REF}/skills/doc-coauthoring/SKILL.md"
                ),
                source_ref=_ANTHROPIC_SKILLS_REF,
            ),
        ]
        return {item.id: item for item in items}
