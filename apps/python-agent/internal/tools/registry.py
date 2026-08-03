"""Owner-scoped registry for dynamically registered tools."""

from __future__ import annotations

import re
import threading
from typing import Dict, List

from internal.tools.tools import Tool


class ToolRegistryError(ValueError):
    """Raised when a dynamic tool cannot be registered safely."""


class OwnerScopedToolRegistry:
    """Keep dynamic tools isolated without mutating the process-wide tool set."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._tools_by_owner: Dict[str, Dict[str, Tool]] = {}

    @staticmethod
    def normalize_owner(owner_id: str) -> str:
        owner = re.sub(r"[^A-Za-z0-9_.@-]", "_", str(owner_id or "").strip())[:64]
        if not owner:
            raise ToolRegistryError("owner_id 不能为空")
        return owner

    @staticmethod
    def normalize_tool_name(name: str) -> str:
        tool_name = str(name or "").strip()
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_.-]{0,63}", tool_name):
            raise ToolRegistryError("工具名必须以字母开头，且只能包含字母、数字、点、下划线或连字符")
        return tool_name

    def register(self, owner_id: str, tool: Tool) -> Tool:
        owner = self.normalize_owner(owner_id)
        tool_name = self.normalize_tool_name(tool.name)
        tool.name = tool_name
        with self._lock:
            self._tools_by_owner.setdefault(owner, {})[tool_name] = tool
        return tool

    def unregister(self, owner_id: str, tool_name: str) -> bool:
        owner = self.normalize_owner(owner_id)
        name = self.normalize_tool_name(tool_name)
        with self._lock:
            owner_tools = self._tools_by_owner.get(owner)
            if not owner_tools or name not in owner_tools:
                return False
            del owner_tools[name]
            if not owner_tools:
                self._tools_by_owner.pop(owner, None)
            return True

    def snapshot(self, owner_id: str) -> Dict[str, Tool]:
        owner = self.normalize_owner(owner_id)
        with self._lock:
            return dict(self._tools_by_owner.get(owner, {}))

    def names(self, owner_id: str) -> List[str]:
        return sorted(self.snapshot(owner_id))

    def clear_owner(self, owner_id: str) -> None:
        owner = self.normalize_owner(owner_id)
        with self._lock:
            self._tools_by_owner.pop(owner, None)
