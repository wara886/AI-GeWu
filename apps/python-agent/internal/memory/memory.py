# memory — 三层记忆系统（短期 / 长期 / 用户偏好）
import json
import logging
import math
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from config.config import APIConfig
from internal.infra.infra import Infrastructure

logger = logging.getLogger(__name__)


@dataclass
class Item:
    content: str
    importance: float = 0.5
    embedding: Optional[List[float]] = None
    id: int = 0
    category: str = "general"
    tags: List[str] = field(default_factory=list)
    slot_hint: str = ""
    created_at: Any = None
    last_accessed: Any = None
    superseded: bool = False
    supersedes: Optional[List[int]] = None
    quarantined: bool = False
    quarantine_reason: str = ""


class ShortTerm:
    """短期记忆 - 滑动窗口存储最近 N 轮对话。"""

    def __init__(self, max_turns: int = 10):
        self.max_turns = max(1, max_turns)
        self.messages: List[Dict[str, str]] = []

    def add(self, role: str, content: str):
        self.messages.append({"role": role, "content": content})
        while len(self.messages) > self.max_turns * 2:
            self.messages.pop(0)

    def get(self) -> List[Dict[str, str]]:
        return self.messages.copy()

    def clear(self):
        self.messages = []

    def count(self) -> int:
        return len(self.messages)


def _tokenize_zh(text: str) -> List[str]:
    """中英文混合分词：中文按字、英文/数字按词。"""
    tokens: List[str] = []
    word = ""
    for ch in text:
        cp = ord(ch)
        if 0x4E00 <= cp <= 0x9FFF:
            if word:
                tokens.append(word.lower())
                word = ""
            tokens.append(ch)
        elif ch.isalnum():
            word += ch
        else:
            if word:
                tokens.append(word.lower())
                word = ""
    if word:
        tokens.append(word.lower())
    return tokens


class LongTerm:
    """长期记忆 - 基于 embedding 的语义记忆。"""

    def __init__(self, cfg: APIConfig, inf: Infrastructure, user_id: str = "default_user"):
        self.cfg = cfg
        self.inf = inf
        self.user_id = user_id or "default_user"
        self.items: List[Item] = []
        self._embed_fn: Optional[Any] = None
        self._query_embed_fn: Optional[Any] = None
        self._last_consolidate_ts = 0.0
        self._items_since_last = 0

    def set_embed_fn(self, fn):
        self._embed_fn = fn
        self._query_embed_fn = fn

    def set_query_embed_fn(self, fn):
        self._query_embed_fn = fn

    def load_from_storage(self):
        try:
            rows = self.inf.load_long_term_items(self.user_id)
        except TypeError:
            rows = self.inf.load_long_term_items()
        self.items = [
            Item(
                id=getattr(r, "id", 0),
                content=r.content,
                importance=r.importance,
                embedding=r.embedding,
                category=str(getattr(r, "category", "general") or "general"),
                tags=list(getattr(r, "tags", []) or []),
                slot_hint=str(getattr(r, "slot_hint", "") or ""),
                created_at=getattr(r, "created_at", None),
                last_accessed=getattr(r, "last_accessed", None),
                superseded=bool(getattr(r, "superseded", False)),
                supersedes=list(getattr(r, "supersedes", []) or []),
                quarantined=bool(getattr(r, "quarantined", False)),
                quarantine_reason=str(getattr(r, "quarantine_reason", "") or ""),
            )
            for r in rows
        ]
        logger.info("✅ 从存储恢复了用户 %s 的 %d 条长期记忆", self.user_id, len(self.items))

    def add(
        self,
        content: str,
        importance: float = 0.5,
        category: str = "",
        tags: Optional[List[str]] = None,
        slot_hint: str = "",
    ):
        meta = classify_memory_metadata(content, category=category, tags=tags, slot_hint=slot_hint)
        category = meta["category"]
        tags = meta["tags"]
        slot_hint = meta["slot_hint"]
        embedding = None
        if self._embedding_enabled() and self._embed_fn:
            try:
                embedding = self._embed_fn(content)
            except Exception as e:
                logger.warning("⚠️  向量化失败: %s", e)

        emb_json = json.dumps(embedding) if embedding else "null"
        old_ids = self._conflicting_item_ids(content)
        saved_id = -1
        try:
            saved_id = self.inf.save_long_term_item(
                content,
                importance,
                emb_json,
                self.user_id,
                category,
                tags,
                slot_hint,
            )
        except TypeError:
            try:
                saved_id = self.inf.save_long_term_item(content, importance, emb_json, self.user_id)
            except TypeError:
                saved_id = self.inf.save_long_term_item(content, importance, emb_json)
        item = Item(
            content=content,
            importance=importance,
            embedding=embedding,
            id=saved_id if saved_id and saved_id > 0 else 0,
            category=category,
            tags=list(tags or []),
            slot_hint=slot_hint,
            supersedes=list(old_ids),
        )
        self.items.append(item)
        self._items_since_last += 1
        if old_ids:
            self.mark_superseded(old_ids, item.id)
            if hasattr(self.inf, "mark_long_term_superseded"):
                try:
                    self.inf.mark_long_term_superseded(old_ids, item.id, self.user_id)
                except TypeError:
                    self.inf.mark_long_term_superseded(old_ids, item.id)

    def recall(self, query: str, top_k: int = 3) -> List[Item]:
        if not self.items:
            return []
        if not self._embedding_enabled():
            return self.recall_lexical(query, top_k=top_k)

        query_emb = None
        if self._query_embed_fn:
            try:
                query_emb = self._query_embed_fn(query)
            except Exception as e:
                logger.warning("⚠️  查询向量化失败: %s", e)
                query_emb = None

        if not query_emb:
            return [
                item
                for item in self.items
                if not getattr(item, "superseded", False) and not getattr(item, "quarantined", False)
            ][:top_k]

        scored: List[tuple] = []
        for item in self.items:
            if getattr(item, "superseded", False) or getattr(item, "quarantined", False):
                continue
            if item.embedding:
                sim = self._cosine_similarity(query_emb, item.embedding)
                score = sim * 0.7 + item.importance * 0.3
                scored.append((item, score))

        scored.sort(key=lambda x: x[1], reverse=True)
        return [item for item, score in scored[:top_k] if score >= 0.4]

    def recall_filtered(
        self,
        query: str,
        top_k: int = 3,
        categories: Optional[List[str]] = None,
        require_tags: Optional[List[str]] = None,
        min_score: float = 0.0,
        max_age_hours: int = 0,
    ) -> List[Item]:
        """Recall memory with Go-style category/tag/age filters."""
        if not self.items:
            return []
        scored = self._rank_items(query)
        if not scored:
            scored = [(item, float(getattr(item, "importance", 0.5) or 0.5)) for item in self.items]
        result: List[Item] = []
        for item, score in scored:
            if getattr(item, "superseded", False) or getattr(item, "quarantined", False):
                continue
            if not _matches_memory_filter(item, categories, require_tags, max_age_hours):
                continue
            if min_score > 0 and score < min_score:
                continue
            result.append(item)
            if top_k > 0 and len(result) >= top_k:
                break
        return result

    def recall_lexical(self, query: str, top_k: int = 3) -> List[Item]:
        """Recall long-term memory without calling embedding APIs."""
        scored = self._rank_items(query, lexical_only=True)
        return [item for item, score in scored[:top_k] if score >= 0.25]

    def _rank_items(self, query: str, lexical_only: bool = False) -> List[tuple]:
        query_tokens = set(_tokenize_zh(query or ""))
        if not query_tokens:
            return []
        scored: List[tuple] = []
        for item in self.items:
            if getattr(item, "superseded", False) or getattr(item, "quarantined", False):
                continue
            item_tokens = set(_tokenize_zh(item.content or ""))
            if not item_tokens:
                continue
            overlap = len(query_tokens & item_tokens)
            if overlap <= 0:
                continue
            score = overlap / max(len(query_tokens), 1)
            score = score * 0.7 + float(item.importance or 0.5) * 0.3
            scored.append((item, score))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored

    def _embedding_enabled(self) -> bool:
        return bool(getattr(self.cfg, "memory_embedding_enabled", False))

    def _cosine_similarity(self, a: List[float], b: List[float]) -> float:
        if len(a) != len(b):
            return 0.0
        dot = sum(x * y for x, y in zip(a, b))
        na = math.sqrt(sum(x * x for x in a))
        nb = math.sqrt(sum(x * x for x in b))
        if na == 0 or nb == 0:
            return 0.0
        return dot / (na * nb)

    def need_consolidation(self) -> bool:
        return self._items_since_last >= max(1, self.cfg.memory_consolidation_trigger)

    def consolidate(self):
        """合并/去重 + 衰减 + TTL 淘汰。仅在 need_consolidation 为真时调用。"""
        if not self.items:
            return

        logger.info("🔄 开始记忆合并...")
        now = time.time()
        elapsed_days = (now - self._last_consolidate_ts) / 86400.0 if self._last_consolidate_ts > 0 else 1.0
        self._last_consolidate_ts = now
        self._items_since_last = 0

        # 1) 重复项合并：保留 importance 较高者
        to_remove = set()
        for i in range(len(self.items)):
            if i in to_remove:
                continue
            for j in range(i + 1, len(self.items)):
                if j in to_remove:
                    continue
                sim = self._compute_similarity(self.items[i].content, self.items[j].content)
                if sim >= self.cfg.memory_consolidation_dedup:
                    drop = i if self.items[i].importance < self.items[j].importance else j
                    to_remove.add(drop)
        self.items = [item for i, item in enumerate(self.items) if i not in to_remove]

        # 2) 按时间间隔衰减（避免每轮对话都被衰减一次）
        decay = self.cfg.memory_consolidation_decay_rate ** max(elapsed_days, 0.0)
        for item in self.items:
            item.importance *= decay

        # 3) TTL 淘汰
        self.items = [item for item in self.items if item.importance >= self.cfg.memory_consolidation_min_import]
        logger.info("✅ 记忆合并完成，剩余 %d 条", len(self.items))

    def mark_superseded(self, old_ids: List[int], new_id: int = 0) -> List[int]:
        marked: List[int] = []
        old_set = {int(item_id) for item_id in old_ids if item_id}
        for item in self.items:
            if item.id in old_set and not item.superseded:
                item.superseded = True
                marked.append(item.id)
            if new_id and item.id == new_id:
                existing = list(item.supersedes or [])
                for old_id in old_set:
                    if old_id not in existing:
                        existing.append(old_id)
                item.supersedes = existing
        return marked

    def quarantine(self, item_id: int, reason: str = "") -> bool:
        target_id = int(item_id or 0)
        if not target_id:
            return False
        updated = False
        for item in self.items:
            if item.id == target_id:
                item.quarantined = True
                item.quarantine_reason = reason or ""
                updated = True
                break
        if hasattr(self.inf, "set_long_term_quarantine"):
            try:
                stored = self.inf.set_long_term_quarantine(target_id, True, reason or "", self.user_id)
            except TypeError:
                stored = self.inf.set_long_term_quarantine(target_id, True, reason or "")
            updated = bool(stored) or updated
            if stored and not updated and hasattr(self.inf, "load_long_term_items"):
                self.load_from_storage()
        return updated

    def unquarantine(self, item_id: int) -> bool:
        target_id = int(item_id or 0)
        if not target_id:
            return False
        updated = False
        for item in self.items:
            if item.id == target_id:
                item.quarantined = False
                item.quarantine_reason = ""
                updated = True
                break
        if hasattr(self.inf, "set_long_term_quarantine"):
            try:
                stored = self.inf.set_long_term_quarantine(target_id, False, "", self.user_id)
            except TypeError:
                stored = self.inf.set_long_term_quarantine(target_id, False, "")
            updated = bool(stored) or updated
            if stored and hasattr(self.inf, "load_long_term_items"):
                self.load_from_storage()
        return updated

    def quarantined_items(self, limit: int = 50) -> List[Dict[str, Any]]:
        max_items = max(1, min(int(limit or 50), 200))
        items = []
        for item in self.items:
            if not getattr(item, "quarantined", False):
                continue
            items.append({
                "id": getattr(item, "id", 0),
                "content": getattr(item, "content", ""),
                "importance": float(getattr(item, "importance", 0.0) or 0.0),
                "quarantined": True,
                "quarantine_reason": str(getattr(item, "quarantine_reason", "") or ""),
            })
        return items[:max_items]

    def _conflicting_item_ids(self, content: str) -> List[int]:
        category, value = _memory_fact_signature(content)
        if not category or not value:
            return []
        old_ids = []
        for item in self.items:
            if getattr(item, "superseded", False) or getattr(item, "quarantined", False) or not getattr(item, "id", 0):
                continue
            old_category, old_value = _memory_fact_signature(item.content)
            if old_category == category and old_value and old_value != value:
                old_ids.append(item.id)
        return old_ids

    def _compute_similarity(self, a: str, b: str) -> float:
        """中英文 Jaccard 相似度。"""
        tokens_a = set(_tokenize_zh(a))
        tokens_b = set(_tokenize_zh(b))
        if not tokens_a or not tokens_b:
            return 0.0
        return len(tokens_a & tokens_b) / len(tokens_a | tokens_b)


def _memory_fact_signature(content: str) -> tuple[str, str]:
    text = re.sub(r"\s+", "", str(content or ""))
    if not text:
        return "", ""
    match = re.search(r"(?:我叫|我的名字是|姓名[:：=]?)([\w\u4e00-\u9fff]{1,30})", text)
    if match:
        return "identity:name", match.group(1)
    match = re.search(r"(?:我(?:现在)?(?:喜欢|爱)|喜好[:：=]?)([^，。,.!?！？；;]{1,80})", text)
    if match:
        return "preference:like", match.group(1)
    match = re.search(r"(?:我(?:现在)?不(?:喜欢|爱)|讨厌|不喜好)([^，。,.!?！？；;]{1,80})", text)
    if match:
        return "preference:like", "NOT:" + match.group(1)
    return "", ""


def classify_memory_metadata(
    content: str,
    *,
    category: str = "",
    tags: Optional[List[str]] = None,
    slot_hint: str = "",
) -> Dict[str, Any]:
    """Small deterministic classifier for Go-style memory metadata."""
    supplied_tags = [str(tag).strip() for tag in (tags or []) if str(tag).strip()]
    if category:
        return {"category": str(category), "tags": supplied_tags, "slot_hint": str(slot_hint or "")}
    text = str(content or "")
    compact = re.sub(r"\s+", "", text)
    lower = text.lower()
    if re.search(r"(?:我叫|我的名字是|姓名[:：=]?)", compact):
        return {"category": "identity", "tags": sorted(set(supplied_tags + ["identity"])), "slot_hint": slot_hint or "profile"}
    if re.search(r"(?:喜欢|偏好|习惯|以后|不喜欢|讨厌)", compact):
        return {"category": "preference", "tags": sorted(set(supplied_tags + ["preference"])), "slot_hint": slot_hint or "profile"}
    if any(marker in lower for marker in ("error", "exception", "failed", "timeout", "traceback")) or any(
        marker in compact for marker in ("失败", "报错", "超时", "异常")
    ):
        return {"category": "tool_failure", "tags": sorted(set(supplied_tags + ["failure"])), "slot_hint": slot_hint or "tool_state"}
    return {"category": "general", "tags": supplied_tags, "slot_hint": slot_hint or "recall_memory"}


def _matches_memory_filter(
    item: Item,
    categories: Optional[List[str]] = None,
    require_tags: Optional[List[str]] = None,
    max_age_hours: int = 0,
) -> bool:
    categories = [str(category) for category in (categories or []) if str(category)]
    if categories and str(getattr(item, "category", "general") or "general") not in categories:
        return False
    required = {str(tag) for tag in (require_tags or []) if str(tag)}
    item_tags = {str(tag) for tag in (getattr(item, "tags", []) or []) if str(tag)}
    if required and not required.issubset(item_tags):
        return False
    if max_age_hours and getattr(item, "created_at", None):
        created_at = getattr(item, "created_at", None)
        try:
            if hasattr(created_at, "timestamp"):
                age_seconds = time.time() - float(created_at.timestamp())
            else:
                age_seconds = time.time() - float(created_at)
            if age_seconds > max(0, int(max_age_hours)) * 3600:
                return False
        except Exception:
            return True
    return True


class Preference:
    """用户偏好管理。"""

    def __init__(self, user_id: str, inf: Infrastructure, *, persistent: bool = True):
        self.user_id = user_id
        self.inf = inf
        self.persistent = bool(persistent)
        self.preferences: Dict[str, str] = {}
        if self.persistent:
            self.load_from_storage()

    @property
    def data(self) -> Dict[str, str]:
        return self.preferences

    def load_from_storage(self):
        if not self.persistent:
            self.preferences = {}
            return
        self.preferences = self.inf.load_preferences(self.user_id)
        logger.info("✅ 加载用户 %s 的 %d 项偏好", self.user_id, len(self.preferences))

    def set(self, key: str, value: str):
        if not key or value is None:
            return
        self.preferences[key] = value
        if self.persistent:
            self.inf.save_preference(self.user_id, key, value)

    def save_batch(self, kvs: Dict[str, str]):
        for k, v in kvs.items():
            self.set(str(k), str(v))

    def get(self, key: str, default: str = "") -> str:
        return self.preferences.get(key, default)

    def get_all(self) -> Dict[str, str]:
        return self.preferences.copy()
