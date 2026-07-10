"""Neo4j-backed knowledge graph recall for product RAG."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional

logger = logging.getLogger(__name__)


REL_TYPES = {
    "RELATES_TO",
    "PART_OF",
    "CAUSES",
    "DESCRIBES",
    "MENTIONS",
    "WORKS_FOR",
    "LOCATED_IN",
}


@dataclass
class KGExtractResult:
    entities: List[str]
    relations: List[Dict[str, str]]


def _clean_json(raw: str) -> str:
    raw = (raw or "").strip()
    if raw.startswith("```json"):
        raw = raw[len("```json") :].strip()
    elif raw.startswith("```"):
        raw = raw[len("```") :].strip()
    if raw.endswith("```"):
        raw = raw[:-3].strip()
    return raw


def _rule_entities(text: str, limit: int = 12) -> List[str]:
    seen = set()
    entities: List[str] = []
    patterns = [
        r"[A-Za-z][A-Za-z0-9_.:/-]{2,}",
        r"[\u4e00-\u9fffA-Za-z0-9_-]{2,}(?:配置|参数|字段|方法|函数|类|服务|组件|命令|文件)",
    ]
    for pattern in patterns:
        for match in re.findall(pattern, text or ""):
            name = str(match).strip(".,;:!?()[]{}<>\"'")
            key = name.lower()
            if not name or key in seen:
                continue
            seen.add(key)
            entities.append(name)
            if len(entities) >= limit:
                return entities
    return entities


class KGExtractor:
    """Small JSON extractor with deterministic rule fallback."""

    def __init__(self, llm_fn: Optional[Callable[[str, str], str]] = None):
        self.llm_fn = llm_fn

    def extract(self, text: str) -> KGExtractResult:
        if not text:
            return KGExtractResult([], [])
        if self.llm_fn is not None:
            try:
                prompt = (
                    "从技术文档片段中抽取实体和实体关系，输出 JSON："
                    '{"entities":["实体"],"relations":[{"from":"A","to":"B","type":"RELATES_TO"}]}。'
                    "关系 type 只能使用 RELATES_TO, PART_OF, CAUSES, DESCRIBES, MENTIONS, WORKS_FOR, LOCATED_IN。"
                    "只输出 JSON。\n\n片段："
                    + text[:1800]
                )
                parsed = json.loads(_clean_json(self.llm_fn("", prompt)))
                entities = [str(item).strip() for item in parsed.get("entities", []) if str(item).strip()]
                relations = []
                for rel in parsed.get("relations", []) or []:
                    from_name = str(rel.get("from") or rel.get("from_name") or "").strip()
                    to_name = str(rel.get("to") or rel.get("to_name") or "").strip()
                    rel_type = str(rel.get("type") or rel.get("rel_type") or "RELATES_TO").strip().upper()
                    if from_name and to_name and rel_type in REL_TYPES:
                        relations.append({"from": from_name, "to": to_name, "type": rel_type})
                if entities or relations:
                    return KGExtractResult(entities[:16], relations[:24])
            except Exception as e:
                logger.debug("KG LLM extraction fallback: %s", e)
        entities = _rule_entities(text)
        relations = [
            {"from": entities[i], "to": entities[i + 1], "type": "MENTIONS"}
            for i in range(max(0, len(entities) - 1))
        ]
        return KGExtractResult(entities, relations)


class KGStore:
    """Document KG index and graph recall over Infrastructure's Neo4j driver."""

    def __init__(self, inf, cfg, llm_fn: Optional[Callable[[str, str], str]] = None):
        self.inf = inf
        self.cfg = cfg
        self.extractor = KGExtractor(llm_fn)

    def available(self) -> bool:
        return bool(getattr(self.inf, "neo4j_available", lambda: False)())

    def index_document(self, doc_hash: str, chunks: Iterable[dict]) -> None:
        if not self.available():
            return
        for chunk in chunks:
            content = str(chunk.get("content") or "")
            pg_id = int(chunk.get("pg_id") or chunk.get("id") or 0)
            row_doc_hash = str(chunk.get("doc_id") or doc_hash)
            if not content or pg_id <= 0:
                continue
            extracted = self.extractor.extract(content)
            if not extracted.entities:
                continue
            try:
                with self.inf.neo4j_session() as session:
                    session.run(
                        """MERGE (c:Chunk {pg_id: $pg_id})
                           SET c.doc_hash = $doc_hash,
                               c.chunk_idx = $chunk_idx,
                               c.title = $title,
                               c.external_chunk_id = $external_chunk_id""",
                        {
                            "pg_id": pg_id,
                            "doc_hash": row_doc_hash,
                            "chunk_idx": int(chunk.get("chunk_idx") or 0),
                            "title": str(chunk.get("title") or ""),
                            "external_chunk_id": str(chunk.get("external_chunk_id") or ""),
                        },
                    ).consume()
                    for name in extracted.entities:
                        session.run(
                            """MERGE (e:Entity {name: $name})
                               WITH e
                               MATCH (c:Chunk {pg_id: $pg_id})
                               MERGE (e)-[r:MENTIONED_IN]->(c)
                               SET r.doc_hash = $doc_hash,
                                   r.chunk_idx = $chunk_idx""",
                            {
                                "name": name,
                                "doc_hash": row_doc_hash,
                                "chunk_idx": int(chunk.get("chunk_idx") or 0),
                                "pg_id": pg_id,
                            },
                        ).consume()
                    for rel in extracted.relations:
                        rel_type = rel.get("type", "RELATES_TO")
                        if rel_type not in REL_TYPES:
                            rel_type = "RELATES_TO"
                        session.run(
                            f"""MERGE (a:Entity {{name: $from}})
                                MERGE (b:Entity {{name: $to}})
                                MERGE (a)-[r:{rel_type} {{doc_hash: $doc_hash}}]->(b)
                                SET r.chunk_id = $chunk_idx,
                                    r.pg_id = $pg_id""",
                            {
                                "from": rel["from"],
                                "to": rel["to"],
                                "doc_hash": row_doc_hash,
                                "chunk_idx": int(chunk.get("chunk_idx") or 0),
                                "pg_id": pg_id,
                            },
                        ).consume()
            except Exception as e:
                logger.warning("⚠️  Neo4j 文档建图失败: %s", e)
                return

    def search(self, query: str, top_k: int) -> List[dict]:
        if not self.available():
            return []
        # Query-time KG recall must stay inside the RAG latency budget.  Entity
        # extraction for documents can use the LLM, but search uses deterministic
        # extraction to avoid a slow auxiliary LLM call turning the KG route into
        # a timeout.
        names = _rule_entities(query, limit=6)
        if not names:
            return []
        hops = max(1, min(int(getattr(self.cfg, "neo4j_max_hops", 2) or 2), 3))
        limit = max(top_k * 3, top_k)
        weight = float(getattr(self.cfg, "kg_weight", 0.3) or 0.3)
        try:
            with self.inf.neo4j_session() as session:
                records = session.run(
                    """MATCH (e:Entity) WHERE e.name IN $names
                       MATCH (e)-[:MENTIONED_IN]->(c:Chunk)
                       WITH c.pg_id AS pg_id,
                            collect(DISTINCT e.name) AS seeds,
                            collect(DISTINCT e.name) AS neighbors
                       RETURN pg_id, seeds, neighbors
                       ORDER BY size(seeds) DESC
                       LIMIT $limit""",
                    {"names": names, "limit": int(limit)},
                )
                hits = self._records_to_hits(records, weight)
                if len(hits) < top_k and hops > 1:
                    records = session.run(
                        f"""MATCH (e:Entity) WHERE e.name IN $names
                        MATCH (e)-[*1..{hops}]-(n:Entity)
                        WITH e, n LIMIT $expand_limit
                        MATCH (n)-[:MENTIONED_IN]->(c:Chunk)
                        WITH c.pg_id AS pg_id,
                             collect(DISTINCT e.name) AS seeds,
                             collect(DISTINCT n.name) AS neighbors
                        RETURN pg_id, seeds, neighbors
                        ORDER BY size(seeds) DESC
                        LIMIT $limit""",
                        {"names": names, "limit": int(limit), "expand_limit": int(limit * 20)},
                    )
                    existing = {item["pg_id"] for item in hits}
                    for item in self._records_to_hits(records, weight):
                        if item["pg_id"] not in existing:
                            hits.append(item)
                            existing.add(item["pg_id"])
                        if len(hits) >= limit:
                            break
                return self.inf.hydrate_rag_results(hits, require_external_chunk_id=True)
        except Exception as e:
            logger.warning("⚠️  Neo4j 图检索失败: %s", e)
            return []

    def _records_to_hits(self, records, weight: float) -> List[dict]:
        hits = []
        seen = set()
        for idx, record in enumerate(records):
            pg_id = int(record.get("pg_id") or 0)
            if pg_id <= 0 or pg_id in seen:
                continue
            seen.add(pg_id)
            seeds = list(record.get("seeds") or [])
            hits.append({
                "pg_id": pg_id,
                "score": weight * (len(seeds) + 1.0 / (idx + 1)),
                "source": "kg",
                "kg_entities": seeds,
                "kg_neighbors": list(record.get("neighbors") or []),
            })
        return hits
