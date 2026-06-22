#!/usr/bin/env python3
"""Step 4: generate 50 LLM-assisted Golden Query candidates."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from benchmark_artifacts import assert_artifact_current
from benchmark_data import GoldenQuery, load_chunks, read_jsonl, write_jsonl
from config import load_config
from scripts.support.chat_model import (
    build_openai_client,
    choose_chat_model_name,
    resolve_chat_model_config,
)


PROMPT_VERSION = "golden-v1.0"
DEFAULT_BM25_CANDIDATES = 12
DEFAULT_DENSE_CANDIDATES = 12
DEFAULT_HARD_NEGATIVES = 4
DEFAULT_JUDGE_BATCH_SIZE = 6
QUERY_PLAN = {
    "factual": {"document": 10, "scenario": 10},
    "procedural": {"document": 8, "scenario": 7},
    "comparative": {"document": 5, "scenario": 5},
    "troubleshooting": {"document": 2, "scenario": 3},
}


def _chat_json(client, model: str, prompt: str, max_tokens: int = 1200) -> dict:
    for attempt in range(3):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2 + attempt * 0.1,
                max_tokens=max_tokens,
                response_format={"type": "json_object"},
            )
            return json.loads(response.choices[0].message.content)
        except (json.JSONDecodeError, TypeError, KeyError, AttributeError) as e:
            if attempt == 2:
                raise
            print(f"  ⚠ _chat_json retry {attempt+1}/3: {e}")


def _query_slots() -> List[dict]:
    slots = []
    for query_type, origins in QUERY_PLAN.items():
        for origin, count in origins.items():
            slots.extend({"query_type": query_type, "origin": origin} for _ in range(count))
    document = [slot for slot in slots if slot["origin"] == "document"]
    scenario = [slot for slot in slots if slot["origin"] == "scenario"]
    interleaved = []
    for index in range(max(len(document), len(scenario))):
        if index < len(document):
            interleaved.append(document[index])
        if index < len(scenario):
            interleaved.append(scenario[index])
    return interleaved


def _build_retrievers(config, chunks, chunks_path: Path, index_dir: Path, dense_model: str):
    from retrieval.bm25 import BM25Retriever

    mapping = {chunk["chunk_id"]: index for index, chunk in enumerate(chunks)}
    bm25_path = index_dir / "bm25.pkl"
    assert_artifact_current(bm25_path, chunks_path)
    bm25 = BM25Retriever.load(str(bm25_path), chunks, mapping)

    dense = None
    if dense_model:
        index_path = index_dir / f"{dense_model}.faiss"
        assert_artifact_current(index_path, chunks_path)
        cfg = config.embedding_models.get(dense_model)
        if cfg is None:
            raise SystemExit(f"Dense model {dense_model!r} is not enabled")
        if cfg.get("isolate_process", False):
            from retrieval.embedders import IsolatedEmbedder

            embedder = IsolatedEmbedder(dense_model, cfg)
        elif dense_model == "bge":
            from retrieval.embedders import BGEEmbedder

            embedder = BGEEmbedder(
                model_name=cfg.get("model_name", "BAAI/bge-m3"),
                device=cfg.get("device", "auto"),
                hf_mirror=cfg.get("hf_mirror", ""),
            )
        elif dense_model == "m3e":
            from retrieval.embedders import M3EEmbedder

            embedder = M3EEmbedder(
                model_name=cfg.get("model_name", "moka-ai/m3e-large")
            )
        else:
            raise SystemExit(f"Unsupported local dense model: {dense_model}")
        import faiss

        from retrieval.dense import DenseRetriever

        dense = DenseRetriever(
            faiss.read_index(str(index_path)), embedder, chunks, mapping
        )
    return bm25, dense


def _candidate_union(
    query: str,
    chunks: List[dict],
    bm25,
    dense,
    *,
    seed: int,
    source_chunk: dict = None,
    bm25_top_k: int = DEFAULT_BM25_CANDIDATES,
    dense_top_k: int = DEFAULT_DENSE_CANDIDATES,
    hard_negatives: int = DEFAULT_HARD_NEGATIVES,
) -> List[dict]:
    by_id: Dict[str, dict] = {}
    chunks_by_id = {chunk["chunk_id"]: chunk for chunk in chunks}
    for result in bm25.search(query, top_k=bm25_top_k):
        by_id[result["chunk_id"]] = chunks_by_id[result["chunk_id"]]
    if dense is not None:
        for result in dense.search(query, top_k=dense_top_k):
            by_id[result["chunk_id"]] = chunks_by_id[result["chunk_id"]]
    if source_chunk is not None:
        by_id[source_chunk["chunk_id"]] = source_chunk

    rng = random.Random(seed)
    remaining = [chunk for chunk in chunks if chunk["chunk_id"] not in by_id]
    for chunk in rng.sample(remaining, min(hard_negatives, len(remaining))):
        by_id[chunk["chunk_id"]] = chunk
    return list(by_id.values())


def _generate_document_query(client, model: str, chunk: dict, query_type: str) -> dict:
    prompt = f"""
你正在构建可复现的技术知识库检索评测集。
根据给定官方文档片段生成一个中文技术问题，类型为 {query_type}。
问题必须自然、具体，不能提到“本文”“片段”或来源文件，答案必须能由片段支持。
同时给出简洁参考答案。

标题：{chunk['title']}
领域：{chunk['domain']}
正文：
{chunk['text']}

只输出 JSON：{{"question":"...","reference_answer":"..."}}。
"""
    return _chat_json(client, model, prompt)


def _generate_scenario_query(
    client,
    model: str,
    domain: str,
    query_type: str,
    chunk: dict | None = None,
) -> dict:
    if chunk is None:
        prompt = f"""
生成一个程序员在真实开发中会搜索的中文技术问题。
领域限定为 {domain}，问题类型为 {query_type}。
问题必须具体、可由官方技术文档回答，不要附带答案，不要编造产品版本。
只输出 JSON：{{"question":"..."}}。
"""
        return _chat_json(client, model, prompt, max_tokens=300)

    prompt = f"""
你正在构建可复现的技术知识库检索评测集。
根据给定官方文档片段，生成一个程序员在真实开发/排障/选型时会搜索的中文技术问题。
问题类型为 {query_type}，领域为 {domain}。
要求：
1. 问题必须自然，像真实工程场景，不要提到“本文”“片段”或来源文件。
2. 问题必须能由给定片段直接或主要支持，不能引入片段外产品、库或版本。
3. 同时给出简洁参考答案，只使用片段中的信息。

标题：{chunk['title']}
正文：
{chunk['text']}

只输出 JSON：{{"question":"...","reference_answer":"..."}}。
"""
    return _chat_json(client, model, prompt, max_tokens=900)


def _parse_judge_scores(data: dict) -> Dict[str, int]:
    scores: Dict[str, int] = {}
    for item in data.get("scores", []):
        if not isinstance(item, dict):
            continue
        try:
            score = int(item.get("score", 0))
        except (TypeError, ValueError):
            continue
        if score not in (0, 1, 2):
            continue
        chunk_id = str(item.get("chunk_id") or "").strip()
        if chunk_id:
            scores[chunk_id] = score
    return scores


def _judge_candidates(
    client,
    model: str,
    query: str,
    candidates: List[dict],
    batch_size: int = DEFAULT_JUDGE_BATCH_SIZE,
) -> Dict[str, int]:
    labels: Dict[str, int] = {}
    for offset in range(0, len(candidates), batch_size):
        batch = candidates[offset : offset + batch_size]
        contexts = "\n\n".join(
            f"[{chunk['chunk_id']}]\n{chunk['text'][:700]}" for chunk in batch
        )
        prompt = f"""
判断候选技术文档片段对问题的相关性。
2=直接回答核心问题，1=提供部分必要信息，0=不相关。

问题：{query}

候选：
{contexts}

只输出 JSON，且必须覆盖全部 chunk_id：
{{"scores":[{{"chunk_id":"...","score":0}}]}}
"""
        data = _chat_json(client, model, prompt, max_tokens=1200)
        returned = _parse_judge_scores(data)
        for chunk in batch:
            labels[chunk["chunk_id"]] = returned.get(chunk["chunk_id"], 0)
    return labels


def _ground_answer(client, model: str, query: str, relevant: List[dict]) -> str:
    contexts = "\n\n".join(
        f"[{chunk['chunk_id']}] {chunk['text']}" for chunk in relevant[:5]
    )
    prompt = f"""
仅根据给定官方文档上下文回答技术问题。不要使用上下文之外的事实。
问题：{query}
上下文：
{contexts}
只输出 JSON：{{"reference_answer":"..."}}。
"""
    return str(_chat_json(client, model, prompt).get("reference_answer", "")).strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dense-model", default="bge")
    parser.add_argument("--chat-model", default=os.environ.get("RAG_BENCHMARK_CHAT_MODEL", ""))
    parser.add_argument("--allow-bm25-only", action="store_true")
    parser.add_argument("--bm25-candidates", type=int, default=DEFAULT_BM25_CANDIDATES)
    parser.add_argument("--dense-candidates", type=int, default=DEFAULT_DENSE_CANDIDATES)
    parser.add_argument("--hard-negatives", type=int, default=DEFAULT_HARD_NEGATIVES)
    parser.add_argument("--judge-batch-size", type=int, default=DEFAULT_JUDGE_BATCH_SIZE)
    parser.add_argument("--judge-document-candidates", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--output", default="data/golden_queries/queries.jsonl")
    args = parser.parse_args()

    config = load_config()
    root = Path(__file__).resolve().parent.parent
    chunks_path = root / "data/chunks/chunks.jsonl"
    index_dir = root / "data/indexes"
    chunks = load_chunks(chunks_path, formal=True)

    chat_model_name = choose_chat_model_name(config, args.chat_model)
    chat_cfg = resolve_chat_model_config(config.chat_models, chat_model_name)

    dense_model = args.dense_model
    if args.allow_bm25_only:
        dense_model = ""
    bm25, dense = _build_retrievers(
        config, chunks, chunks_path, index_dir, dense_model
    )

    model = chat_cfg.model
    client = build_openai_client(chat_cfg)
    print(f"Chat model: {chat_cfg.name} ({model}) @ {chat_cfg.api_base}")
    rng = random.Random(42)
    sampled = rng.sample(chunks, 25)
    scenario_sampled = rng.sample(chunks, 25)
    domains = sorted({chunk["domain"] for chunk in chunks})
    by_id = {chunk["chunk_id"]: chunk for chunk in chunks}
    output = root / args.output
    generated = []
    done_qids = set()
    if output.exists() and not args.no_resume:
        generated = read_jsonl(output)
        done_qids = {str(item.get("qid")) for item in generated}
        print(f"Resuming from {output}: {len(generated)} existing candidates")
    document_index = 0
    scenario_index = 0

    for index, slot in enumerate(_query_slots(), start=1):
        qid = f"q_{index:03d}"
        source_chunk = None
        domain = ""
        if slot["origin"] == "document":
            source_chunk = sampled[document_index]
            document_index += 1
        else:
            source_chunk = scenario_sampled[scenario_index]
            domain = source_chunk["domain"]
            scenario_index += 1
        if qid in done_qids:
            print(f"[{index:02d}/50] skip existing {qid}")
            continue

        # ── 生成问题 ────────────────────────────────────────────────
        if slot["origin"] == "document":
            proposal = _generate_document_query(
                client, model, source_chunk, slot["query_type"]
            )
        else:
            # scenario 不绑定文档，最多重试 3 次生成
            for attempt in range(3):
                proposal = _generate_scenario_query(
                    client, model, domain, slot["query_type"], source_chunk
                )
                if str(proposal.get("question") or "").strip():
                    break
                print(f"  ⚠ scenario empty, retry {attempt+1}/3")
            else:
                print(f"  ⚠ skipping slot {index}: scenario empty after 3 retries")
                continue

        question = str(proposal.get("question") or "").strip()
        if not question:
            print(f"  ⚠ skipping slot {index}: empty question")
            continue

        # ── 检索候选 + LLM 判断相关性 ──────────────────────────────
        if source_chunk is not None and not args.judge_document_candidates:
            candidates = [source_chunk]
            relevant = {source_chunk["chunk_id"]: 2}
        else:
            for judge_attempt in range(3):
                candidates = _candidate_union(
                    question, chunks, bm25, dense,
                    seed=1000 + index + judge_attempt,
                    source_chunk=source_chunk,
                    bm25_top_k=args.bm25_candidates,
                    dense_top_k=args.dense_candidates,
                    hard_negatives=args.hard_negatives,
                )
                labels = _judge_candidates(
                    client,
                    model,
                    question,
                    candidates,
                    batch_size=args.judge_batch_size,
                )
                if source_chunk is not None:
                    labels[source_chunk["chunk_id"]] = 2
                relevant = {c: s for c, s in labels.items() if s > 0}
                if relevant:
                    break
                if slot["origin"] == "document":
                    raise RuntimeError(
                        f"document query {index} has no relevant candidates"
                    )
                print(f"  ⚠ scenario no relevant chunks, retry {judge_attempt+1}/3")
            else:
                print(f"  ⚠ skipping slot {index}: no relevant chunks found after 3 retries")
                continue

        relevant_chunks = sorted(
            (by_id[chunk_id] for chunk_id in relevant),
            key=lambda chunk: (-relevant[chunk["chunk_id"]], chunk["chunk_id"]),
        )
        answer = _ground_answer(client, model, question, relevant_chunks)
        source_urls = sorted({chunk["source_url"] for chunk in relevant_chunks})
        ambiguous = 2 not in relevant.values() or len(relevant) > 8
        generated.append(
            GoldenQuery(
                qid=qid,
                query=question,
                relevant_chunks=relevant,
                reference_answer=answer,
                reference_sources=source_urls,
                query_type=slot["query_type"],
                source="llm_assisted",
                reviewed=False,
                metadata={
                    "query_origin": slot["origin"],
                    "source_chunk": source_chunk["chunk_id"] if source_chunk else "",
                    "labeler": "llm",
                    "judge_model": model,
                    "prompt_version": PROMPT_VERSION,
                    "generated_at": datetime.now(timezone.utc).isoformat(),
                    "candidate_sources": ["bm25", "hard_negative"]
                    + (["dense"] if dense is not None else []),
                    "candidate_count": len(candidates),
                    "llm_relevant_chunks": relevant,
                    "ambiguous": ambiguous,
                },
            ).to_dict()
        )
        write_jsonl(output, generated)
        print(f"[{index:02d}/50] {slot['origin']} {slot['query_type']}: {question}")

    write_jsonl(output, generated)
    print(f"Saved {len(generated)} unreviewed candidates to {output}")
    print("Query types:", dict(Counter(item["query_type"] for item in generated)))
    print("These are not release-ready until scripts/04_review_queries.py import succeeds.")


if __name__ == "__main__":
    main()
