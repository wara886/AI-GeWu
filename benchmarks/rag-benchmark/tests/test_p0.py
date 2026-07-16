import importlib.util
import csv
import json
import os
import pickle
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmark_data import (
    DataValidationError,
    DocumentRecord,
    load_documents,
    load_chunks,
    load_golden_queries,
    sha256_text,
    stable_doc_id,
    validate_query_references,
    write_jsonl,
)
from benchmark_artifacts import artifact_is_current, write_artifact_manifest
from corpus.pipeline import _matches, simhash64, simhash_similarity, validate_release
from generation.ragas_eval import build_ragas_dataset_payload
from retrieval.bm25_tokenizer import mixed_tokenize
from retrieval.chunker import chunk_all_documents
from retrieval.embedders import BGEEmbedder
from retrieval.eval.metrics import evaluate_doc_level_retrieval, mean_metrics
from retrieval.hybrid import HybridRetriever
from scripts.support.chat_model import resolve_chat_model_config


class _FakeRetriever:
    def __init__(self, name, results):
        self.name = name
        self.embedder_name = name
        self._results = results

    def search(self, query, top_k=10):
        return self._results[:top_k]


class _FakeBM25:
    def __init__(self, corpus):
        self.corpus = corpus

    def get_scores(self, query):
        return [float(len(set(query) & set(tokens))) for tokens in self.corpus]


class P0BenchmarkTests(unittest.TestCase):
    def _load_rerank_scan_script(self):
        script_path = Path(__file__).resolve().parents[1] / "scripts" / "09_rerank_fusion_scan.py"
        spec = importlib.util.spec_from_file_location("rerank_scan_script", script_path)
        module = importlib.util.module_from_spec(spec)
        self.assertIsNotNone(spec)
        self.assertIsNotNone(spec.loader)
        spec.loader.exec_module(module)
        return module

    def _load_learned_ranking_script(self):
        script_path = Path(__file__).resolve().parents[1] / "scripts" / "10_learned_ranking.py"
        spec = importlib.util.spec_from_file_location("learned_ranking_script", script_path)
        module = importlib.util.module_from_spec(spec)
        self.assertIsNotNone(spec)
        self.assertIsNotNone(spec.loader)
        spec.loader.exec_module(module)
        return module

    def _load_v220_prepare_script(self):
        script_path = Path(__file__).resolve().parents[1] / "scripts" / "12_prepare_v220.py"
        spec = importlib.util.spec_from_file_location("prepare_v220_script", script_path)
        module = importlib.util.module_from_spec(spec)
        self.assertIsNotNone(spec)
        self.assertIsNotNone(spec.loader)
        spec.loader.exec_module(module)
        return module

    def test_v220_policy_requires_double_review_of_all_queries(self):
        from benchmark_policy import get_policy

        policy = get_policy("v2.20")

        self.assertEqual(policy.query_count, 150)
        self.assertEqual(policy.min_reviewed, 150)
        self.assertEqual(policy.default_queries, "data/golden_queries/v2_20/queries.jsonl")

    def test_v220_preparation_freezes_source_and_is_idempotent(self):
        module = self._load_v220_prepare_script()
        rows = [
            {
                "qid": "q1", "query_type": "factual", "query": "Q?",
                "reference_answer": "A", "relevant_chunks": {"c1": 2},
                "reviewed": True,
                "metadata": {"benchmark_version": "v2", "human_reviewer": "old"},
            },
            {
                "qid": "q2", "query_type": "procedural", "query": "How?",
                "reference_answer": "B", "relevant_chunks": {"c2": 1},
                "reviewed": False, "metadata": {"benchmark_version": "v2"},
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "queries.jsonl"
            source.write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                encoding="utf-8",
            )
            output = root / "v2_20"

            first = module.prepare_v220(source, output)
            second = module.prepare_v220(source, output)
            working = [json.loads(line) for line in (output / "queries.jsonl").read_text().splitlines()]
            with (output / "double_review.csv").open(encoding="utf-8-sig", newline="") as handle:
                review_rows = list(csv.DictReader(handle))

            self.assertEqual(first, second)
            self.assertEqual((output / "source_queries_v2_19.jsonl").read_bytes(), source.read_bytes())
            self.assertEqual(first["source_sha256"], first["frozen_copy_sha256"])
            self.assertEqual(len(review_rows), 2)
            self.assertTrue(all(not row["reviewed"] for row in working))
            self.assertTrue(all(row["metadata"]["review_status"] == "pending_double_review" for row in working))

    def test_learned_ranking_split_is_deterministic_stratified_and_disjoint(self):
        module = self._load_learned_ranking_script()
        self.assertEqual(module.BENCHMARK_VERSION, "v2.20")
        self.assertEqual(
            module.get_policy(module.BENCHMARK_VERSION).default_queries,
            "data/golden_queries/v2_20/queries.jsonl",
        )
        queries = []
        for query_type in ("factual", "procedural"):
            for origin in ("document", "scenario"):
                for index in range(10):
                    queries.append({
                        "qid": f"{query_type}-{origin}-{index}",
                        "query_type": query_type,
                        "metadata": {"query_origin": origin},
                    })

        first = module.deterministic_split(queries)
        second = module.deterministic_split(reversed(queries))

        self.assertEqual(first, second)
        self.assertEqual(len(first), len(queries))
        self.assertEqual(list(first.values()).count("train"), 24)
        self.assertEqual(list(first.values()).count("validation"), 8)
        self.assertEqual(list(first.values()).count("final"), 8)
        for query_type in ("factual", "procedural"):
            for origin in ("document", "scenario"):
                values = [
                    first[query["qid"]]
                    for query in queries
                    if query["query_type"] == query_type
                    and query["metadata"]["query_origin"] == origin
                ]
                self.assertEqual(values.count("train"), 6)
                self.assertEqual(values.count("validation"), 2)
                self.assertEqual(values.count("final"), 2)

    def test_learned_ranking_validation_snapshot_excludes_final_partition(self):
        module = self._load_learned_ranking_script()
        queries = [
            {"qid": f"q{index}", "query_type": "factual", "metadata": {"query_origin": "document"}}
            for index in range(10)
        ]
        split = module.deterministic_split(queries)

        visible = {query["qid"] for query in queries if split[query["qid"]] != "final"}
        final = {query["qid"] for query in queries if split[query["qid"]] == "final"}

        self.assertEqual(len(visible), 8)
        self.assertEqual(len(final), 2)
        self.assertTrue(visible.isdisjoint(final))

    def test_query_balanced_training_weights_each_query_independently(self):
        module = self._load_learned_ranking_script()
        items = [
            {
                "qid": "train",
                "features": module.np.asarray([[1.0], [2.0], [3.0], [4.0]]),
                "targets": module.np.asarray([2.0, 1.0, 0.0, 0.0]),
            },
            {
                "qid": "final",
                "features": module.np.asarray([[999.0], [0.0]]),
                "targets": module.np.asarray([2.0, 0.0]),
            },
        ]

        features, targets, weights = module.query_balanced_training_data(
            items,
            {"train": "train", "final": "final"},
            positive_group_weight=4.0,
            binary_targets=False,
        )

        self.assertEqual(features.shape, (4, 1))
        self.assertEqual(targets.tolist(), [2.0, 1.0, 0.0, 0.0])
        self.assertEqual(weights.tolist(), [2.0, 2.0, 0.5, 0.5])

    def test_qrel_review_packet_flags_breadth_without_changing_labels(self):
        script_path = Path(__file__).resolve().parents[1] / "scripts" / "13_qrel_review_packet.py"
        spec = importlib.util.spec_from_file_location("qrel_review_packet", script_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        queries = [{
            "qid": "q1",
            "query": "question",
            "query_type": "factual",
            "reference_answer": "answer",
            "reviewed": False,
            "metadata": {"review_status": "pending_double_review"},
            "relevant_chunks": {f"c{i}": 2 for i in range(11)},
        }]
        chunks = {
            f"c{i}": {
                "chunk_id": f"c{i}", "doc_id": f"d{i}", "domain": f"domain-{i % 3}",
                "title": f"title {i}", "source_path": f"path/{i}", "text": f"evidence {i}",
            }
            for i in range(11)
        }

        packet = module.build_review_evidence(queries, chunks)
        summary = module.summarize_review_evidence(packet)

        self.assertEqual(packet[0]["relevant_count"], 11)
        self.assertIn("top10_capacity_limited", packet[0]["flags"])
        self.assertIn("broad_document_spread", packet[0]["flags"])
        self.assertIn("cross_domain_labels", packet[0]["flags"])
        self.assertEqual(summary["reviewed_count"], 0)
        self.assertEqual(summary["current_label_count"], 11)

    def test_learned_ranking_emits_distinct_diagnostic_classes(self):
        module = self._load_learned_ranking_script()
        rows = [
            {"qid": "miss", "hit@10": 0.0, "ndcg@10": 0.0, "relevant_count": 1, "recall@10": 0.0, "relevant_ranks": []},
            {"qid": "low", "hit@10": 1.0, "ndcg@10": 0.4, "relevant_count": 1, "recall@10": 1.0, "relevant_ranks": [3]},
            {
                "qid": "multi", "hit@10": 1.0, "ndcg@10": 0.9,
                "relevant_count": 2, "candidate_relevant_count": 2,
                "candidate_recall_ceiling@10": 1.0,
                "recall@10": 0.5, "relevant_ranks": [1, 11],
            },
            {"qid": "rank", "hit@10": 1.0, "ndcg@10": 0.9, "relevant_count": 1, "recall@10": 1.0, "relevant_ranks": [2]},
        ]

        diagnostics = module.classify_diagnostics(rows)

        self.assertEqual(
            set(diagnostics),
            {
                "miss", "candidate_coverage_gap", "top10_capacity_limited",
                "low_ndcg", "multi_evidence_missing", "ranking_error",
            },
        )
        self.assertEqual([row["qid"] for row in diagnostics["miss"]], ["miss"])
        self.assertEqual([row["qid"] for row in diagnostics["multi_evidence_missing"]], ["multi"])
        self.assertEqual({row["qid"] for row in diagnostics["ranking_error"]}, {"low", "rank"})

    def test_candidate_miss_is_not_confused_with_a_top10_ranking_miss(self):
        module = self._load_learned_ranking_script()
        rows = [
            {"qid": "absent", "hit@10": 0.0, "ndcg@10": 0.0, "relevant_count": 1, "recall@10": 0.0, "relevant_ranks": []},
            {"qid": "rank20", "hit@10": 0.0, "ndcg@10": 0.0, "relevant_count": 1, "recall@10": 0.0, "relevant_ranks": [20]},
        ]

        diagnostics = module.classify_diagnostics(rows)

        self.assertEqual([row["qid"] for row in diagnostics["miss"]], ["absent"])
        self.assertIn("rank20", {row["qid"] for row in diagnostics["ranking_error"]})

    def test_multi_evidence_diagnostic_respects_top10_and_candidate_ceiling(self):
        module = self._load_learned_ranking_script()
        rows = [
            {
                "qid": "capacity", "hit@10": 1.0, "ndcg@10": 1.0,
                "relevant_count": 19, "candidate_relevant_count": 19,
                "recall@10": 10 / 19, "candidate_recall_ceiling@10": 10 / 19,
                "relevant_ranks": list(range(1, 20)),
            },
            {
                "qid": "candidate-gap", "hit@10": 1.0, "ndcg@10": 1.0,
                "relevant_count": 8, "candidate_relevant_count": 1,
                "recall@10": 1 / 8, "candidate_recall_ceiling@10": 1 / 8,
                "relevant_ranks": [1],
            },
            {
                "qid": "ranking-gap", "hit@10": 1.0, "ndcg@10": 0.5,
                "relevant_count": 8, "candidate_relevant_count": 8,
                "recall@10": 3 / 8, "candidate_recall_ceiling@10": 1.0,
                "relevant_ranks": [1, 2, 3, 11, 12, 13, 14, 15],
            },
        ]

        diagnostics = module.classify_diagnostics(rows)

        self.assertEqual([row["qid"] for row in diagnostics["top10_capacity_limited"]], ["capacity"])
        self.assertEqual([row["qid"] for row in diagnostics["candidate_coverage_gap"]], ["candidate-gap"])
        self.assertEqual([row["qid"] for row in diagnostics["multi_evidence_missing"]], ["ranking-gap"])

        summary = module.summarize_candidate_ceiling([
            {
                "candidate_recall": 0.5,
                "candidate_recall_ceiling@10": 0.5,
                "candidate_oracle_ndcg@10": 0.8,
                "ndcg@10": 0.4,
            },
            {
                "candidate_recall": 1.0,
                "candidate_recall_ceiling@10": 1.0,
                "candidate_oracle_ndcg@10": 1.0,
                "ndcg@10": 0.9,
            },
        ])
        self.assertAlmostEqual(summary["candidate_recall"], 0.75)
        self.assertAlmostEqual(summary["candidate_oracle_ndcg@10"], 0.9)
        self.assertAlmostEqual(summary["observed_ndcg@10"], 0.65)
        self.assertAlmostEqual(summary["ranking_efficiency"], 0.65 / 0.9)

    def test_listwise_reranker_pool_parser_and_fallback_are_deterministic(self):
        from retrieval.llm_listwise import apply_ranking, build_candidate_pool, build_prompt, parse_ranking

        candidates = [
            {"chunk_id": "a", "rerank_score": 3.0, "pre_score": 0.1, "metadata_score": 0.0, "text": "alpha"},
            {"chunk_id": "b", "rerank_score": 1.0, "pre_score": 0.9, "metadata_score": 0.0, "text": "beta"},
            {"chunk_id": "c", "rerank_score": 0.0, "pre_score": 0.0, "metadata_score": 2.0, "text": "gamma"},
        ]
        pool = build_candidate_pool(candidates, limit=10)
        _prompt, aliases = build_prompt("query", pool)
        ranking = parse_ranking('```json\n{"ranking":["c003","c001","bad","c003"]}\n```', aliases)
        ordered = apply_ranking(ranking, aliases, candidates)

        self.assertEqual([row["chunk_id"] for row in pool], ["a", "b", "c"])
        self.assertEqual(ranking, ["c003", "c001"])
        self.assertEqual([row["chunk_id"] for row in ordered], ["c", "a", "b"])

    def test_listwise_cache_key_changes_when_rank_signals_change(self):
        from retrieval.llm_listwise import CachedListwiseReranker, build_candidate_pool, build_prompt

        left = [
            {"chunk_id": "a", "text": "same-a", "rerank_score": 2.0, "variant_score": 2.0},
            {"chunk_id": "b", "text": "same-b", "rerank_score": 1.0, "variant_score": 0.0},
        ]
        right = [
            {"chunk_id": "a", "text": "same-a", "rerank_score": 2.0, "variant_score": 0.0},
            {"chunk_id": "b", "text": "same-b", "rerank_score": 1.0, "variant_score": 2.0},
        ]
        reranker = CachedListwiseReranker(object(), "model", "/tmp/nonexistent-listwise-cache.jsonl")
        left_pool = build_candidate_pool(left)
        right_pool = build_candidate_pool(right)
        left_prompt, _ = build_prompt("query", left_pool)
        right_prompt, _ = build_prompt("query", right_pool)

        self.assertNotEqual(left_prompt, right_prompt)
        self.assertNotEqual(
            reranker._key("query", left_pool, left_prompt),
            reranker._key("query", right_pool, right_prompt),
        )

    def test_benchmark_reranker_contract_matches_product_model(self):
        from config import load_config
        from retrieval.reranker import RerankScoreCache

        config = load_config()
        self.assertEqual(config.reranker_model_id, "BAAI/bge-reranker-v2-m3")
        self.assertEqual(config.reranker_max_length, 512)
        self.assertEqual(config.rrf_constant_k, 10)
        self.assertEqual(config.rrf_dense_weight, 1.0)
        self.assertEqual(config.rrf_bm25_weight, 0.3)
        self.assertEqual(config.rrf_fetch_multiplier, 5)

        with tempfile.TemporaryDirectory() as tmp:
            cache = RerankScoreCache(Path(tmp) / "scores.jsonl")
            cache.put("query", "chunk", config.reranker_model_id, config.reranker_max_length, 1.0)

            self.assertEqual(
                cache.get("query", "chunk", config.reranker_model_id, config.reranker_max_length),
                1.0,
            )
            self.assertIsNone(cache.get("query", "chunk", "BAAI/bge-reranker-base", 512))

    def test_rerank_scan_limits_expanded_pool_to_product_candidate_contract(self):
        module = self._load_rerank_scan_script()
        rows = [{"chunk_id": f"c{index}"} for index in range(200)]

        limited = module._limit_rerank_candidates(rows, rerank_top_n=50)

        self.assertEqual(len(limited), 50)
        self.assertEqual(limited[0]["chunk_id"], "c0")
        self.assertEqual(limited[-1]["chunk_id"], "c49")

    def test_formal_rerank_evaluation_rejects_incomplete_score_coverage(self):
        from retrieval.reranker import require_complete_rerank_scores, rerank_score_coverage

        rows = [
            {"chunk_id": "scored", "rerank_score": 1.0},
            {"chunk_id": "missing", "rerank_score": -1000.0},
        ]
        coverage = rerank_score_coverage(rows)

        self.assertEqual(coverage, {"total": 2, "scored": 1, "missing": 1, "coverage": 0.5})
        with self.assertRaisesRegex(ValueError, "coverage is 1/2"):
            require_complete_rerank_scores(rows, context="test candidates")

    def test_listwise_pool_preserves_neighbors_from_semantic_anchors(self):
        from retrieval.llm_listwise import build_candidate_pool

        candidates = [
            {"chunk_id": "doc_000300", "rerank_score": 3.0, "pre_score": 1.0, "candidate_source": "retrieved"},
            {"chunk_id": "doc_000150", "rerank_score": -1000.0, "pre_score": 1.0, "candidate_source": "doc_window", "candidate_source_chunk_id": "doc_000300"},
            {"chunk_id": "doc_000450", "rerank_score": -1000.0, "pre_score": 1.0, "candidate_source": "doc_window", "candidate_source_chunk_id": "doc_000300"},
        ]

        pool = build_candidate_pool(candidates, limit=10)

        self.assertEqual([row["chunk_id"] for row in pool], ["doc_000300", "doc_000150", "doc_000450"])

    def test_logical_source_group_joins_fragments_from_the_same_source_file(self):
        module = self._load_rerank_scan_script()
        shared = {
            "repo_url": "https://github.com/example/docs.git",
            "source_path": "docs/guide.md",
        }

        left = module._group_key({**shared, "doc_id": "fragment-a"}, "source")
        right = module._group_key({**shared, "doc_id": "fragment-b"}, "source")
        other = module._group_key({**shared, "source_path": "docs/other.md"}, "source")

        self.assertEqual(left, right)
        self.assertNotEqual(left, other)

    def _formal_document(self):
        text = "A" * 600
        return {
            "doc_id": stable_doc_id(
                "https://github.com/example/docs.git",
                "a" * 40,
                "docs/guide.md",
            ),
            "title": "Guide",
            "text": text,
            "source": "example",
            "source_url": "https://github.com/example/docs/blob/" + "a" * 40 + "/docs/guide.md",
            "repo_url": "https://github.com/example/docs.git",
            "source_path": "docs/guide.md",
            "commit_sha": "a" * 40,
            "license_spdx": "Apache-2.0",
            "language": "en",
            "domain": "test",
            "content_sha256": sha256_text(text),
            "collected_at": "2026-06-15T00:00:00+00:00",
            "corpus_type": "official",
        }

    def _write_formal_release_fixture(self, root, *, query_version="v1", query_count=None, reviewed_count=None):
        documents_path = os.path.join(root, "data/corpus/documents.jsonl")
        chunks_path = os.path.join(root, "data/chunks/chunks.jsonl")
        queries_path = (
            os.path.join(root, "data/golden_queries/v2/queries.jsonl")
            if query_version == "v2"
            else os.path.join(root, "data/golden_queries/queries.jsonl")
        )
        documents = []
        chunks = []
        for index in range(1500):
            text = f"Official technical document {index} " + ("A" * 80)
            source_path = f"docs/guide-{index}.md"
            doc_id = stable_doc_id(
                "https://github.com/example/docs.git",
                "a" * 40,
                source_path,
            )
            document = {
                "doc_id": doc_id,
                "title": f"Guide {index}",
                "text": text,
                "source": "example",
                "source_url": "https://github.com/example/docs/blob/"
                + "a" * 40 + f"/{source_path}",
                "repo_url": "https://github.com/example/docs.git",
                "source_path": source_path,
                "commit_sha": "a" * 40,
                "license_spdx": "Apache-2.0",
                "language": "en",
                "domain": "test",
                "content_sha256": sha256_text(text),
                "collected_at": "2026-06-15T00:00:00+00:00",
                "corpus_type": "official",
            }
            documents.append(document)
            for chunk_index in range(8):
                chunk = dict(document)
                chunk.update({
                    "chunk_id": f"{doc_id}_chunk_{chunk_index:03d}",
                    "doc_id": doc_id,
                    "text": f"{text} chunk {chunk_index}",
                    "metadata": {"chunk_index": chunk_index, "chunk_start": chunk_index * 150},
                })
                chunks.append(chunk)

        if query_version == "v2":
            plan = {
                "factual": {"document": 20, "scenario": 20},
                "procedural": {"document": 22, "scenario": 23},
                "comparative": {"document": 15, "scenario": 15},
                "troubleshooting": {"document": 18, "scenario": 17},
            }
            prefix = "qv2_"
            expected_count = 150
            min_reviewed = 30
            relevant_per_query = 2
            prompt_version = "golden-v2.0"
        else:
            plan = {
                "factual": {"document": 10, "scenario": 10},
                "procedural": {"document": 8, "scenario": 7},
                "comparative": {"document": 5, "scenario": 5},
                "troubleshooting": {"document": 2, "scenario": 3},
            }
            prefix = "q_"
            expected_count = 50
            min_reviewed = 10
            relevant_per_query = 1
            prompt_version = "golden-v1.0"

        target_count = expected_count if query_count is None else query_count
        target_reviewed = min_reviewed if reviewed_count is None else reviewed_count
        slots = []
        for query_type, origins in plan.items():
            for origin, count in origins.items():
                slots.extend((query_type, origin) for _ in range(count))
        slots = slots[:target_count]
        queries = []
        for index, (query_type, origin) in enumerate(slots, start=1):
            base = (index - 1) * 8
            relevant = {
                chunks[base]["chunk_id"]: 2,
            }
            if relevant_per_query == 2:
                relevant[chunks[base + 1]["chunk_id"]] = 1
            source_urls = sorted({chunks[base]["source_url"], chunks[base + 1]["source_url"]})
            reviewed = index <= target_reviewed
            queries.append({
                "qid": f"{prefix}{index:03d}",
                "query": f"How does feature {index} work?",
                "relevant_chunks": relevant,
                "reference_answer": f"Feature {index} is described in the official docs.",
                "reference_sources": source_urls,
                "query_type": query_type,
                "source": "llm_assisted",
                "reviewed": reviewed,
                "metadata": {
                    "query_origin": origin,
                    "source_chunk": chunks[base]["chunk_id"],
                    "labeler": "llm",
                    "judge_model": "mimo-v2.5",
                    "prompt_version": prompt_version,
                    "generated_at": "2026-06-23T00:00:00+00:00",
                    "human_label_agreement": 1.0 if reviewed else None,
                },
            })

        write_jsonl(documents_path, documents)
        write_jsonl(chunks_path, chunks)
        write_jsonl(queries_path, queries)
        return queries_path

    def test_legacy_records_normalize_to_canonical_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            chunks_path = os.path.join(tmp, "chunks.jsonl")
            queries_path = os.path.join(tmp, "queries.jsonl")
            write_jsonl(
                chunks_path,
                [{
                    "chunk_id": "c1",
                    "document_id": "d1",
                    "content": "Kafka partition ordering",
                    "metadata": {"source": "synthetic"},
                }],
            )
            write_jsonl(
                queries_path,
                [{
                    "query_id": "q1",
                    "query": "How is Kafka ordering preserved?",
                    "expected_chunk_ids": ["c1"],
                }],
            )
            chunks = load_chunks(chunks_path)
            queries = load_golden_queries(queries_path)
            validate_query_references(chunks, queries)

        self.assertEqual(chunks[0]["doc_id"], "d1")
        self.assertEqual(chunks[0]["text"], "Kafka partition ordering")
        self.assertEqual(queries[0]["qid"], "q1")
        self.assertEqual(queries[0]["relevant_chunks"], {"c1": 1})

    def test_unknown_golden_reference_is_rejected(self):
        with self.assertRaises(DataValidationError):
            validate_query_references(
                [{"chunk_id": "c1"}],
                [{"qid": "q1", "relevant_chunks": {"missing": 2}}],
            )

    def test_formal_document_requires_valid_provenance_and_hash(self):
        document = self._formal_document()
        parsed = DocumentRecord.from_dict(document, formal=True)
        self.assertEqual(parsed.doc_id, document["doc_id"])
        document["source"] = "synthetic"
        with self.assertRaises(DataValidationError):
            DocumentRecord.from_dict(document, formal=True)

    def test_chunk_inherits_formal_provenance(self):
        document = self._formal_document()
        chunks = chunk_all_documents([document], chunk_size=200, chunk_overlap=50)
        self.assertGreater(len(chunks), 1)
        self.assertEqual(chunks[0]["commit_sha"], "a" * 40)
        self.assertEqual(chunks[0]["license_spdx"], "Apache-2.0")
        self.assertEqual(chunks[0]["content_sha256"], document["content_sha256"])

    def test_heading_parent_sections_annotate_child_chunks(self):
        from retrieval.chunker import chunk_text_with_parent_sections

        document = {
            **self._formal_document(),
            "title": "Docker Guide",
        }
        text = (
            "# Organizations\n"
            "Invite members via CSV file. " * 8
            + "\n\n## CSV import\n"
            + "Upload a CSV containing email addresses and roles. " * 8
        )

        chunks = chunk_text_with_parent_sections(
            text,
            document["doc_id"],
            chunk_size=90,
            chunk_overlap=10,
            parent_chunk_size=500,
            parent_chunk_overlap=50,
            source=document["source"],
            document=document,
        )

        self.assertGreater(len(chunks), 1)
        csv_chunks = [
            chunk for chunk in chunks
            if "CSV import" in chunk.get("section_title_path", [])
        ]
        self.assertTrue(csv_chunks)
        first = csv_chunks[0]
        self.assertIn("parent_content", first)
        self.assertIn("Upload a CSV", first["parent_content"])
        self.assertEqual(first["section_heading"], "CSV import")
        self.assertIn("section_title_path", first["metadata"])
        self.assertIn("parent_content", first["metadata"])

    def test_frozen_flat_chunks_gain_parent_context_without_id_or_text_changes(self):
        from retrieval.chunker import enrich_flat_chunks_with_parent_sections

        document = {**self._formal_document(), "title": "Guide"}
        document["text"] = "# Intro\n" + ("alpha " * 80) + "\n## Install\n" + ("beta " * 80)
        flat = chunk_all_documents([document], chunk_size=120, chunk_overlap=20)
        before = [(chunk["chunk_id"], chunk["text"]) for chunk in flat]

        enriched = enrich_flat_chunks_with_parent_sections(
            flat, [document], parent_chunk_size=400, parent_chunk_overlap=40,
        )

        self.assertEqual([(chunk["chunk_id"], chunk["text"]) for chunk in enriched], before)
        self.assertTrue(all(chunk.get("parent_content") for chunk in enriched))
        self.assertTrue(any(chunk.get("section_heading") == "Install" for chunk in enriched))
        self.assertTrue(all("parent_chunk_idx" in chunk["metadata"] for chunk in enriched))

    def test_chunk_record_preserves_parent_section_fields(self):
        from benchmark_data import ChunkRecord

        base = self._formal_document()
        record = {
            **base,
            "chunk_id": f"{base['doc_id']}_000000",
            "doc_id": base["doc_id"],
            "text": "child",
            "parent_content": "parent section",
            "parent_chunk_idx": 3,
            "section_title_path": ["Guide", "Install"],
            "section_heading": "Install",
            "metadata": {
                "chunk_start": 0,
                "chunk_end": 5,
                "section_title_path": ["Guide", "Install"],
            },
        }

        parsed = ChunkRecord.from_dict(record, formal=True).to_dict()

        self.assertEqual(parsed["parent_content"], "parent section")
        self.assertEqual(parsed["parent_chunk_idx"], 3)
        self.assertEqual(parsed["section_title_path"], ["Guide", "Install"])
        self.assertEqual(parsed["section_heading"], "Install")

    def test_repository_glob_matches_direct_and_nested_files(self):
        patterns = ["Doc/tutorial/**/*.rst"]
        self.assertTrue(_matches("Doc/tutorial/classes.rst", patterns))
        self.assertTrue(_matches("Doc/tutorial/deep/topic.rst", patterns))

    def test_simhash_detects_near_duplicates(self):
        left = simhash64("hybrid retrieval combines dense and bm25 with rrf")
        right = simhash64("hybrid retrieval combines dense and bm25 with rrf fusion")
        self.assertGreaterEqual(simhash_similarity(left, right), 0.90)

    def test_artifact_manifest_rejects_stale_chunks(self):
        with tempfile.TemporaryDirectory() as tmp:
            artifact = os.path.join(tmp, "index.bin")
            chunks = os.path.join(tmp, "chunks.jsonl")
            with open(artifact, "wb") as handle:
                handle.write(b"index")
            write_jsonl(chunks, [{"chunk_id": "c1"}])
            write_artifact_manifest(
                artifact, chunks, artifact_type="test"
            )
            self.assertTrue(artifact_is_current(artifact, chunks))
            write_jsonl(chunks, [{"chunk_id": "c2"}])
            self.assertFalse(artifact_is_current(artifact, chunks))

    def test_rrf_uses_one_based_rank(self):
        dense = _FakeRetriever(
            "dense",
            [{"chunk_id": "c1", "doc_id": "d1", "text": "a", "score": 0.9}],
        )
        bm25 = _FakeRetriever(
            "bm25",
            [{"chunk_id": "c1", "doc_id": "d1", "text": "a", "score": 3.0}],
        )
        result = HybridRetriever(dense, bm25, rrf_constant_k=60).search("q", 1)[0]
        self.assertAlmostEqual(result["rrf_score"], 2 / 61)
        self.assertEqual(result["rank"], 1)
        self.assertEqual(result["score"], result["rrf_score"])

    def test_weighted_rrf_can_downweight_bm25(self):
        dense = _FakeRetriever(
            "dense",
            [{"chunk_id": "dense_only", "doc_id": "d1", "text": "a", "score": 0.9}],
        )
        bm25 = _FakeRetriever(
            "bm25",
            [{"chunk_id": "bm25_only", "doc_id": "d2", "text": "b", "score": 3.0}],
        )

        results = HybridRetriever(
            dense,
            bm25,
            rrf_constant_k=60,
            dense_weight=1.0,
            bm25_weight=0.0,
        ).search("q", 2)

        self.assertEqual([r["chunk_id"] for r in results], ["dense_only", "bm25_only"])
        self.assertAlmostEqual(results[0]["rrf_score"], 1 / 61)
        self.assertAlmostEqual(results[1]["rrf_score"], 0.0)

    def test_mock_reranker_reorders_candidates_by_cross_encoder_score(self):
        from retrieval.reranker import rerank_results

        class FakeReranker:
            name = "fake-reranker"

            def score(self, query, pairs):
                return [0.2 if item["chunk_id"] == "low" else 0.9 for item in pairs]

        results = [
            {"chunk_id": "low", "doc_id": "d1", "text": "weak", "score": 10.0, "rank": 1},
            {"chunk_id": "high", "doc_id": "d2", "text": "strong", "score": 1.0, "rank": 2},
        ]

        reranked = rerank_results("query", results, FakeReranker(), top_k=2)

        self.assertEqual([item["chunk_id"] for item in reranked], ["high", "low"])
        self.assertEqual([item["rank"] for item in reranked], [1, 2])
        self.assertEqual(reranked[0]["scores"]["reranker"], 0.9)
        self.assertEqual(reranked[0]["scores"]["pre_rerank"], 1.0)

    def test_reranker_can_blend_candidate_score_for_final_rank(self):
        from retrieval.reranker import rerank_results

        class FakeReranker:
            name = "fake-reranker"

            def score(self, query, pairs):
                scores = {
                    "candidate_supported": 0.89,
                    "reranker_only": 0.9,
                    "neutral": 0.0,
                }
                return [scores[item["chunk_id"]] for item in pairs]

        results = [
            {
                "chunk_id": "candidate_supported",
                "doc_id": "d1",
                "text": "strong candidate",
                "score": 10.0,
                "rank": 1,
            },
            {
                "chunk_id": "reranker_only",
                "doc_id": "d2",
                "text": "reranker favorite",
                "score": 1.0,
                "rank": 2,
            },
            {
                "chunk_id": "neutral",
                "doc_id": "d3",
                "text": "neutral",
                "score": 1.0,
                "rank": 3,
            },
        ]

        reranked = rerank_results(
            "query",
            results,
            FakeReranker(),
            top_k=2,
            final_score_mode="rerank_candidate_z",
            candidate_score_weight=0.4,
        )

        self.assertEqual([item["chunk_id"] for item in reranked], ["candidate_supported", "reranker_only"])
        self.assertEqual(reranked[0]["final_score_mode"], "rerank_candidate_z")
        self.assertIn("pre_rerank_z", reranked[0]["scores"])

    def test_reranker_can_blend_group_aggregate_for_final_rank(self):
        from retrieval.reranker import rerank_results

        class FakeReranker:
            name = "fake-reranker"

            def score(self, query, pairs):
                scores = {
                    "doc_a_1": 0.8,
                    "doc_a_2": 0.79,
                    "doc_b_1": 0.9,
                    "neutral": 0.0,
                }
                return [scores[item["chunk_id"]] for item in pairs]

        results = [
            {"chunk_id": "doc_b_1", "doc_id": "doc_b", "text": "single hit", "score": 1.0, "rank": 1},
            {"chunk_id": "doc_a_1", "doc_id": "doc_a", "text": "first support", "score": 1.0, "rank": 2},
            {"chunk_id": "doc_a_2", "doc_id": "doc_a", "text": "second support", "score": 1.0, "rank": 3},
            {"chunk_id": "neutral", "doc_id": "doc_c", "text": "neutral", "score": 1.0, "rank": 4},
        ]

        reranked = rerank_results(
            "query",
            results,
            FakeReranker(),
            top_k=2,
            final_score_mode="rerank_candidate_group_z",
            candidate_score_weight=0.2,
            group_score_mode="doc",
            group_score_weight=2.0,
            group_score_top_n=2,
        )

        self.assertEqual(reranked[0]["chunk_id"], "doc_a_1")
        self.assertEqual(reranked[0]["final_score_mode"], "rerank_candidate_group_z")
        self.assertGreater(reranked[0]["scores"]["group"], 0.0)

    def test_reranker_can_blend_metadata_score_for_final_rank(self):
        from retrieval.reranker import rerank_results

        class FakeReranker:
            name = "fake-reranker"

            def score(self, query, pairs):
                scores = {
                    "metadata_supported": 0.7,
                    "reranker_only": 0.9,
                    "neutral": 0.0,
                }
                return [scores[item["chunk_id"]] for item in pairs]

        results = [
            {
                "chunk_id": "metadata_supported",
                "doc_id": "doc_a",
                "text": "metadata hit",
                "score": 1.0,
                "metadata_score": 20.0,
                "rank": 1,
            },
            {
                "chunk_id": "reranker_only",
                "doc_id": "doc_b",
                "text": "reranker favorite",
                "score": 1.0,
                "metadata_score": 0.0,
                "rank": 2,
            },
            {
                "chunk_id": "neutral",
                "doc_id": "doc_c",
                "text": "neutral",
                "score": 1.0,
                "metadata_score": 0.0,
                "rank": 3,
            },
        ]

        reranked = rerank_results(
            "query",
            results,
            FakeReranker(),
            top_k=2,
            final_score_mode="rerank_candidate_group_z",
            metadata_score_weight=1.0,
        )

        self.assertEqual(reranked[0]["chunk_id"], "metadata_supported")
        self.assertEqual(reranked[0]["metadata_score_weight"], 1.0)
        self.assertIn("metadata_z", reranked[0]["scores"])

    def test_reranker_score_cache_hit_avoids_underlying_scorer(self):
        from retrieval.reranker import RerankRetriever

        class CountingReranker:
            name = "counting"
            model_name = "fake/model"
            max_length = 128

            def __init__(self):
                self.calls = 0

            def score(self, query, pairs):
                self.calls += 1
                return [0.7 if item["chunk_id"] == "c1" else 0.2 for item in pairs]

        candidates = [
            {"chunk_id": "c1", "doc_id": "d1", "text": "one", "score": 1.0},
            {"chunk_id": "c2", "doc_id": "d2", "text": "two", "score": 0.5},
        ]

        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "scores.jsonl"
            first_reranker = CountingReranker()
            first = RerankRetriever(
                _FakeRetriever("base", candidates),
                first_reranker,
                candidate_top_k=2,
                score_cache_path=cache,
            )
            first.search("query", top_k=2)

            second_reranker = CountingReranker()
            second = RerankRetriever(
                _FakeRetriever("base", candidates),
                second_reranker,
                candidate_top_k=2,
                score_cache_path=cache,
            )
            second_results = second.search("query", top_k=2)

        self.assertEqual(first_reranker.calls, 1)
        self.assertEqual(second_reranker.calls, 0)
        self.assertEqual([item["chunk_id"] for item in second_results], ["c1", "c2"])

    def test_mixed_tokenizer_preserves_technical_terms_and_removes_noise(self):
        tokens = mixed_tokenize(
            "在 Python 中使用 unittest.mock.patch 配置 TaskAssignor、archive_command 和 ServiceAccount。"
        )

        self.assertIn("python", tokens)
        self.assertIn("unittest.mock.patch", tokens)
        self.assertIn("taskassignor", tokens)
        self.assertIn("archive_command", tokens)
        self.assertIn("serviceaccount", tokens)
        self.assertNotIn("在", tokens)
        self.assertNotIn("中", tokens)
        self.assertNotIn("。", tokens)

    def test_metric_aggregation_ignores_query_ids(self):
        aggregate = mean_metrics([
            {"qid": "q1", "mrr": 1.0},
            {"qid": "q2", "mrr": 0.5},
        ])
        self.assertEqual(aggregate, {"mrr": 0.75})

    def test_doc_level_metric_counts_same_document(self):
        metrics = evaluate_doc_level_retrieval(
            results=[
                {"chunk_id": "neighbor", "doc_id": "doc_a"},
                {"chunk_id": "other", "doc_id": "doc_b"},
            ],
            relevant_doc_ids={"doc_a"},
            recall_ks=[1, 10],
            hit_rate_ks=[1, 10],
        )

        self.assertEqual(metrics["doc_recall@1"], 1.0)
        self.assertEqual(metrics["doc_hit_rate@1"], 1.0)

    def test_bge_embedder_name_reflects_configured_model(self):
        self.assertEqual(BGEEmbedder().name, "bge-m3")

        embedder = BGEEmbedder(model_name="BAAI/bge-m3")

        self.assertEqual(embedder.name, "bge-m3")

    def test_bm25_index_round_trip_and_stale_rebuild(self):
        fake_jieba = types.ModuleType("jieba")
        fake_jieba.cut = lambda text: text.split()

        fake_rank_bm25 = types.ModuleType("rank_bm25")
        fake_rank_bm25.BM25Okapi = _FakeBM25

        with patch.dict(
            sys.modules,
            {"jieba": fake_jieba, "rank_bm25": fake_rank_bm25},
        ):
            sys.modules.pop("retrieval.bm25", None)
            from retrieval.bm25 import BM25Retriever

            initial = [
                {"chunk_id": "c1", "doc_id": "d1", "text": "Kafka partition", "source": "test"},
            ]
            replacement = [
                {"chunk_id": "c2", "doc_id": "d2", "text": "Redis cache", "source": "test"},
            ]
            with tempfile.TemporaryDirectory() as tmp:
                path = os.path.join(tmp, "bm25.pkl")
                BM25Retriever(initial, {"c1": 0}).save(path)
                loaded = BM25Retriever.load(path, replacement, {"c2": 0})
                self.assertEqual(loaded.search("Redis", 1)[0]["chunk_id"], "c2")
                with open(path, "rb") as handle:
                    payload = pickle.load(handle)
                self.assertEqual(payload["chunks"][0]["chunk_id"], "c2")

    def test_release_validation_accepts_1500_document_formal_corpus(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = os.path.join(tmp, "project")
            documents_path = os.path.join(root, "data/corpus/documents.jsonl")
            chunks_path = os.path.join(root, "data/chunks/chunks.jsonl")
            documents = []
            chunks = []
            for index in range(1500):
                text = f"Official technical document {index} " + ("A" * 80)
                source_path = f"docs/guide-{index}.md"
                doc_id = stable_doc_id(
                    "https://github.com/example/docs.git",
                    "a" * 40,
                    source_path,
                )
                document = {
                    "doc_id": doc_id,
                    "title": f"Guide {index}",
                    "text": text,
                    "source": "example",
                    "source_url": "https://github.com/example/docs/blob/"
                    + "a" * 40 + f"/{source_path}",
                    "repo_url": "https://github.com/example/docs.git",
                    "source_path": source_path,
                    "commit_sha": "a" * 40,
                    "license_spdx": "Apache-2.0",
                    "language": "en",
                    "domain": "test",
                    "content_sha256": sha256_text(text),
                    "collected_at": "2026-06-15T00:00:00+00:00",
                    "corpus_type": "official",
                }
                documents.append(document)
                for chunk_index in range(8):
                    chunk = dict(document)
                    chunk.update({
                        "chunk_id": f"{doc_id}_chunk_{chunk_index:03d}",
                        "doc_id": doc_id,
                        "text": f"{text} chunk {chunk_index}",
                        "metadata": {"chunk_index": chunk_index},
                    })
                    chunks.append(chunk)

            write_jsonl(documents_path, documents)
            write_jsonl(chunks_path, chunks)
            validation = validate_release(root, require_queries=False)
            self.assertEqual(validation["documents"], 1500)
            self.assertEqual(validation["chunks"], 12000)

    def test_release_validation_accepts_v1_50_query_policy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = os.path.join(tmp, "project")
            queries_path = self._write_formal_release_fixture(root, query_version="v1")
            validation = validate_release(
                root,
                require_queries=True,
                benchmark_version="v1",
                queries_path=queries_path,
            )
            self.assertEqual(validation["queries"], 50)
            self.assertEqual(validation["reviewed_queries"], 10)
            self.assertEqual(validation["avg_relevant_chunks_per_query"], 1.0)

    def test_release_validation_accepts_v2_150_query_policy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = os.path.join(tmp, "project")
            queries_path = self._write_formal_release_fixture(root, query_version="v2")
            validation = validate_release(
                root,
                require_queries=True,
                benchmark_version="v2",
                queries_path=queries_path,
            )
            self.assertEqual(validation["queries"], 150)
            self.assertEqual(validation["reviewed_queries"], 30)
            self.assertEqual(validation["avg_relevant_chunks_per_query"], 2.0)

    def test_release_validation_rejects_v2_wrong_query_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = os.path.join(tmp, "project")
            queries_path = self._write_formal_release_fixture(
                root,
                query_version="v2",
                query_count=149,
                reviewed_count=30,
            )
            with self.assertRaisesRegex(ValueError, "expected 150 golden queries"):
                validate_release(
                    root,
                    require_queries=True,
                    benchmark_version="v2",
                    queries_path=queries_path,
                )

    def test_release_validation_rejects_v2_under_reviewed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = os.path.join(tmp, "project")
            queries_path = self._write_formal_release_fixture(
                root,
                query_version="v2",
                reviewed_count=29,
            )
            with self.assertRaisesRegex(ValueError, "expected at least 30 reviewed queries"):
                validate_release(
                    root,
                    require_queries=True,
                    benchmark_version="v2",
                    queries_path=queries_path,
                )

    def test_release_artifacts_use_versioned_results_dir(self):
        script_path = Path(__file__).resolve().parents[1] / "scripts" / "07_release.py"
        spec = importlib.util.spec_from_file_location("release_script", script_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "project"
            (root / "data/indexes").mkdir(parents=True)
            (root / "results/v2").mkdir(parents=True)
            (root / "data/indexes/bm25.pkl").write_text("index", encoding="utf-8")
            (root / "results/retrieval_metrics.json").write_text("v1", encoding="utf-8")
            (root / "results/v2/retrieval_metrics.json").write_text("v2", encoding="utf-8")

            v1_artifacts = module.collect_release_artifacts(root, root / "results")
            v2_artifacts = module.collect_release_artifacts(root, root / "results/v2")

        self.assertIn("data/indexes/bm25.pkl", v1_artifacts)
        self.assertIn("data/indexes/bm25.pkl", v2_artifacts)
        self.assertIn("results/retrieval_metrics.json", v1_artifacts)
        self.assertNotIn("results/v2/retrieval_metrics.json", v1_artifacts)
        self.assertIn("results/v2/retrieval_metrics.json", v2_artifacts)
        self.assertNotIn("results/retrieval_metrics.json", v2_artifacts)

    def test_chat_model_config_resolves_mimo_without_ark_key(self):
        raw = {
            "mimo_flash": {
                "endpoint_id": "mimo-v2.5",
                "api_base": "https://api.xiaomimimo.com/v1",
                "api_key": "${MIMO_API_KEY}",
                "api_key_env": "MIMO_API_KEY",
                "trust_env": False,
                "enabled": True,
            }
        }
        with patch.dict(os.environ, {"MIMO_API_KEY": "sk-test"}, clear=True):
            cfg = resolve_chat_model_config(raw, "mimo_flash")

        self.assertEqual(cfg.name, "mimo_flash")
        self.assertEqual(cfg.model, "mimo-v2.5")
        self.assertEqual(cfg.api_base, "https://api.xiaomimimo.com/v1")
        self.assertEqual(cfg.api_key, "sk-test")
        self.assertEqual(cfg.api_key_env, "MIMO_API_KEY")
        self.assertFalse(cfg.trust_env)

    def test_chat_model_config_reports_selected_missing_key_env(self):
        raw = {
            "mimo_flash": {
                "endpoint_id": "mimo-v2.5",
                "api_base": "https://api.xiaomimimo.com/v1",
                "api_key": "${MIMO_API_KEY}",
                "api_key_env": "MIMO_API_KEY",
                "enabled": True,
            }
        }
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(SystemExit, "MIMO_API_KEY"):
                resolve_chat_model_config(raw, "mimo_flash")

    def test_ragas_payload_includes_ground_truth(self):
        payload = build_ragas_dataset_payload([
            {
                "query": "How does RRF combine ranks?",
                "answer": "RRF adds reciprocal rank scores.",
                "contexts": ["RRF uses 1 / (k + rank)."],
                "ground_truth": "RRF fuses ranked lists by summing reciprocal rank scores.",
            }
        ])

        self.assertEqual(payload["question"], ["How does RRF combine ranks?"])
        self.assertEqual(payload["ground_truth"], ["RRF fuses ranked lists by summing reciprocal rank scores."])

    def test_doc_window_context_adds_neighbors_dedupes_and_caps_chars(self):
        from generation.context import build_contexts

        chunks = [
            {
                "chunk_id": f"c{i}",
                "doc_id": "doc-a",
                "text": f"text-{i}" + ("x" * 10),
                "metadata": {"chunk_start": i * 100},
            }
            for i in range(5)
        ]
        hits = [
            {"chunk_id": "c2", "doc_id": "doc-a", "text": chunks[2]["text"], "score": 0.9},
            {"chunk_id": "c3", "doc_id": "doc-a", "text": chunks[3]["text"], "score": 0.8},
        ]

        contexts, metadata = build_contexts(
            hits,
            chunks,
            mode="doc_window",
            neighbor_window=1,
            max_context_chars=10_000,
        )

        self.assertEqual([item["chunk_id"] for item in metadata], ["c1", "c2", "c3", "c4"])
        self.assertEqual(len(contexts), 4)

        capped_contexts, capped_metadata = build_contexts(
            hits,
            chunks,
            mode="doc_window",
            neighbor_window=1,
            max_context_chars=len(chunks[1]["text"]) + 1,
        )

        self.assertEqual([item["chunk_id"] for item in capped_metadata], ["c1"])
        self.assertEqual(capped_contexts, [chunks[1]["text"]])

    def test_candidate_doc_window_expands_neighbors_before_rerank(self):
        from retrieval.candidate_window import CandidateWindowRetriever
        from retrieval.reranker import RerankRetriever

        class FakeReranker:
            name = "fake"

            def score(self, query, pairs):
                return [1.0 if item["chunk_id"] == "c2" else 0.1 for item in pairs]

        chunks = [
            {
                "chunk_id": f"c{i}",
                "doc_id": "doc-a",
                "text": f"text-{i}",
                "metadata": {"chunk_start": i},
            }
            for i in range(4)
        ]
        base = _FakeRetriever(
            "weighted",
            [{"chunk_id": "c1", "doc_id": "doc-a", "text": "text-1", "score": 3.0}],
        )
        expanded = CandidateWindowRetriever(
            base,
            chunks,
            mode="doc_window",
            neighbor_window=1,
            candidate_max_n=3,
        )
        reranked = RerankRetriever(expanded, FakeReranker(), candidate_top_k=1)

        results = reranked.search("q", top_k=2)

        self.assertEqual([item["chunk_id"] for item in results], ["c2", "c1"])

    def test_metadata_context_rerank_input_preserves_output_chunk(self):
        from retrieval.reranker import RerankRetriever

        class CapturingReranker:
            name = "fake"

            def __init__(self):
                self.pairs = []

            def score(self, query, pairs):
                self.pairs = list(pairs)
                return [1.0]

        chunks = [
            {
                "chunk_id": "c0",
                "doc_id": "doc-a",
                "title": "Kafka Streams Guide",
                "source_path": "docs/streams.md",
                "language": "en",
                "domain": "event-streaming",
                "text": "previous context",
                "metadata": {"chunk_start": 0},
            },
            {
                "chunk_id": "c1",
                "doc_id": "doc-a",
                "title": "Kafka Streams Guide",
                "source_path": "docs/streams.md",
                "language": "en",
                "domain": "event-streaming",
                "text": "target chunk",
                "parent_content": "Parent section explaining get latency metrics",
                "section_title_path": ["Kafka Streams Guide", "Monitoring"],
                "metadata": {"chunk_start": 100},
            },
            {
                "chunk_id": "c2",
                "doc_id": "doc-a",
                "title": "Kafka Streams Guide",
                "source_path": "docs/streams.md",
                "language": "en",
                "domain": "event-streaming",
                "text": "next context",
                "metadata": {"chunk_start": 200},
            },
        ]
        base = _FakeRetriever(
            "base",
            [{"chunk_id": "c1", "doc_id": "doc-a", "text": "target chunk", "score": 0.5}],
        )
        reranker = CapturingReranker()
        wrapped = RerankRetriever(
            base,
            reranker,
            candidate_top_k=1,
            input_mode="metadata_context",
            chunks=chunks,
        )

        results = wrapped.search("query", top_k=1)

        scored_text = reranker.pairs[0]["text"]
        self.assertIn("Kafka Streams Guide", scored_text)
        self.assertIn("docs/streams.md", scored_text)
        self.assertIn("previous context", scored_text)
        self.assertIn("next context", scored_text)
        self.assertIn("Section: Kafka Streams Guide > Monitoring", scored_text)
        self.assertIn("Parent section explaining get latency metrics", scored_text)
        self.assertLess(scored_text.index("Chunk: target chunk"), scored_text.index("Parent section:"))
        self.assertEqual(results[0]["text"], "target chunk")
        self.assertEqual(results[0]["chunk_id"], "c1")
        self.assertEqual(results[0]["rerank_input_mode"], "metadata_context")

    def test_query_rewrite_cache_hit_does_not_require_client(self):
        from scripts.support.query_rewrite import get_query_rewrites

        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "rewrites.jsonl"
            write_jsonl(cache, [{
                "qid": "q1",
                "query": "如何监控 Kafka get 延迟？",
                "rewrites": ["Kafka Streams get-latency-max metric"],
            }])

            rewrites = get_query_rewrites(
                "q1",
                "如何监控 Kafka get 延迟？",
                cache,
                client=None,
                model="mimo-v2.5",
            )

        self.assertEqual(rewrites, ["Kafka Streams get-latency-max metric"])

    def test_query_rewrite_cache_miss_requires_client(self):
        from scripts.support.query_rewrite import get_query_rewrites

        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "rewrites.jsonl"
            with self.assertRaisesRegex(RuntimeError, "MIMO_API_KEY"):
                get_query_rewrites(
                    "q2",
                    "如何配置 Milvus collection?",
                    cache,
                    client=None,
                    model="mimo-v2.5",
                )

    def test_query_rewrite_readonly_miss_does_not_call_model(self):
        from scripts.support.query_rewrite import get_query_rewrites

        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "rewrites.jsonl"
            rewrites = get_query_rewrites(
                "q2",
                "如何配置 Milvus collection?",
                cache,
                client=None,
                model="mimo-v2.5",
                cache_readonly=True,
            )

        self.assertEqual(rewrites, [])

    def test_query_rewrite_parser_reports_json_markdown_bullets_and_empty(self):
        from scripts.support.query_rewrite import parse_rewrite_response

        rewrites, status = parse_rewrite_response(
            '{"rewrites":["Milvus collection index","Neo4j graph search"]}',
            max_rewrites=2,
        )
        self.assertEqual(status, "ok")
        self.assertEqual(rewrites, ["Milvus collection index", "Neo4j graph search"])

        rewrites, status = parse_rewrite_response(
            '```json\n{"rewrites":["Kafka consumer lag","Kafka offset reset"]}\n```',
            max_rewrites=2,
        )
        self.assertEqual(status, "ok")
        self.assertEqual(rewrites, ["Kafka consumer lag", "Kafka offset reset"])

        rewrites, status = parse_rewrite_response(
            "- Elasticsearch BM25 analyzer\n- Lucene query parser",
            max_rewrites=2,
        )
        self.assertEqual(status, "ok")
        self.assertEqual(rewrites, ["Elasticsearch BM25 analyzer", "Lucene query parser"])

        rewrites, status = parse_rewrite_response('{"rewrites":[]}', max_rewrites=2)
        self.assertEqual(status, "empty")
        self.assertEqual(rewrites, [])

    def test_query_rewrite_force_empty_retries_cached_empty_status(self):
        from scripts.support.query_rewrite import get_query_rewrites

        class FakeCompletions:
            def create(self, **kwargs):
                message = types.SimpleNamespace(
                    content='{"rewrites":["Milvus hybrid search","vector scalar index"]}'
                )
                return types.SimpleNamespace(
                    choices=[types.SimpleNamespace(message=message)]
                )

        class FakeClient:
            chat = types.SimpleNamespace(completions=FakeCompletions())

        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "rewrites.jsonl"
            write_jsonl(cache, [{
                "qid": "q1",
                "query": "Milvus 混合检索怎么做？",
                "model": "mimo-v2.5",
                "rewrites": [],
                "status": "empty",
                "raw_response": '{"rewrites":[]}',
            }])

            rewrites = get_query_rewrites(
                "q1",
                "Milvus 混合检索怎么做？",
                cache,
                client=FakeClient(),
                model="mimo-v2.5",
                force_empty=True,
            )
            rows = [
                json.loads(line)
                for line in cache.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]

        self.assertEqual(rewrites, ["Milvus hybrid search", "vector scalar index"])
        self.assertEqual(rows[-1]["status"], "ok")
        self.assertIn("raw_response", rows[-1])

    def test_query_rewrite_retriever_fuses_original_and_rewrite_results(self):
        from retrieval.query_rewrite import QueryRewriteRetriever

        class FakeBase:
            name = "base"

            def search(self, query, top_k=10):
                if query == "english rewrite":
                    return [{"chunk_id": "rewrite-hit", "doc_id": "d2", "text": "b", "score": 2.0}]
                return [{"chunk_id": "original-hit", "doc_id": "d1", "text": "a", "score": 1.0}]

        retriever = QueryRewriteRetriever(
            FakeBase(),
            rewrites_by_query={"中文问题": ["english rewrite"]},
            rrf_k=60,
            fetch_multiplier=1,
        )

        results = retriever.search("中文问题", top_k=2)

        self.assertEqual(
            {item["chunk_id"] for item in results},
            {"original-hit", "rewrite-hit"},
        )
        self.assertEqual([item["rank"] for item in results], [1, 2])

    def test_query_variants_preserve_terms_and_add_english_retrieval_hints(self):
        from retrieval.query_variants import build_query_variant_map, build_query_variants

        variants = build_query_variants(
            "如何通过CSV文件为Docker组织邀请多名成员？",
            query_type="procedural",
            max_variants=3,
        )
        joined = " ".join(variants)

        self.assertIn("CSV", joined)
        self.assertIn("Docker", joined)
        self.assertIn("invite", joined)
        self.assertIn("organization", joined)
        self.assertIn("how", joined)

    def test_query_variants_cover_mcp_stdio_go_queries(self):
        from retrieval.query_variants import build_query_variants

        variants = build_query_variants(
            "Go语言如何通过标准输入输出启动MCP服务器？",
            query_type="procedural",
            max_variants=3,
        )
        joined = " ".join(variants)

        self.assertIn("MCP", joined)
        self.assertIn("stdio", joined)
        self.assertIn("transport", joined)
        self.assertIn("Go", joined)

    def test_query_variants_cover_grounded_retrieval_vocabulary(self):
        from retrieval.query_variants import build_query_variants

        retriever = " ".join(build_query_variants("如何扩展基础检索器？", query_type="procedural", max_variants=4))
        assertion = " ".join(build_query_variants("Go 类型断言失败时怎样避免 panic？", query_type="procedural", max_variants=4))
        builder = " ".join(build_query_variants("怎样把远程构建器设置为默认？", query_type="procedural", max_variants=4))

        self.assertIn("BasePGRetriever", retriever)
        self.assertIn("comma", assertion)
        self.assertIn("--driver", builder)
        self.assertIn("cloud", builder)

    def test_query_variants_cover_remaining_cross_language_ranking_terms(self):
        from retrieval.query_variants import build_query_variants, has_rerank_query_expansion

        milvus = " ".join(build_query_variants("Milvus Python SDK 插入自定义字段", max_variants=4))
        sync = " ".join(build_query_variants("Go 同步原语中的互斥锁和读写锁保证", max_variants=4))
        constant = " ".join(build_query_variants("Go 常量值转换为类型参数", max_variants=4))
        cypher = " ".join(build_query_variants("二元运算符进行逻辑或", max_variants=4))

        self.assertIn("enable_dynamic_field", milvus)
        self.assertIn("happens-before", sync)
        self.assertIn("non-constant", constant)
        self.assertIn("associativity", cypher)
        self.assertTrue(has_rerank_query_expansion("Milvus Python SDK 插入自定义字段"))
        self.assertTrue(has_rerank_query_expansion("Go 同步原语中的互斥锁和读写锁保证"))
        self.assertFalse(has_rerank_query_expansion("配置 agent protocol 的服务器路径"))

    def test_query_variants_expand_domain_glossary_and_split_multi_question(self):
        from retrieval.query_variants import build_query_variant_map, build_query_variants

        cpc = build_query_variants(
            "CPC 在非成像光学中的含义是什么？",
            query_type="factual",
            max_variants=4,
        )
        multi = build_query_variants(
            "Milvus 如何加载集合？Kafka 如何只读已提交事务？",
            query_type="procedural",
            max_variants=6,
        )

        self.assertIn("Compound Parabolic Concentrator", " ".join(cpc))
        self.assertTrue(any("Milvus 如何加载集合" in item for item in multi))
        self.assertTrue(any("Kafka 如何只读已提交事务" in item for item in multi))
        gated = build_query_variant_map(
            [
                {"query": "CPC 是什么？", "query_type": "factual"},
                {"query": "普通事实问题是什么？", "query_type": "factual"},
            ],
            grounded_only=True,
        )
        self.assertIn("CPC 是什么？", gated)
        self.assertNotIn("普通事实问题是什么？", gated)

    def test_rerank_scan_query_variants_add_new_recall_candidates(self):
        module = self._load_rerank_scan_script()

        class FakeRetriever:
            def search(self, query, top_k=10):
                if query == "english variant":
                    return [{"chunk_id": "variant-hit", "doc_id": "d2", "text": "hit", "score": 1.0}]
                return [{"chunk_id": "original-hit", "doc_id": "d1", "text": "base", "score": 1.0}]

        rows = module._search_candidate_union(
            FakeRetriever(),
            query="中文问题",
            variants=["english variant"],
            top_k=10,
            rrf_k=10,
            rewrite_weight=0.6,
        )

        self.assertEqual({row["chunk_id"] for row in rows}, {"original-hit", "variant-hit"})

    def test_rerank_query_variants_are_explicit_and_bounded(self):
        module = self._load_rerank_scan_script()

        original = "Milvus 如何插入自定义字段？"
        variants = ["dynamic field $meta", "enable_dynamic_field", "ignored third hint"]

        self.assertEqual(module._build_rerank_query(original, variants, "original"), original)
        expanded = module._build_rerank_query(original, variants, "original_plus_variants")
        self.assertIn(original, expanded)
        self.assertIn("dynamic field $meta", expanded)
        self.assertIn("enable_dynamic_field", expanded)
        self.assertNotIn("ignored third hint", expanded)

    def test_query_routes_add_procedural_and_troubleshooting_variants(self):
        from retrieval.query_variants import build_query_variants, infer_query_type

        procedural = build_query_variants(
            "如何配置 Milvus collection 加载状态？",
            query_type="procedural",
            max_variants=5,
            enable_routes=True,
        )
        troubleshooting = build_query_variants(
            "MCP stdio transport 启动失败怎么排查？",
            max_variants=5,
            enable_routes=True,
        )

        self.assertIn("guide tutorial example", " ".join(procedural))
        self.assertIn("source path title", " ".join(procedural))
        self.assertEqual(
            infer_query_type("MCP stdio transport 启动失败怎么排查？"),
            "troubleshooting",
        )
        self.assertIn("root cause fix", " ".join(troubleshooting))
        self.assertIn("error message exception failure diagnose", " ".join(troubleshooting))

    def test_retrieval_eval_script_builds_query_rewrite_map_from_cache(self):
        script_path = Path(__file__).resolve().parents[1] / "scripts" / "05_retrieval_eval.py"
        spec = importlib.util.spec_from_file_location("retrieval_eval_script", script_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "rewrites.jsonl"
            write_jsonl(cache, [{
                "qid": "q1",
                "query": "中文问题",
                "rewrites": ["english rewrite"],
            }])
            rewrite_map = module._build_query_rewrite_map(
                queries=[{"qid": "q1", "query": "中文问题"}],
                cache_path=cache,
                config=types.SimpleNamespace(chat_models={}),
                chat_model_name="mimo_flash",
                max_rewrites=2,
            )

        self.assertEqual(rewrite_map, {"中文问题": ["english rewrite"]})

    def test_retrieval_eval_script_builds_query_variant_map(self):
        script_path = Path(__file__).resolve().parents[1] / "scripts" / "05_retrieval_eval.py"
        spec = importlib.util.spec_from_file_location("retrieval_eval_script", script_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        variant_map = module._build_query_variant_map(
            queries=[{
                "qid": "q1",
                "query": "Go语言如何通过标准输入输出启动MCP服务器？",
                "query_type": "procedural",
            }],
            max_variants=2,
        )

        self.assertIn("Go语言如何通过标准输入输出启动MCP服务器？", variant_map)
        self.assertEqual(len(variant_map["Go语言如何通过标准输入输出启动MCP服务器？"]), 2)
        self.assertIn(
            "stdio",
            " ".join(variant_map["Go语言如何通过标准输入输出启动MCP服务器？"]),
        )

    def test_retrieval_eval_script_can_enable_query_routes(self):
        script_path = Path(__file__).resolve().parents[1] / "scripts" / "05_retrieval_eval.py"
        spec = importlib.util.spec_from_file_location("retrieval_eval_script", script_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        variant_map = module._build_query_variant_map(
            queries=[{
                "qid": "q1",
                "query": "MCP stdio transport 启动失败怎么排查？",
                "query_type": "troubleshooting",
            }],
            max_variants=5,
            enable_routes=True,
        )

        joined = " ".join(variant_map["MCP stdio transport 启动失败怎么排查？"])
        self.assertIn("root cause fix", joined)
        self.assertIn("error message exception failure diagnose", joined)

    def test_retrieval_eval_merges_rewrites_and_query_variants(self):
        script_path = Path(__file__).resolve().parents[1] / "scripts" / "05_retrieval_eval.py"
        spec = importlib.util.spec_from_file_location("retrieval_eval_script", script_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        merged = module._merge_query_expansions(
            {"中文问题": ["english rewrite", "shared"]},
            {"中文问题": ["shared", "deterministic variant"]},
        )

        self.assertEqual(
            merged,
            {"中文问题": ["english rewrite", "shared", "deterministic variant"]},
        )

    def test_retrieval_eval_query_rewrite_readonly_skips_missing_cache(self):
        script_path = Path(__file__).resolve().parents[1] / "scripts" / "05_retrieval_eval.py"
        spec = importlib.util.spec_from_file_location("retrieval_eval_script", script_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        with tempfile.TemporaryDirectory() as tmp:
            rewrite_map = module._build_query_rewrite_map(
                queries=[{"qid": "q1", "query": "中文问题"}],
                cache_path=Path(tmp) / "missing.jsonl",
                config=types.SimpleNamespace(chat_models={}),
                chat_model_name="mimo_flash",
                max_rewrites=2,
                cache_readonly=True,
            )

        self.assertEqual(rewrite_map, {})

    def test_retrieval_eval_limits_rewrite_queries(self):
        script_path = Path(__file__).resolve().parents[1] / "scripts" / "05_retrieval_eval.py"
        spec = importlib.util.spec_from_file_location("retrieval_eval_script", script_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        queries = [{"qid": f"q{i}", "query": f"query {i}"} for i in range(20)]

        self.assertEqual(len(module._limit_rewrite_queries(queries, 10)), 10)
        self.assertEqual(len(module._limit_rewrite_queries(queries, 0)), 20)

    def test_retrieval_eval_parses_candidate_score_weights(self):
        script_path = Path(__file__).resolve().parents[1] / "scripts" / "05_retrieval_eval.py"
        spec = importlib.util.spec_from_file_location("retrieval_eval_script", script_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        self.assertEqual(module._parse_float_list("0,0.2, 0.4"), [0.0, 0.2, 0.4])
        self.assertIsNone(module._parse_float_list(""))
        self.assertEqual(module._parse_int_list("1, 2,3"), [1, 2, 3])
        self.assertIsNone(module._parse_int_list(""))

    def test_query_rewrite_retriever_respects_variant_weights(self):
        from retrieval.query_rewrite import QueryRewriteRetriever

        class VariantRetriever:
            name = "variant-base"

            def search(self, query, top_k=10):
                if query == "original":
                    return [
                        {"chunk_id": "original_hit", "doc_id": "d1", "text": "o", "score": 1.0},
                    ]
                return [
                    {"chunk_id": "rewrite_hit", "doc_id": "d2", "text": "r", "score": 1.0},
                ]

        retriever = QueryRewriteRetriever(
            VariantRetriever(),
            {"original": ["rewrite"]},
            rrf_k=10,
            fetch_multiplier=1,
            original_weight=1.0,
            rewrite_weight=0.1,
        )

        results = retriever.search("original", top_k=2)

        self.assertEqual([row["chunk_id"] for row in results], ["original_hit", "rewrite_hit"])

    def test_retrieval_eval_rewrite_only_summary_marks_smoke_threshold(self):
        script_path = Path(__file__).resolve().parents[1] / "scripts" / "05_retrieval_eval.py"
        spec = importlib.util.spec_from_file_location("retrieval_eval_script", script_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        summary = module._rewrite_only_summary(
            queries_total=150,
            queries_attempted=10,
            rewrites_by_query={f"q{i}": ["rewrite"] for i in range(9)},
            cache_summary={"non_empty": 9},
            limit=10,
        )

        self.assertTrue(summary["smoke_passed"])
        self.assertEqual(summary["queries_attempted"], 10)
        self.assertEqual(summary["queries_with_rewrites"], 9)

    def test_retrieval_eval_can_include_reranked_weighted_hybrid(self):
        from retrieval.eval.run_retrieval_eval import run_retrieval_evaluation

        class FakeReranker:
            name = "fake"

            def score(self, query, pairs):
                return [1.0 if item["chunk_id"] == "c2" else 0.1 for item in pairs]

        chunks = [
            {"chunk_id": "c1", "doc_id": "d1", "text": "weak"},
            {"chunk_id": "c2", "doc_id": "d2", "text": "strong"},
        ]
        dense = _FakeRetriever(
            "dense",
            [
                {"chunk_id": "c1", "doc_id": "d1", "text": "weak", "score": 1.0},
                {"chunk_id": "c2", "doc_id": "d2", "text": "strong", "score": 0.5},
            ],
        )
        bm25 = _FakeRetriever("bm25", [])
        bm25._chunks = chunks
        config = types.SimpleNamespace(
            recall_k_list=[1, 10],
            ndcg_k_list=[10],
            hit_rate_k_list=[1, 10],
            rrf_constant_k=60,
            rrf_fetch_multiplier=2,
            rrf_dense_weight=1.0,
            rrf_bm25_weight=0.0,
            weighted_rrf_grid={
                "dense_weight": [1.0],
                "bm25_weight": [0.0],
                "rrf_k": [60],
                "fetch_multiplier": [2],
            },
        )
        queries = [{
            "qid": "q1",
            "query": "strong",
            "relevant_chunks": {"c2": 2},
        }]

        with tempfile.TemporaryDirectory() as tmp:
            output = run_retrieval_evaluation(
                dense_retriever=dense,
                bm25_retriever=bm25,
                queries=queries,
                config=config,
                output_path=os.path.join(tmp, "retrieval.json"),
                weighted_hybrid_params={
                    "dense_weight": 1.0,
                    "bm25_weight": 0.0,
                    "rrf_k": 60,
                    "fetch_multiplier": 2,
                },
                reranker=FakeReranker(),
                rerank_top_n=2,
            )

        reranked = output["details"]["weighted_hybrid_rerank"]["per_query"][0]
        self.assertEqual(reranked["hit_rate@1"], 1.0)

    def test_retrieval_eval_can_include_fused_reranked_weighted_hybrid(self):
        from retrieval.eval.run_retrieval_eval import run_retrieval_evaluation

        class FakeReranker:
            name = "fake"

            def score(self, query, pairs):
                scores = {
                    "candidate_supported": 0.89,
                    "reranker_only": 0.9,
                    "neutral": 0.0,
                }
                return [scores[item["chunk_id"]] for item in pairs]

        chunks = [
            {"chunk_id": "candidate_supported", "doc_id": "d1", "text": "candidate"},
            {"chunk_id": "reranker_only", "doc_id": "d2", "text": "reranker"},
            {"chunk_id": "neutral", "doc_id": "d3", "text": "neutral"},
        ]
        dense = _FakeRetriever(
            "dense",
            [
                {
                    "chunk_id": "candidate_supported",
                    "doc_id": "d1",
                    "text": "candidate",
                    "score": 10.0,
                },
                {
                    "chunk_id": "reranker_only",
                    "doc_id": "d2",
                    "text": "reranker",
                    "score": 1.0,
                },
                {
                    "chunk_id": "neutral",
                    "doc_id": "d3",
                    "text": "neutral",
                    "score": 0.1,
                },
            ],
        )
        bm25 = _FakeRetriever("bm25", [])
        bm25._chunks = chunks
        config = types.SimpleNamespace(
            recall_k_list=[1, 10],
            ndcg_k_list=[10],
            hit_rate_k_list=[1, 10],
            rrf_constant_k=60,
            rrf_fetch_multiplier=2,
            rrf_dense_weight=1.0,
            rrf_bm25_weight=0.0,
        )
        queries = [{
            "qid": "q1",
            "query": "candidate",
            "relevant_chunks": {"candidate_supported": 2},
        }]

        with tempfile.TemporaryDirectory() as tmp:
            output = run_retrieval_evaluation(
                dense_retriever=dense,
                bm25_retriever=bm25,
                queries=queries,
                config=config,
                output_path=os.path.join(tmp, "retrieval.json"),
                weighted_hybrid_params={
                    "dense_weight": 1.0,
                    "bm25_weight": 0.0,
                    "rrf_k": 60,
                    "fetch_multiplier": 2,
                },
                reranker=FakeReranker(),
                rerank_top_n=3,
                rerank_final_score_mode="rerank_candidate_group_z",
                rerank_candidate_score_weight=0.4,
                rerank_group_score_mode="doc",
                rerank_group_score_weight=0.6,
                rerank_group_score_top_n=2,
            )

        self.assertIn("weighted_hybrid_rerank_fused", output["details"])
        plain = output["details"]["weighted_hybrid_rerank"]["per_query"][0]
        fused = output["details"]["weighted_hybrid_rerank_fused"]["per_query"][0]
        self.assertEqual(plain["hit_rate@1"], 0.0)
        self.assertEqual(fused["hit_rate@1"], 1.0)

    def test_retrieval_eval_can_chain_metadata_doc_window_and_fused_rerank(self):
        from retrieval.eval.run_retrieval_eval import run_retrieval_evaluation

        class FakeReranker:
            name = "fake"

            def score(self, query, pairs):
                return [
                    1.0 if item["chunk_id"] == "csv_detail" else 0.1
                    for item in pairs
                ]

        chunks = [
            {
                "chunk_id": "csv_seed",
                "doc_id": "doc_csv",
                "text": "Invite members via CSV file.",
                "title": "Invite members via CSV file",
                "source_path": "admin/company/organization/members.md",
                "metadata": {"chunk_start": 0},
            },
            {
                "chunk_id": "csv_detail",
                "doc_id": "doc_csv",
                "text": "Upload a CSV containing email addresses and roles.",
                "title": "Invite members via CSV file",
                "source_path": "admin/company/organization/members.md",
                "metadata": {"chunk_start": 100},
            },
            {
                "chunk_id": "base_top",
                "doc_id": "doc_base",
                "text": "Generic Docker organization overview.",
                "title": "Docker organization",
                "source_path": "overview.md",
                "metadata": {"chunk_start": 0},
            },
        ]
        dense = _FakeRetriever(
            "dense",
            [
                {
                    "chunk_id": "base_top",
                    "doc_id": "doc_base",
                    "text": "Generic Docker organization overview.",
                    "title": "Docker organization",
                    "source_path": "overview.md",
                    "score": 10.0,
                },
            ],
        )
        bm25 = _FakeRetriever("bm25", [])
        bm25._chunks = chunks
        config = types.SimpleNamespace(
            recall_k_list=[1, 10],
            ndcg_k_list=[10],
            hit_rate_k_list=[1, 10],
            rrf_constant_k=60,
            rrf_fetch_multiplier=1,
            rrf_dense_weight=1.0,
            rrf_bm25_weight=0.0,
        )
        queries = [{
            "qid": "q1",
            "query": "如何通过CSV文件为Docker组织邀请多名成员？",
            "relevant_chunks": {"csv_detail": 2},
        }]

        with tempfile.TemporaryDirectory() as tmp:
            output = run_retrieval_evaluation(
                dense_retriever=dense,
                bm25_retriever=bm25,
                queries=queries,
                config=config,
                output_path=os.path.join(tmp, "retrieval.json"),
                weighted_hybrid_params={
                    "dense_weight": 1.0,
                    "bm25_weight": 0.0,
                    "rrf_k": 10,
                    "fetch_multiplier": 1,
                },
                reranker=FakeReranker(),
                rerank_top_n=3,
                candidate_context_mode="doc_window",
                candidate_neighbor_window=1,
                candidate_max_n=10,
                enable_metadata_boost=True,
                metadata_weight=1.5,
                rerank_final_score_mode="rerank_candidate_group_z",
                rerank_candidate_score_weight=0.4,
                rerank_group_score_mode="doc",
                rerank_group_score_weight=0.6,
                rerank_group_score_top_n=2,
            )

        details = output["details"]
        self.assertIn("weighted_hybrid_metadata_doc_window_rerank", details)
        self.assertIn("weighted_hybrid_metadata_doc_window_rerank_fused", details)
        fused = details["weighted_hybrid_metadata_doc_window_rerank_fused"]["per_query"][0]
        self.assertEqual(fused["hit_rate@1"], 1.0)
        method_name = details["weighted_hybrid_metadata_doc_window_rerank_fused"]["method"]
        self.assertIn("rerank_candidate_group_z", method_name)
        self.assertIn("gw=0.6", method_name)

    def test_candidate_grid_reports_best_doc_window_rerank(self):
        from retrieval.eval.run_retrieval_eval import run_candidate_grid

        class FakeReranker:
            name = "fake"

            def score(self, query, pairs):
                return [1.0 if item["chunk_id"] == "c2" else 0.1 for item in pairs]

        chunks = [
            {"chunk_id": "c1", "doc_id": "d1", "text": "weak", "metadata": {"chunk_start": 0}},
            {"chunk_id": "c2", "doc_id": "d1", "text": "strong", "metadata": {"chunk_start": 100}},
        ]
        dense = _FakeRetriever(
            "dense",
            [{"chunk_id": "c1", "doc_id": "d1", "text": "weak", "score": 1.0}],
        )
        bm25 = _FakeRetriever("bm25", [])
        bm25._chunks = chunks
        config = types.SimpleNamespace(
            recall_k_list=[10],
            ndcg_k_list=[10],
            hit_rate_k_list=[1, 10],
            rrf_constant_k=60,
            rrf_fetch_multiplier=1,
            rrf_dense_weight=1.0,
            rrf_bm25_weight=0.0,
        )
        queries = [{"qid": "q1", "query": "strong", "relevant_chunks": {"c2": 2}}]

        result = run_candidate_grid(
            dense_retriever=dense,
            bm25_retriever=bm25,
            queries=queries,
            config=config,
            weighted_hybrid_params={
                "dense_weight": 1.0,
                "bm25_weight": 0.0,
                "rrf_k": 60,
                "fetch_multiplier": 1,
            },
            reranker=FakeReranker(),
            neighbor_windows=[1],
            candidate_max_ns=[10],
            rerank_top_ns=[2],
        )

        self.assertEqual(result["best"]["summary"]["hit_rate@1"], 1.0)
        self.assertEqual(result["best"]["params"]["neighbor_window"], 1)
        self.assertIn("candidate_recall@100", result["best"]["candidate_ceiling"])

    def test_candidate_grid_can_scan_fusion_weights(self):
        from retrieval.eval.run_retrieval_eval import run_candidate_grid

        class FakeReranker:
            name = "fake"

            def score(self, query, pairs):
                scores = {
                    "candidate_supported": 0.89,
                    "reranker_only": 0.9,
                    "neutral": 0.0,
                }
                return [scores[item["chunk_id"]] for item in pairs]

        chunks = [
            {
                "chunk_id": "candidate_supported",
                "doc_id": "d1",
                "text": "candidate",
                "metadata": {"chunk_start": 0},
            },
            {
                "chunk_id": "reranker_only",
                "doc_id": "d2",
                "text": "reranker",
                "metadata": {"chunk_start": 0},
            },
            {
                "chunk_id": "neutral",
                "doc_id": "d3",
                "text": "neutral",
                "metadata": {"chunk_start": 0},
            },
        ]
        dense = _FakeRetriever(
            "dense",
            [
                {
                    "chunk_id": "candidate_supported",
                    "doc_id": "d1",
                    "text": "candidate",
                    "score": 10.0,
                },
                {
                    "chunk_id": "reranker_only",
                    "doc_id": "d2",
                    "text": "reranker",
                    "score": 1.0,
                },
                {
                    "chunk_id": "neutral",
                    "doc_id": "d3",
                    "text": "neutral",
                    "score": 0.1,
                },
            ],
        )
        bm25 = _FakeRetriever("bm25", [])
        bm25._chunks = chunks
        config = types.SimpleNamespace(
            recall_k_list=[1, 10],
            ndcg_k_list=[10],
            hit_rate_k_list=[1, 10],
            rrf_constant_k=60,
            rrf_fetch_multiplier=1,
            rrf_dense_weight=1.0,
            rrf_bm25_weight=0.0,
        )

        result = run_candidate_grid(
            dense_retriever=dense,
            bm25_retriever=bm25,
            queries=[{
                "qid": "q1",
                "query": "candidate",
                "relevant_chunks": {"candidate_supported": 2},
            }],
            config=config,
            weighted_hybrid_params={
                "dense_weight": 1.0,
                "bm25_weight": 0.0,
                "rrf_k": 60,
                "fetch_multiplier": 1,
            },
            reranker=FakeReranker(),
            neighbor_windows=[0],
            candidate_max_ns=[10],
            rerank_top_ns=[3],
            rerank_final_score_mode="rerank_candidate_z",
            rerank_candidate_score_weights=[0.0, 0.4],
        )

        self.assertEqual(len(result["rows"]), 2)
        self.assertEqual(result["best"]["params"]["rerank_candidate_score_weight"], 0.4)
        self.assertEqual(result["best"]["summary"]["hit_rate@1"], 1.0)

    def test_candidate_grid_can_scan_group_fusion_weights(self):
        from retrieval.eval.run_retrieval_eval import run_candidate_grid

        class FakeReranker:
            name = "fake"

            def score(self, query, pairs):
                scores = {
                    "relevant": 0.95,
                    "same_doc_support": 0.94,
                    "single_strong_wrong": 0.96,
                    "low": 0.10,
                }
                return [scores[item["chunk_id"]] for item in pairs]

        chunks = [
            {
                "chunk_id": "relevant",
                "doc_id": "d1",
                "text": "relevant",
                "metadata": {"chunk_start": 0},
            },
            {
                "chunk_id": "same_doc_support",
                "doc_id": "d1",
                "text": "support",
                "metadata": {"chunk_start": 100},
            },
            {
                "chunk_id": "single_strong_wrong",
                "doc_id": "d2",
                "text": "wrong",
                "metadata": {"chunk_start": 0},
            },
            {
                "chunk_id": "low",
                "doc_id": "d3",
                "text": "low",
                "metadata": {"chunk_start": 0},
            },
        ]
        dense = _FakeRetriever(
            "dense",
            [
                {"chunk_id": chunk["chunk_id"], "doc_id": chunk["doc_id"], "text": chunk["text"], "score": 1.0}
                for chunk in chunks
            ],
        )
        bm25 = _FakeRetriever("bm25", [])
        bm25._chunks = chunks
        config = types.SimpleNamespace(
            recall_k_list=[1, 10],
            ndcg_k_list=[10],
            hit_rate_k_list=[1, 10],
            rrf_constant_k=60,
            rrf_fetch_multiplier=1,
            rrf_dense_weight=1.0,
            rrf_bm25_weight=0.0,
        )

        result = run_candidate_grid(
            dense_retriever=dense,
            bm25_retriever=bm25,
            queries=[{
                "qid": "q1",
                "query": "candidate",
                "relevant_chunks": {"relevant": 2},
            }],
            config=config,
            weighted_hybrid_params={
                "dense_weight": 1.0,
                "bm25_weight": 0.0,
                "rrf_k": 60,
                "fetch_multiplier": 1,
            },
            reranker=FakeReranker(),
            neighbor_windows=[0],
            candidate_max_ns=[10],
            rerank_top_ns=[4],
            rerank_final_score_mode="rerank_candidate_group_z",
            rerank_candidate_score_weights=[0.0],
            rerank_group_score_weights=[0.0, 0.6],
            rerank_group_score_top_ns=[1, 2],
        )

        self.assertEqual(len(result["rows"]), 4)
        self.assertEqual(result["best"]["params"]["rerank_group_score_weight"], 0.6)
        self.assertEqual(result["best"]["params"]["rerank_group_score_top_n"], 2)
        self.assertEqual(result["best"]["summary"]["hit_rate@1"], 1.0)

    def test_candidate_grid_can_scan_metadata_weights(self):
        from retrieval.eval.run_retrieval_eval import run_candidate_grid

        class FakeReranker:
            name = "fake"

            def score(self, query, pairs):
                return [
                    1.0 if item["chunk_id"] == "csv_invite" else 0.1
                    for item in pairs
                ]

        chunks = [
            {
                "chunk_id": "wrong",
                "doc_id": "d1",
                "text": "generic docker organization guide",
                "title": "Organization settings",
                "source_path": "docker/org/settings.md",
                "metadata": {"chunk_start": 0},
            },
            {
                "chunk_id": "csv_invite",
                "doc_id": "d2",
                "text": "Invite members via CSV file",
                "title": "Invite members via CSV file",
                "source_path": "docker/admin/invite-members-via-csv-file.md",
                "metadata": {"chunk_start": 0},
            },
        ]
        dense = _FakeRetriever(
            "dense",
            [{"chunk_id": "wrong", "doc_id": "d1", "text": "wrong", "score": 1.0}],
        )
        bm25 = _FakeRetriever("bm25", [])
        bm25._chunks = chunks
        config = types.SimpleNamespace(
            recall_k_list=[1, 10],
            ndcg_k_list=[10],
            hit_rate_k_list=[1, 10],
            rrf_constant_k=60,
            rrf_fetch_multiplier=1,
            rrf_dense_weight=1.0,
            rrf_bm25_weight=0.0,
        )

        result = run_candidate_grid(
            dense_retriever=dense,
            bm25_retriever=bm25,
            queries=[{
                "qid": "q1",
                "query": "如何通过CSV文件为Docker组织邀请多名成员？",
                "relevant_chunks": {"csv_invite": 2},
            }],
            config=config,
            weighted_hybrid_params={
                "dense_weight": 1.0,
                "bm25_weight": 0.0,
                "rrf_k": 60,
                "fetch_multiplier": 1,
            },
            reranker=FakeReranker(),
            neighbor_windows=[0],
            candidate_max_ns=[10],
            rerank_top_ns=[2],
            enable_metadata_boost=True,
            metadata_weights=[0.3, 0.6],
        )

        self.assertEqual(len(result["rows"]), 2)
        self.assertTrue(result["best"]["params"]["metadata_boost_enabled"])
        self.assertIn(result["best"]["params"]["metadata_weight"], {0.3, 0.6})
        self.assertEqual(result["best"]["summary"]["hit_rate@1"], 1.0)

    def test_doc_window_preserves_metadata_scores(self):
        from retrieval.candidate_window import CandidateWindowRetriever

        chunks = [
            {
                "chunk_id": "c1",
                "doc_id": "d1",
                "text": "source",
                "metadata": {"chunk_start": 0},
            },
            {
                "chunk_id": "c2",
                "doc_id": "d1",
                "text": "neighbor",
                "metadata": {"chunk_start": 100},
            },
        ]

        class BaseRetriever:
            name = "base"

            def search(self, query, top_k=10):
                return [
                    {
                        "chunk_id": "c1",
                        "doc_id": "d1",
                        "text": "source",
                        "score": 1.0,
                        "metadata_score": 9.0,
                        "fusion_sources": ["metadata"],
                    }
                ]

        retriever = CandidateWindowRetriever(
            BaseRetriever(),
            chunks,
            mode="doc_window",
            neighbor_window=1,
            candidate_max_n=10,
        )

        results = retriever.search("query", top_k=1)

        self.assertEqual([item["chunk_id"] for item in results], ["c1", "c2"])
        self.assertEqual(results[0]["metadata_score"], 9.0)
        self.assertEqual(results[1]["metadata_score"], 9.0)
        self.assertEqual(results[1]["fusion_sources"], ["metadata"])

    def test_retrieval_eval_can_include_weighted_hybrid_query_rewrites(self):
        from retrieval.eval.run_retrieval_eval import run_retrieval_evaluation

        class QueryAwareRetriever:
            name = "dense"
            embedder_name = "dense"

            def search(self, query, top_k=10):
                if query == "english rewrite":
                    return [{
                        "chunk_id": "rewrite-hit",
                        "doc_id": "d2",
                        "text": "rewrite result",
                        "score": 1.0,
                    }]
                return [{
                    "chunk_id": "original-hit",
                    "doc_id": "d1",
                    "text": "original result",
                    "score": 1.0,
                }]

        chunks = [
            {"chunk_id": "original-hit", "doc_id": "d1", "text": "original result"},
            {"chunk_id": "rewrite-hit", "doc_id": "d2", "text": "rewrite result"},
        ]
        dense = QueryAwareRetriever()
        bm25 = _FakeRetriever("bm25", [])
        bm25._chunks = chunks
        config = types.SimpleNamespace(
            recall_k_list=[10],
            ndcg_k_list=[10],
            hit_rate_k_list=[10],
            rrf_constant_k=60,
            rrf_fetch_multiplier=1,
            rrf_dense_weight=1.0,
            rrf_bm25_weight=0.0,
            weighted_rrf_grid={
                "dense_weight": [1.0],
                "bm25_weight": [0.0],
                "rrf_k": [60],
                "fetch_multiplier": [1],
            },
        )
        queries = [{
            "qid": "q1",
            "query": "中文问题",
            "relevant_chunks": {"rewrite-hit": 2},
        }]

        with tempfile.TemporaryDirectory() as tmp:
            output = run_retrieval_evaluation(
                dense_retriever=dense,
                bm25_retriever=bm25,
                queries=queries,
                config=config,
                output_path=os.path.join(tmp, "retrieval.json"),
                weighted_hybrid_params={
                    "dense_weight": 1.0,
                    "bm25_weight": 0.0,
                    "rrf_k": 60,
                    "fetch_multiplier": 1,
                },
                query_rewrites={"中文问题": ["english rewrite"]},
            )

        self.assertIn("weighted_hybrid_rewrite", output["summary"])
        rewrite_metrics = output["details"]["weighted_hybrid_rewrite"]["per_query"][0]
        self.assertEqual(rewrite_metrics["hit_rate@10"], 1.0)

    def test_rag_pipeline_uses_doc_window_context_mode(self):
        from generation.rag_pipeline import RAGPipeline

        class FakeChoice:
            message = types.SimpleNamespace(content="answer")

        class FakeChat:
            class completions:
                @staticmethod
                def create(**kwargs):
                    return types.SimpleNamespace(choices=[FakeChoice()])

        class FakeClient:
            chat = FakeChat()

        chunks = [
            {
                "chunk_id": f"c{i}",
                "doc_id": "doc-a",
                "text": f"text-{i}",
                "metadata": {"chunk_start": i},
            }
            for i in range(3)
        ]
        retriever = _FakeRetriever(
            "dense",
            [{"chunk_id": "c1", "doc_id": "doc-a", "text": "text-1", "score": 1.0}],
        )
        rag = RAGPipeline(
            retriever=retriever,
            llm_client=FakeClient(),
            model="fake",
            api_base="",
            top_k=1,
            chunks=chunks,
            context_mode="doc_window",
            neighbor_window=1,
            max_context_chars=1000,
        )

        result = rag.generate("q")

        self.assertEqual(result["contexts"], ["text-0", "text-1", "text-2"])
        self.assertEqual(
            [item["chunk_id"] for item in result["context_metadata"]],
            ["c0", "c1", "c2"],
        )

    def test_generation_helper_retries_empty_answer_once(self):
        script_path = Path(__file__).resolve().parents[1] / "scripts" / "06_generation_eval.py"
        spec = importlib.util.spec_from_file_location("generation_eval_script", script_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        class FakeRag:
            def __init__(self):
                self.calls = 0

            def generate(self, query):
                self.calls += 1
                if self.calls == 1:
                    return {"query": query, "answer": "", "contexts": [], "context_metadata": []}
                return {
                    "query": query,
                    "answer": "This retry answer is now long enough.",
                    "contexts": [],
                    "context_metadata": [],
                }

        rag = FakeRag()
        result = module._generate_with_empty_retry(rag, "q", min_answer_chars=20)

        self.assertEqual(rag.calls, 2)
        self.assertEqual(result["generation_retry_count"], 1)
        self.assertNotIn("generation_error", result)

    def test_generation_eval_sample_limit_marks_subset(self):
        script_path = Path(__file__).resolve().parents[1] / "scripts" / "06_generation_eval.py"
        spec = importlib.util.spec_from_file_location("generation_eval_script", script_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        limited, metadata = module._limit_items([{"qid": "q1"}, {"qid": "q2"}, {"qid": "q3"}], 2)

        self.assertEqual([item["qid"] for item in limited], ["q1", "q2"])
        self.assertEqual(metadata["original_count"], 3)
        self.assertEqual(metadata["used_count"], 2)
        self.assertTrue(metadata["limited"])

    def test_generation_eval_skip_ragas_writes_non_llm_status(self):
        script_path = Path(__file__).resolve().parents[1] / "scripts" / "06_generation_eval.py"
        spec = importlib.util.spec_from_file_location("generation_eval_script", script_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        with tempfile.TemporaryDirectory() as tmp:
            metrics_path = Path(tmp) / "generation_metrics.json"
            status_path = Path(tmp) / "eval_status.json"
            module._write_skip_ragas_outputs(
                metrics_path,
                status_path,
                total_samples=3,
                judge_model="mimo-v2.5",
                reason="--skip-ragas",
            )
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            status = json.loads(status_path.read_text(encoding="utf-8"))

        self.assertTrue(metrics["skipped"])
        self.assertTrue(status["skipped"])
        self.assertEqual(status["total_samples"], 3)

    def test_ragas_evaluation_marks_auth_or_balance_errors_provisional(self):
        from generation import ragas_eval

        class ExternalError(Exception):
            status_code = 402

        def fake_evaluate(*args, **kwargs):
            raise ExternalError("insufficient_balance")

        with tempfile.TemporaryDirectory() as tmp:
            output_path = os.path.join(tmp, "metrics.json")
            status_path = os.path.join(tmp, "status.json")
            with patch.object(ragas_eval, "evaluate", fake_evaluate):
                with patch.object(ragas_eval, "build_ragas_llm", lambda cfg: object()):
                    result = ragas_eval.run_ragas_evaluation(
                        [{
                            "query": "q",
                            "answer": "a",
                            "contexts": ["c"],
                            "ground_truth": "g",
                        }],
                        output_path,
                        llm_config=types.SimpleNamespace(model="mimo-v2.5"),
                        status_output_path=status_path,
                        metric_names=["faithfulness"],
                    )
            status = json.loads(Path(status_path).read_text(encoding="utf-8"))

        self.assertTrue(result["provisional"])
        self.assertTrue(status["provisional"])
        self.assertEqual(status["external_errors"][0]["status_code"], 402)

    def test_candidate_ceiling_reports_oracle_ndcg(self):
        script_path = Path(__file__).resolve().parents[1] / "scripts" / "08_retrieval_error_analysis.py"
        spec = importlib.util.spec_from_file_location("error_analysis_script", script_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        metrics = module._candidate_ceiling(
            results=[
                {"chunk_id": "x", "doc_id": "dx"},
                {"chunk_id": "r1", "doc_id": "d1"},
                {"chunk_id": "r2", "doc_id": "d1"},
            ],
            relevant_chunks={"r1", "r2"},
            graded_relevant={"r1": 2, "r2": 1},
            relevant_docs={"d1"},
            candidate_k=3,
            oracle_k=10,
        )

        self.assertEqual(metrics["candidate_recall@3"], 1.0)
        self.assertEqual(metrics["candidate_doc_hit@3"], 1.0)
        self.assertEqual(metrics["oracle_ndcg@10"], 1.0)

    def test_low_ceiling_rows_report_missing_chunks_and_top_candidates(self):
        script_path = Path(__file__).resolve().parents[1] / "scripts" / "08_retrieval_error_analysis.py"
        spec = importlib.util.spec_from_file_location("error_analysis_script", script_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        chunk_by_id = {
            "r1": {"chunk_id": "r1", "doc_id": "d1", "title": "Relevant", "source_path": "docs/r.md"},
            "c1": {"chunk_id": "c1", "doc_id": "d2", "title": "Candidate", "source_path": "docs/c.md"},
        }
        rows = module._build_low_ceiling_rows([
            {
                "qid": "q1",
                "query": "query",
                "query_type": "procedural",
                "query_origin": "document",
                "relevant_language_bucket": "en",
                "relevant_count": 1,
                "relevant_chunks": ["r1"],
                "metrics": {"candidate_recall@100": 0.0, "oracle_ndcg@10": 0.0},
                "candidates": [{"chunk_id": "c1", "doc_id": "d2", "rank": 1}],
            }
        ], chunk_by_id, limit=30)

        self.assertEqual(rows[0]["qid"], "q1")
        self.assertIn("r1", rows[0]["missing_relevant_chunks"])
        self.assertIn("c1", rows[0]["top20_candidates"])

    def test_candidate_union_can_limit_llm_judging_pool(self):
        script_path = Path(__file__).resolve().parents[1] / "scripts" / "04_gen_queries.py"
        spec = importlib.util.spec_from_file_location("gen_queries_script", script_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        chunks = [{"chunk_id": f"c{i}", "text": f"text {i}"} for i in range(20)]
        bm25 = _FakeRetriever("bm25", [{"chunk_id": f"c{i}"} for i in range(10)])
        dense = _FakeRetriever("dense", [{"chunk_id": f"c{i}"} for i in range(5, 15)])

        candidates = module._candidate_union(
            "query",
            chunks,
            bm25,
            dense,
            seed=7,
            bm25_top_k=3,
            dense_top_k=4,
            hard_negatives=2,
        )

        self.assertLessEqual(len(candidates), 9)

    def test_candidate_union_includes_same_doc_neighbors(self):
        script_path = Path(__file__).resolve().parents[1] / "scripts" / "04_gen_queries.py"
        spec = importlib.util.spec_from_file_location("gen_queries_script", script_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        chunks = [
            {
                "chunk_id": f"c{i}",
                "doc_id": "doc-a" if i < 6 else f"doc-{i}",
                "text": f"text {i}",
                "metadata": {"chunk_start": i * 100},
            }
            for i in range(12)
        ]
        bm25 = _FakeRetriever("bm25", [{"chunk_id": "c8"}])
        dense = _FakeRetriever("dense", [{"chunk_id": "c9"}])

        candidates = module._candidate_union(
            "query",
            chunks,
            bm25,
            dense,
            seed=7,
            source_chunk=chunks[2],
            neighbor_window=2,
            bm25_top_k=1,
            dense_top_k=1,
            hard_negatives=1,
        )

        candidate_ids = {item["chunk_id"] for item in candidates}
        self.assertTrue({"c0", "c1", "c2", "c3", "c4", "c8", "c9"}.issubset(candidate_ids))

    def test_judge_score_parser_ignores_non_object_items(self):
        script_path = Path(__file__).resolve().parents[1] / "scripts" / "04_gen_queries.py"
        spec = importlib.util.spec_from_file_location("gen_queries_script", script_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        scores = module._parse_judge_scores({
            "scores": [
                {"chunk_id": "c1", "score": 2},
                "not-an-object",
                {"chunk_id": "c2", "score": "bad"},
                {"chunk_id": "c3", "score": 0},
            ]
        })

        self.assertEqual(scores, {"c1": 2, "c3": 0})

    def test_metadata_keyword_retriever_uses_title_path_and_symbol_terms(self):
        from retrieval.metadata_boost import MetadataKeywordRetriever, extract_metadata_terms

        terms = extract_metadata_terms("如何通过CSV文件为Docker组织邀请多名成员？")
        self.assertIn("csv", terms.tokens)
        self.assertIn("invite", terms.tokens)
        self.assertIn("organization", terms.tokens)
        self.assertTrue(terms.strong_signal)

        chunks = [
            {
                "chunk_id": "good",
                "doc_id": "doc-good",
                "text": "Invite members by uploading a CSV file.",
                "title": "Invite members via CSV file",
                "source_path": "admin/company/organization/members.md",
            },
            {
                "chunk_id": "bad",
                "doc_id": "doc-bad",
                "text": "A generic tutorial guide example.",
                "title": "Generic guide",
                "source_path": "tutorials/guide.md",
            },
        ]
        retriever = MetadataKeywordRetriever(chunks)

        results = retriever.search("如何通过CSV文件为Docker组织邀请多名成员？", top_k=2)

        self.assertEqual(results[0]["chunk_id"], "good")
        self.assertEqual([item["chunk_id"] for item in results], ["good"])

    def test_metadata_keyword_retriever_ignores_broad_language_only_queries(self):
        from retrieval.metadata_boost import MetadataKeywordRetriever, extract_metadata_terms

        terms = extract_metadata_terms("在Go语言中调用nil接口方法会发生什么？")
        self.assertFalse(terms.strong_signal)

        chunks = [
            {
                "chunk_id": "bad",
                "doc_id": "doc-bad",
                "text": "Generic Go release notes.",
                "title": "Go 1.23",
                "source_path": "doc/godebug.md",
            },
        ]
        retriever = MetadataKeywordRetriever(chunks)

        self.assertEqual(
            retriever.search("在Go语言中调用nil接口方法会发生什么？", top_k=5),
            [],
        )

    def test_metadata_keyword_retriever_ignores_generic_parameter_queries(self):
        from retrieval.metadata_boost import extract_metadata_terms

        terms = extract_metadata_terms("这个参数在请求中应该如何配置？")

        self.assertFalse(terms.strong_signal)
        self.assertEqual(terms.tokens, [])

    def test_metadata_fusion_can_promote_metadata_exact_match(self):
        from retrieval.metadata_boost import MetadataFusionRetriever, MetadataKeywordRetriever

        chunks = [
            {
                "chunk_id": "good",
                "doc_id": "doc-good",
                "text": "Invite members by uploading a CSV file.",
                "title": "Invite members via CSV file",
                "source_path": "admin/company/organization/members.md",
            },
            {
                "chunk_id": "base-top",
                "doc_id": "doc-base",
                "text": "Generic Docker organization overview.",
                "title": "Docker organization",
                "source_path": "overview.md",
            },
        ]

        class BaseRetriever:
            name = "base"
            calls = []

            def search(self, query, top_k=10):
                self.calls.append(top_k)
                return [
                    {
                        "chunk_id": "base-top",
                        "doc_id": "doc-base",
                        "text": "Generic Docker organization overview.",
                        "score": 10.0,
                    },
                    {
                        "chunk_id": "good",
                        "doc_id": "doc-good",
                        "text": "Invite members by uploading a CSV file.",
                        "score": 1.0,
                    },
                ][:top_k]

        fusion = MetadataFusionRetriever(
            BaseRetriever(),
            MetadataKeywordRetriever(chunks),
            rrf_k=10,
            base_fetch_multiplier=1,
            metadata_fetch_multiplier=1,
            metadata_weight=1.5,
        )

        results = fusion.search("如何通过CSV文件为Docker组织邀请多名成员？", top_k=2)

        self.assertEqual(results[0]["chunk_id"], "good")
        self.assertIn("metadata", results[0]["fusion_sources"])

    def test_metadata_fusion_without_metadata_hits_preserves_base_scores(self):
        from retrieval.metadata_boost import MetadataFusionRetriever, MetadataKeywordRetriever

        chunks = [
            {
                "chunk_id": "base-top",
                "doc_id": "doc-base",
                "text": "Generic Go language behavior.",
                "score": 10.0,
            },
        ]

        class BaseRetriever:
            name = "base"
            calls = []

            def search(self, query, top_k=10):
                type(self).calls.append(top_k)
                return [
                    {
                        "chunk_id": "base-top",
                        "doc_id": "doc-base",
                        "text": "Generic Go language behavior.",
                        "score": 10.0,
                        "rank": 1,
                    },
                ][:top_k]

        fusion = MetadataFusionRetriever(
            BaseRetriever(),
            MetadataKeywordRetriever(chunks),
        )

        results = fusion.search("在Go语言中调用nil接口方法会发生什么？", top_k=1)

        self.assertEqual(BaseRetriever.calls, [1])
        self.assertEqual(results[0]["chunk_id"], "base-top")
        self.assertEqual(results[0]["score"], 10.0)
        self.assertNotIn("rrf_score", results[0])

    def test_metadata_term_gating_keeps_api_anchors_not_generic_paths(self):
        from retrieval.metadata_boost import extract_metadata_terms

        go_min = extract_metadata_terms(
            "在Go 1.21中，如何正确使用内置的min函数，并且它对参数类型有什么要求？"
        )
        mcp_resource = extract_metadata_terms(
            "在实现基于MCP的协议时，resource参数在授权请求和令牌请求中分别需要满足哪些强制性要求？"
        )
        configmap_path = extract_metadata_terms(
            "在 Kubernetes 中，当将 ConfigMap 以卷的形式挂载到 Pod 时，如果指定了一个键"
            "（例如 `log_level`）对应的 `path`，最终文件的挂载路径是如何确定的？"
            "请以挂载到 `/etc/config` 目录下为例说明。"
        )
        datetime_vars = extract_metadata_terms(
            "在Python中，datetime对象比较大小时，比如 datetime1 >= datetime2，返回值是什么类型？"
        )

        self.assertTrue(go_min.strong_signal)
        self.assertIn("ordered", go_min.tokens)
        self.assertTrue(mcp_resource.strong_signal)
        self.assertIn("authorization", mcp_resource.tokens)
        self.assertFalse(configmap_path.strong_signal)
        self.assertFalse(datetime_vars.strong_signal)

    def test_metadata_keyword_retriever_splits_api_symbol_names(self):
        from retrieval.metadata_boost import MetadataKeywordRetriever, extract_metadata_terms

        terms = extract_metadata_terms("集合加载状态和加载进度应该使用哪个 API？")

        self.assertTrue(terms.strong_signal)
        self.assertIn("getloadstate", terms.tokens)
        self.assertIn("getloadingprogress", terms.tokens)

        chunks = [
            {
                "chunk_id": "api",
                "doc_id": "doc-api",
                "text": "GetLoadState and GetLoadingProgress are collection privileges.",
                "title": "Collection level",
                "source_path": "site/en/adminGuide/privilege_group.md",
            },
            {
                "chunk_id": "generic",
                "doc_id": "doc-generic",
                "text": "Resource metrics and loading dashboards.",
                "title": "Metrics",
                "source_path": "monitoring.md",
            },
        ]
        retriever = MetadataKeywordRetriever(chunks)

        results = retriever.search("集合加载状态和加载进度应该使用哪个 API？", top_k=2)

        self.assertEqual(results[0]["chunk_id"], "api")

    def test_metadata_keyword_retriever_promotes_custom_retriever_symbol(self):
        from retrieval.metadata_boost import MetadataKeywordRetriever, extract_metadata_terms

        terms = extract_metadata_terms("复杂定制时如何扩展基础检索器？")

        self.assertTrue(terms.strong_signal)
        self.assertIn("basepgretriever", terms.tokens)

        chunks = [
            {
                "chunk_id": "custom",
                "doc_id": "doc-custom",
                "text": "For complicated customization, sub-class BasePGRetriever.",
                "title": "Custom retrieval",
                "source_path": "lpg_index_guide.md",
            },
            {
                "chunk_id": "generic",
                "doc_id": "doc-generic",
                "text": "Retriever evaluation basics.",
                "title": "Evaluation",
                "source_path": "eval.md",
            },
        ]
        retriever = MetadataKeywordRetriever(chunks)

        results = retriever.search("复杂定制时如何扩展基础检索器？", top_k=2)

        self.assertEqual(results[0]["chunk_id"], "custom")


if __name__ == "__main__":
    unittest.main()
