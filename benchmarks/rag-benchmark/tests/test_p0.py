import importlib.util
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
        from retrieval.query_variants import build_query_variants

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


if __name__ == "__main__":
    unittest.main()
