"""
RAGAS-based generation evaluation.

Evaluates RAG output quality across:
- Faithfulness
- Answer Relevancy
- Context Precision
- Context Recall
"""

import json
import math
import os
import copy
from typing import List, Dict, Optional

from datasets import Dataset
from langchain_core.embeddings import Embeddings
from langchain_openai import ChatOpenAI
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
)
from ragas.run_config import RunConfig


class BenchmarkEmbeddings(Embeddings):
    """LangChain embeddings adapter for the benchmark's local embedders."""

    def __init__(self, embedder):
        self._embedder = embedder

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self._embedder.embed(list(texts))

    def embed_query(self, text: str) -> List[float]:
        if hasattr(self._embedder, "embed_one"):
            return self._embedder.embed_one(text)
        return self._embedder.embed([text])[0]


def build_ragas_dataset_payload(rag_results: List[Dict]) -> Dict:
    """Convert RAG outputs into the column contract expected by RAGAS."""

    data = {
        "question": [r["query"] for r in rag_results],
        "answer": [r["answer"] for r in rag_results],
        "contexts": [r["contexts"] for r in rag_results],
        "ground_truth": [
            str(r.get("ground_truth") or r.get("reference_answer") or "").strip()
            for r in rag_results
        ],
    }
    missing = [
        index
        for index, value in enumerate(data["ground_truth"], start=1)
        if not value
    ]
    if missing:
        raise ValueError(
            "RAGAS context metrics require ground_truth for every sample; "
            f"missing rows: {missing[:5]}"
        )
    return data


def build_ragas_llm(chat_model_config):
    """Build a LangChain chat model from an OpenAI-compatible config."""

    if chat_model_config is None:
        return None
    http_client = None
    http_async_client = None
    if not getattr(chat_model_config, "trust_env", True):
        import httpx

        http_client = httpx.Client(
            trust_env=False,
            timeout=chat_model_config.timeout,
        )
        http_async_client = httpx.AsyncClient(
            trust_env=False,
            timeout=chat_model_config.timeout,
        )
    return ChatOpenAI(
        model=getattr(chat_model_config, "model", ""),
        api_key=getattr(chat_model_config, "api_key", ""),
        base_url=getattr(chat_model_config, "api_base", ""),
        temperature=0.0,
        max_tokens=getattr(chat_model_config, "max_tokens", None),
        timeout=getattr(chat_model_config, "timeout", None),
        max_retries=getattr(chat_model_config, "retry", 2),
        http_client=http_client,
        http_async_client=http_async_client,
    )


def build_ragas_embeddings(name: str, config: Dict):
    """Build LangChain-compatible embeddings for RAGAS answer relevancy."""

    if not name:
        return None
    if config.get("isolate_process", False):
        from retrieval.embedders import IsolatedEmbedder

        return BenchmarkEmbeddings(IsolatedEmbedder(name, config))
    if name == "bge":
        from retrieval.embedders import BGEEmbedder

        return BenchmarkEmbeddings(
            BGEEmbedder(
                model_name=config.get("model_name", "BAAI/bge-m3"),
                device=config.get("device", "auto"),
                hf_mirror=config.get("hf_mirror", ""),
            )
        )
    if name == "m3e":
        from retrieval.embedders import M3EEmbedder

        return BenchmarkEmbeddings(
            M3EEmbedder(model_name=config.get("model_name", "moka-ai/m3e-large"))
        )
    raise ValueError(f"Unsupported RAGAS embedding model: {name}")


def _select_metrics(metric_names: List[str] | None):
    available = {
        "faithfulness": faithfulness,
        "answer_relevancy": answer_relevancy,
        "context_precision": context_precision,
        "context_recall": context_recall,
    }
    names = metric_names or list(available)
    unknown = [name for name in names if name not in available]
    if unknown:
        raise ValueError(f"Unsupported RAGAS metrics: {unknown}")
    return [copy.deepcopy(available[name]) for name in names]


def _write_json(path: str, payload: Dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def _external_error(exc: Exception) -> Optional[Dict]:
    status_code = getattr(exc, "status_code", None)
    response = getattr(exc, "response", None)
    if status_code is None and response is not None:
        status_code = getattr(response, "status_code", None)
    message = str(exc)
    lowered = message.lower()
    external_markers = [
        "insufficient_balance",
        "insufficient balance",
        "rate limit",
        "ratelimit",
        "unauthorized",
        "authentication",
    ]
    if status_code in {401, 402, 429} or any(marker in lowered for marker in external_markers):
        return {
            "type": type(exc).__name__,
            "status_code": status_code,
            "message": message,
        }
    return None


def _status_payload(
    *,
    rag_results: List[Dict],
    metric_names: List[str] | None,
    llm_config,
    result: Dict | None = None,
    external_errors: List[Dict] | None = None,
    provisional: bool = False,
) -> Dict:
    requested = metric_names or [
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall",
    ]
    valid_metric_count = 0
    for name in requested:
        value = (result or {}).get(name)
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            valid_metric_count += 1
    return {
        "total_samples": len(rag_results),
        "metrics_requested": requested,
        "external_errors": external_errors or [],
        "valid_metric_count": valid_metric_count,
        "judge_model": getattr(llm_config, "model", None) if llm_config is not None else None,
        "provisional": bool(provisional),
    }


def run_ragas_evaluation(
    rag_results: List[Dict],
    output_path: str,
    *,
    llm_config=None,
    embeddings=None,
    max_workers: int = 2,
    metric_names: List[str] | None = None,
    status_output_path: str | None = None,
) -> Dict:
    """
    Run RAGAS evaluation on RAG pipeline outputs.

    Args:
        rag_results: List of dicts from RAGPipeline.generate():
            {
                "query": str,
                "answer": str,
                "contexts": [str, ...],
                "context_metadata": [...],
            }
        output_path: Where to save results JSON.

    Returns:
        Dict of metric → score.
    """
    print(f"\nRunning RAGAS evaluation on {len(rag_results)} samples...")

    dataset = Dataset.from_dict(build_ragas_dataset_payload(rag_results))

    metrics = _select_metrics(metric_names)

    try:
        score = evaluate(
            dataset,
            metrics=metrics,
            llm=build_ragas_llm(llm_config),
            embeddings=embeddings,
            run_config=RunConfig(
                timeout=180,
                max_retries=3,
                max_wait=30,
                max_workers=max_workers,
            ),
        )
    except Exception as exc:
        external = _external_error(exc)
        if external is None:
            raise
        result = {
            "provisional": True,
            "error_type": external["type"],
            "error": external["message"],
        }
        _write_json(output_path, result)
        if status_output_path:
            _write_json(status_output_path, _status_payload(
                rag_results=rag_results,
                metric_names=metric_names,
                llm_config=llm_config,
                result=result,
                external_errors=[external],
                provisional=True,
            ))
        print(f"RAGAS external error; provisional metrics saved to {output_path}")
        return result

    # Convert to dict
    result = {}
    for metric_name, metric_value in score.items():
        if hasattr(metric_value, "mean"):
            result[metric_name] = float(metric_value.mean())
        else:
            result[metric_name] = float(metric_value)

    provisional = _status_payload(
        rag_results=rag_results,
        metric_names=metric_names,
        llm_config=llm_config,
        result=result,
    )["valid_metric_count"] < len(metric_names or result)
    if provisional:
        result["provisional"] = True

    _write_json(output_path, result)
    if status_output_path:
        _write_json(status_output_path, _status_payload(
            rag_results=rag_results,
            metric_names=metric_names,
            llm_config=llm_config,
            result=result,
            provisional=provisional,
        ))

    print(f"RAGAS results saved to {output_path}")
    print("\n" + "=" * 60)
    print(f"{'Metric':<30} {'Score':<10}")
    print("-" * 60)
    for metric, score_val in result.items():
        print(f"{metric:<30} {score_val:<10.4f}")
    print("=" * 60)

    return result
