"""
RAG pipeline — retrieve chunks, then generate answer with an LLM.
"""

from typing import List, Dict, Optional
from openai import OpenAI

from .context import build_contexts


class RAGPipeline:
    """
    End-to-end RAG: given a query, retrieve relevant chunks,
    then use an LLM to generate an answer grounded in those chunks.
    """

    def __init__(
        self,
        retriever,
        llm_client: OpenAI,
        model: str,
        api_base: str,
        top_k: int = 3,
        chunks: Optional[List[Dict]] = None,
        context_mode: str = "topk",
        neighbor_window: int = 1,
        max_context_chars: int = 12000,
    ):
        """
        Args:
            retriever: A retriever with .search(query, top_k) method.
            llm_client: OpenAI-compatible client.
            model: Model endpoint ID or name.
            api_base: API base URL.
            top_k: Number of chunks to include in context.
            chunks: Full chunk corpus, required for doc_window context expansion.
            context_mode: topk or doc_window.
        """
        self._retriever = retriever
        self._client = llm_client
        self._model = model
        self._api_base = api_base
        self._top_k = top_k
        self._chunks = chunks or []
        self._context_mode = context_mode
        self._neighbor_window = neighbor_window
        self._max_context_chars = max_context_chars

    def generate(self, query: str) -> Dict:
        """
        Run RAG: retrieve → generate.

        Args:
            query: User query.

        Returns:
            {
                "query": str,
                "answer": str,
                "contexts": [chunk_text, ...],
                "context_metadata": [{chunk_id, doc_id, ...}, ...],
            }
        """
        # Retrieve
        results = self._retriever.search(query, top_k=self._top_k)
        contexts, context_metadata = build_contexts(
            results,
            self._chunks,
            mode=self._context_mode,
            neighbor_window=self._neighbor_window,
            max_context_chars=self._max_context_chars,
        )

        # Build prompt
        context_text = "\n\n".join([f"[{i+1}] {c}" for i, c in enumerate(contexts)])

        system_prompt = (
            "你是一个技术问答助手。请根据提供的参考文档内容，准确回答用户的问题。\n"
            "如果参考文档中没有足够信息来回答问题，请如实告知，不要编造。\n"
            "回答时请引用对应的文档编号，例如 [1]、[2]。"
        )

        user_prompt = f"参考文档：\n{context_text}\n\n问题：{query}"

        # Generate
        response = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.3,
            max_tokens=1024,
        )

        answer = response.choices[0].message.content

        return {
            "query": query,
            "answer": answer,
            "contexts": contexts,
            "context_metadata": context_metadata,
        }
