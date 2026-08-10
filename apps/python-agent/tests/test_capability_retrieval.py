from __future__ import annotations

from internal.agent.capability_retrieval import CapabilityRetriever


def test_lexical_channel_recalls_direct_and_compound_capabilities():
    retriever = CapabilityRetriever(top_k=4)
    direct = retriever.retrieve("联网搜索杭州今天的天气")
    compound = retriever.retrieve("查我的知识库，再去官网核实最新版")

    assert direct[0].route == "web"
    assert direct[0].channel == "keyword"
    assert {item.route for item in compound} >= {"rag", "web"}


def test_embedding_channel_can_recall_semantic_candidate_without_keyword_hit():
    vectors = {
        "帮我处理刚才提到的事情": [1.0, 0.0],
        "解释 比较 分析 总结 写作 讨论 学习计划 怎么算": [0.0, 1.0],
        "知识库 文档 资料 附件 论文库 基于我的文件 内部材料": [1.0, 0.0],
    }

    def embed(text: str):
        return vectors.get(text, [0.0, 0.0])

    candidates = CapabilityRetriever(
        query_embed_fn=embed,
        document_embed_fn=embed,
        top_k=2,
        minimum_score=0.5,
    ).retrieve("帮我处理刚才提到的事情")

    assert candidates[0].route == "rag"
    assert candidates[0].channel == "embedding"


def test_empty_or_unmatched_query_keeps_global_planner_fallback_available():
    retriever = CapabilityRetriever(minimum_score=0.9)
    assert retriever.retrieve("") == []
    assert retriever.retrieve("嗯") == []
