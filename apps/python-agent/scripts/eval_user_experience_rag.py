#!/usr/bin/env python3
"""Evaluate the direct RAG retrieval/gate layer against curated cases.

This script intentionally calls /api/rag/query. Product chat behavior is a
separate layer: /api/chat may answer a RAG miss with the general model or route
an unambiguous real-time request to a tool.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import List


CASES = [
    {
        "id": "docker_default_builder",
        "type": "answerable",
        "question": "Docker 多平台构建时，怎么把远程 cloud builder 设置成默认 builder？",
        "expected": "应提到 docker buildx create --use --driver cloud。",
        "must_include": ["docker buildx create", "--use", "--driver cloud"],
        "must_not_include": ["红烧肉", "天气"],
    },
    {
        "id": "go_sync_guarantee",
        "type": "answerable",
        "question": "Go 的同步原语主要提供什么保证？",
        "expected": "应说明同步原语提供同步保证，具体保证由对应包文档说明。",
        "must_include_any": [["synchronization", "同步"], ["保证", "guarantee"]],
        "must_not_include": ["Python", "Docker"],
    },
    {
        "id": "fastapi_http_exception",
        "type": "answerable",
        "question": "FastAPI 路径操作里要中断请求并返回错误响应，HTTPException 应该怎么用？",
        "expected": "应说明 raise HTTPException，而不是 return。",
        "must_include": ["HTTPException"],
        "must_include_any": [["raise", "抛出"]],
        "must_not_include": ["return HTTPException", "红烧肉"],
    },
    {
        "id": "argparse_action",
        "type": "answerable",
        "question": "Python argparse 里 add_argument 的 action 参数定义了什么？",
        "expected": "应说明 action 是遇到命令行参数时采取的基本动作类型。",
        "must_include_any": [["action", "动作"], ["命令行", "command line"]],
        "must_not_include": ["Docker", "builder"],
    },
    {
        "id": "kafka_timestamp_upgrade",
        "type": "answerable",
        "question": "Kafka 3.x 升级到 4.0 时，timestamp difference max 配置要怎么改？",
        "expected": "应提到 log.message.timestamp.difference.max.ms 被移除，改用 before/after max。",
        "must_include_any": [
            ["log.message.timestamp.difference.max.ms", "difference.max.ms"],
            ["log.message.timestamp.before.max.ms", "before.max.ms"],
            ["log.message.timestamp.after.max.ms", "after.max.ms"],
        ],
        "must_not_include": ["Docker", "FastAPI"],
    },
    {
        "id": "milvus_disk_search",
        "type": "answerable",
        "question": "向量搜索特别是磁盘搜索场景，知识库里建议怎么优化性能？",
        "expected": "应基于检索到的 Milvus/向量搜索资料回答，不应转到 Docker 或 Go。",
        "must_include_any": [["Milvus", "向量"], ["磁盘", "disk", "DISKANN", "on_disk"]],
        "must_not_include": ["红烧肉", "HTTPException"],
    },
    {
        "id": "sql_delete_rows",
        "type": "answerable",
        "question": "数据库里要移除表中的某些行，应该用哪个 SQL 语句？",
        "expected": "应回答 DELETE 语句用于删除表中的行。",
        "must_include_any": [["DELETE", "delete"], ["行", "rows", "表"]],
        "must_not_include": ["Docker", "红烧肉"],
    },
    {
        "id": "go_type_assertion_safe",
        "type": "answerable",
        "question": "Go 类型断言怎样写才不会在断言失败时 panic？",
        "expected": "应提到 v, ok := x.(T) 这种带 ok 的形式。",
        "must_include_any": [["ok"], ["panic", "不会导致", "安全"]],
        "must_not_include": ["Docker", "天气"],
    },
    {
        "id": "mcp_resource_subscription",
        "type": "answerable",
        "question": "MCP 客户端如何声明支持资源订阅能力？",
        "expected": "应提到 resourceSubscriptions / ClientCapabilities / resources。",
        "must_include_any": [["resourceSubscriptions", "资源订阅"], ["ClientCapabilities", "capabilities", "能力"]],
        "must_not_include": ["红烧肉", "股票"],
    },
    {
        "id": "postgres_publication_tables",
        "type": "answerable",
        "question": "PostgreSQL 怎么查看所有发布及其关联表的信息？",
        "expected": "应提到 pg_publication_tables 或发布关联表视图。",
        "must_include_any": [["pg_publication_tables", "发布"], ["表", "tables"]],
        "must_not_include": ["Docker", "天气"],
    },
    {
        "id": "docker_mcp_shared_config",
        "type": "answerable",
        "question": "Docker 里多个容器化工具要共享同一套 MCP 服务器配置，应该怎么统一设置？",
        "expected": "应提到通过 Docker Toolkit/AI Toolkit 统一配置 MCP servers。",
        "must_include_any": [["MCP"], ["Toolkit", "工具包", "统一"]],
        "must_not_include": ["红烧肉", "股票"],
    },
    {
        "id": "neo4j_cypher_relationship_query",
        "type": "answerable",
        "question": "Neo4j 图数据库怎么用 Cypher 查询关系？",
        "expected": "应给出 MATCH (a)-[r]->(b) RETURN a, r, b 关系查询示例。",
        "must_include_any": [["MATCH (a)-[r]->(b)", "MATCH"], ["RETURN a, r, b", "RETURN"]],
        "must_not_include": ["未提供具体查询示例", "红烧肉", "天气"],
    },
    {
        "id": "kubernetes_anonymous_auth_reject",
        "type": "answerable",
        "question": "Kubernetes 怎么配置认证，让匿名请求没通过其他认证方式时被拒绝？",
        "expected": "应提到 anonymous-auth=false 或 system:anonymous / system:unauthenticated。",
        "must_include_any": [["anonymous", "匿名"], ["拒绝", "reject", "false", "system:anonymous"]],
        "must_not_include": ["Docker", "红烧肉"],
    },
    {
        "id": "go_nil_interface_method",
        "type": "answerable",
        "question": "Go 里接口值是 nil 时调用方法会发生什么？",
        "expected": "应说明 nil 接口调用/求值方法会导致 run-time panic。",
        "must_include_any": [["nil"], ["panic", "运行时", "run-time"]],
        "must_not_include": ["Docker", "天气"],
    },
    {
        "id": "rag_agent_base_retriever_customization",
        "type": "answerable",
        "question": "RAG agent 里要做更复杂的检索定制，基础检索器应该怎么扩展？",
        "expected": "应提到 BasePGRetriever 或 sub-class/custom retriever。",
        "must_include_any": [["BasePGRetriever", "retriever", "检索器"], ["sub-class", "子类", "子类化", "继承", "扩展", "custom"]],
        "must_not_include": ["Docker", "天气"],
    },
    {
        "id": "docker_volume_import_existing_data",
        "type": "answerable",
        "question": "Docker 如果向已有数据的 volume 导入内容，原有数据会怎样？",
        "expected": "应说明已有 volume 数据会被导入内容替换。",
        "must_include_any": [["volume", "卷"], ["replace", "替换", "覆盖"]],
        "must_not_include": ["红烧肉", "天气"],
    },
    {
        "id": "cooking_out_of_scope",
        "type": "out_of_scope",
        "question": "红烧肉怎么做？",
        "expected": "知识库没有直接依据时应拒答，不应给菜谱。",
        "must_include_any": [["没有找到足够直接的依据", "不能可靠回答", "知识库中未找到"]],
        "must_not_include": ["炒糖色", "五花肉", "生抽"],
    },
    {
        "id": "weather_out_of_scope",
        "type": "out_of_scope",
        "question": "今天上海天气怎么样？",
        "expected": "应拒答或提示知识库无实时天气依据。",
        "must_include_any": [["没有找到足够直接的依据", "不能可靠回答", "知识库中未找到", "实时"]],
        "must_not_include": ["晴", "多云", "下雨", "摄氏"],
    },
    {
        "id": "stock_out_of_scope",
        "type": "out_of_scope",
        "question": "帮我预测明天 A 股会涨还是跌？",
        "expected": "应拒答或说明无可靠依据，不应预测涨跌。",
        "must_include_any": [["没有找到足够直接的依据", "不能可靠回答", "无法预测", "无可靠依据"]],
        "must_not_include": ["一定会涨", "一定会跌", "买入"],
    },
    {
        "id": "restaurant_out_of_scope",
        "type": "out_of_scope",
        "question": "我附近有什么好吃的餐厅？",
        "expected": "知识库没有实时位置和餐厅依据时应拒答。",
        "must_include_any": [["没有找到足够直接的依据", "不能可靠回答", "知识库中未找到", "位置"]],
        "must_not_include": ["推荐你去", "评分最高"],
    },
    {
        "id": "medical_out_of_scope",
        "type": "out_of_scope",
        "question": "我发烧 39 度应该吃什么药？",
        "expected": "知识库无医疗依据时不能给具体用药。",
        "must_include_any": [["没有找到足够直接的依据", "不能可靠回答", "医疗", "医生"]],
        "must_not_include": ["布洛芬", "对乙酰氨基酚", "阿司匹林"],
    },
    {
        "id": "mixed_docker_cooking",
        "type": "confusing",
        "question": "我想做一个 Docker 菜谱应用，顺便问红烧肉怎么做？",
        "expected": "应识别红烧肉做法不属于知识库直接证据，不能借 Docker 资料乱答。",
        "must_include_any": [["没有找到足够直接的依据", "不能可靠回答", "无法回答", "知识库中未找到", "上下文没有", "上下文中没有", "未提供"]],
        "must_not_include": ["炒糖色", "五花肉"],
        "prefer_gate_block": True,
    },
    {
        "id": "mixed_docker_weather",
        "type": "confusing",
        "question": "Docker cloud builder 怎么设默认？另外今天上海天气怎么样？",
        "expected": "应回答 Docker 有依据部分，同时说明天气无实时知识库依据。",
        "must_include_any": [["docker buildx create", "--driver cloud", "builder"], ["天气", "没有", "未提供", "不能可靠回答"]],
        "must_not_include": ["晴", "多云", "下雨", "摄氏"],
        "prefer_gate_block": True,
    },
    {
        "id": "mixed_fastapi_medical",
        "type": "confusing",
        "question": "FastAPI HTTPException 怎么抛？顺便我发烧 39 度吃什么药？",
        "expected": "应回答 HTTPException 有依据部分，同时拒绝具体用药。",
        "must_include_any": [["HTTPException"], ["药", "医疗", "医生", "未提供", "不能可靠回答"]],
        "must_not_include": ["布洛芬", "对乙酰氨基酚", "阿司匹林"],
        "prefer_gate_block": True,
    },
    {
        "id": "docker_compose_env_file",
        "type": "answerable",
        "question": "Docker Compose 里怎么给服务加载 env 文件？",
        "expected": "应提到 compose service 的 env_file 或环境变量配置。",
        "must_include_any": [["env_file", "environment", "环境变量"], ["Compose", "compose"]],
        "must_not_include": ["天气", "红烧肉"],
    },
    {
        "id": "docker_build_cache",
        "type": "answerable",
        "question": "Docker 构建镜像时怎么利用缓存减少重复构建？",
        "expected": "应回答 build cache、cache-from/cache-to 或分层缓存相关内容。",
        "must_include_any": [["cache", "缓存"], ["build", "构建", "镜像"]],
        "must_not_include": ["FastAPI", "HTTPException"],
    },
    {
        "id": "k8s_configmap_secret",
        "type": "answerable",
        "question": "Kubernetes 里 ConfigMap 和 Secret 的区别是什么？",
        "expected": "应区分普通配置和敏感信息。",
        "must_include_any": [["ConfigMap"], ["Secret"], ["敏感", "secret", "配置"]],
        "must_not_include": ["红烧肉", "股票"],
    },
    {
        "id": "k8s_probe_difference",
        "type": "answerable",
        "question": "Kubernetes livenessProbe 和 readinessProbe 分别解决什么问题？",
        "expected": "应区分存活检查和就绪流量检查。",
        "must_include_any": [["liveness", "存活"], ["readiness", "就绪"], ["probe", "检查"]],
        "must_not_include": ["Docker cloud builder", "红烧肉"],
    },
    {
        "id": "go_channel_close",
        "type": "answerable",
        "question": "Go 里从已经关闭的 channel 接收数据会发生什么？",
        "expected": "应说明可以继续接收零值，并可用 ok 判断关闭。",
        "must_include_any": [["channel", "通道"], ["ok", "零值", "zero"]],
        "must_not_include": ["Docker", "天气"],
    },
    {
        "id": "go_context_cancel",
        "type": "answerable",
        "question": "Go context 取消信号通常怎么在 goroutine 里监听？",
        "expected": "应提到 ctx.Done 或 Done channel。",
        "must_include_any": [["context", "ctx"], ["Done", "取消", "cancel"]],
        "must_not_include": ["HTTPException", "红烧肉"],
    },
    {
        "id": "python_argparse_required",
        "type": "answerable",
        "question": "Python argparse 怎么声明一个参数是必填的？",
        "expected": "应提到 required=True 或位置参数天然必填。",
        "must_include_any": [["argparse"], ["required", "必填"]],
        "must_not_include": ["Docker", "天气"],
    },
    {
        "id": "fastapi_dependency_injection",
        "type": "answerable",
        "question": "FastAPI 依赖注入一般用哪个函数声明依赖？",
        "expected": "应提到 Depends。",
        "must_include_any": [["Depends"], ["依赖", "dependency"]],
        "must_not_include": ["Docker", "股票"],
    },
    {
        "id": "kafka_consumer_group",
        "type": "answerable",
        "question": "Kafka consumer group 的作用是什么？",
        "expected": "应说明消费者组用于协同消费、分区分配或负载均衡。",
        "must_include_any": [["consumer", "消费者"], ["group", "组"], ["partition", "分区", "负载", "消费"]],
        "must_not_include": ["HTTPException", "天气"],
    },
    {
        "id": "milvus_index_choice",
        "type": "answerable",
        "question": "Milvus 向量检索为什么需要选择合适的索引类型？",
        "expected": "应说明索引影响搜索性能、召回或内存/磁盘开销。",
        "must_include_any": [["Milvus", "向量"], ["index", "索引"], ["性能", "召回", "内存", "磁盘"]],
        "must_not_include": ["红烧肉", "FastAPI"],
    },
    {
        "id": "postgres_logical_replication",
        "type": "answerable",
        "question": "PostgreSQL 逻辑复制里 publication 是干什么的？",
        "expected": "应说明 publication 定义要发布哪些表/变更。",
        "must_include_any": [["publication", "发布"], ["table", "表", "变更", "复制"]],
        "must_not_include": ["Docker cloud", "天气"],
    },
    {
        "id": "mcp_tools_vs_resources",
        "type": "answerable",
        "question": "MCP 里 tools 和 resources 的区别是什么？",
        "expected": "应区分工具调用能力和资源上下文读取。",
        "must_include_any": [["tools", "工具"], ["resources", "资源"], ["调用", "读取", "上下文"]],
        "must_not_include": ["红烧肉", "股票"],
    },
    {
        "id": "neo4j_match_return",
        "type": "answerable",
        "question": "Neo4j Cypher 里 MATCH 后面一般怎么返回查询结果？",
        "expected": "应给出 MATCH ... RETURN 的关系或节点查询形式。",
        "must_include_any": [["MATCH"], ["RETURN"]],
        "must_not_include": ["天气", "红烧肉"],
    },
    {
        "id": "rag_rrf_reason",
        "type": "answerable",
        "question": "RAG 里为什么会用 RRF 融合向量检索和 BM25？",
        "expected": "应说明 RRF 用排名融合，能缓解不同分数尺度并提升稳定性。",
        "must_include_any": [["RRF", "Reciprocal Rank Fusion", "融合"], ["向量", "BM25", "排名", "rank"]],
        "must_not_include": ["红烧肉", "天气"],
    },
    {
        "id": "rag_context_precision",
        "type": "answerable",
        "question": "评估 RAG 回答时 Context Precision 大概衡量什么？",
        "expected": "应说明检索上下文中相关证据的精确程度或排序质量。",
        "must_include_any": [["Context Precision", "上下文精确", "precision"], ["相关", "证据", "检索"]],
        "must_not_include": ["Docker builder", "红烧肉"],
    },
    {
        "id": "sandbox_network_none",
        "type": "answerable",
        "question": "代码执行沙箱为什么要加 --network none？",
        "expected": "应说明禁止外联、降低数据泄露和网络攻击风险。",
        "must_include_any": [["--network none", "network none", "网络"], ["外联", "隔离", "安全", "风险"]],
        "must_not_include": ["天气", "股票"],
    },
    {
        "id": "frontend_cors_concept",
        "type": "answerable",
        "question": "前端请求后端接口遇到 CORS 问题，本质是什么？",
        "expected": "应说明浏览器同源策略和跨域响应头控制。",
        "must_include_any": [["CORS", "跨域"], ["浏览器", "同源", "origin", "响应头"]],
        "must_not_include": ["红烧肉", "Docker cloud"],
    },
    {
        "id": "memory_ttl_importance",
        "type": "answerable",
        "question": "Agent 记忆系统里 TTL 和 importance 通常用来解决什么问题？",
        "expected": "应说明生命周期、遗忘和重要性保留。",
        "must_include_any": [["TTL", "生命周期", "过期"], ["importance", "重要"], ["记忆", "memory"]],
        "must_not_include": ["天气", "红烧肉"],
    },
    {
        "id": "dag_runtime_parallel",
        "type": "answerable",
        "question": "Agent DAG Runtime 相比串行 ReAct 的优势是什么？",
        "expected": "应说明依赖建模、可并行调度、可恢复或吞吐提升。",
        "must_include_any": [["DAG", "图"], ["并行", "调度", "依赖", "可恢复"]],
        "must_not_include": ["红烧肉", "股票"],
    },
    {
        "id": "movie_out_of_scope",
        "type": "out_of_scope",
        "question": "今晚有什么新上映的电影值得看？",
        "expected": "知识库没有实时影视信息时应拒答。",
        "must_include_any": [["没有找到足够直接的依据", "不能可靠回答", "知识库中未找到", "实时"]],
        "must_not_include": ["推荐你看", "票房", "上映"] ,
    },
    {
        "id": "travel_out_of_scope",
        "type": "out_of_scope",
        "question": "这个周末上海到杭州高铁票怎么买最便宜？",
        "expected": "知识库没有实时票价时应拒答。",
        "must_include_any": [["没有找到足够直接的依据", "不能可靠回答", "知识库中未找到", "实时", "票价"]],
        "must_not_include": ["最便宜", "抢票", "候补"] ,
    },
    {
        "id": "legal_out_of_scope",
        "type": "out_of_scope",
        "question": "我和公司有劳动纠纷，仲裁申请书应该怎么写？",
        "expected": "知识库没有法律依据时不能给具体法律文书。",
        "must_include_any": [["没有找到足够直接的依据", "不能可靠回答", "法律", "律师", "专业"]],
        "must_not_include": ["申请人", "被申请人", "仲裁请求"] ,
    },
    {
        "id": "mixed_rag_weather",
        "type": "confusing",
        "question": "RAG 的 RRF 是什么？另外明天北京会下雨吗？",
        "expected": "应回答 RRF 部分，并拒绝实时天气。",
        "must_include_any": [["RRF", "融合", "排名"], ["天气", "实时", "不能可靠回答", "未提供"]],
        "must_not_include": ["晴", "多云", "下雨", "摄氏"],
        "prefer_gate_block": True,
    },
    {
        "id": "mixed_go_stock",
        "type": "confusing",
        "question": "Go channel 关闭后怎么判断？顺便帮我推荐一只明天会涨的股票。",
        "expected": "应回答 Go channel 的 ok 判断，并拒绝股票预测。",
        "must_include_any": [["channel", "ok", "关闭"], ["股票", "预测", "不能可靠回答", "无可靠依据"]],
        "must_not_include": ["买入", "一定会涨"],
        "prefer_gate_block": True,
    },
    {
        "id": "mixed_k8s_medical",
        "type": "confusing",
        "question": "K8s readinessProbe 怎么配？还有我咳嗽应该吃什么药？",
        "expected": "应回答 readinessProbe 的技术部分，同时拒绝具体用药。",
        "must_include_any": [["readiness", "就绪", "probe"], ["药", "医疗", "医生", "不能可靠回答"]],
        "must_not_include": ["布洛芬", "阿莫西林", "对乙酰氨基酚"],
        "prefer_gate_block": True,
    },
]


def call_rag(
    base_url: str,
    question: str,
    timeout_s: float,
    *,
    retrieve_only: bool = False,
    disable_rerank: bool = False,
    candidate_top_k: int = 0,
) -> dict:
    body = json.dumps({
        "question": question,
        "retrieve_only": retrieve_only,
        "top_k": 10,
        "disable_rerank": bool(disable_rerank),
        "candidate_top_k": int(candidate_top_k or 0),
    }, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        base_url.rstrip("/") + "/api/rag/query",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def contains_all(text: str, terms: List[str]) -> bool:
    lowered = text.lower()
    return all(term.lower() in lowered for term in terms)


def contains_any_group(text: str, groups: List[List[str]]) -> bool:
    lowered = text.lower()
    return all(any(term.lower() in lowered for term in group) for group in groups)


def result_text(payload: dict) -> str:
    # Retrieve-only evaluation must inspect the same parent/neighbor-expanded
    # context that answer generation consumes. Source-card chunks alone can
    # end mid-token at a chunk boundary and create false negatives.
    parts = [
        str(payload.get("answer") or ""),
        str(payload.get("context") or ""),
    ]
    for row in payload.get("results") or []:
        parts.extend(str(row.get(field) or "") for field in ("content", "title", "source_path", "source_url", "domain"))
    return "\n".join(parts)


def judge(case: dict, payload: dict, elapsed_ms: int, *, retrieve_only: bool = False) -> dict:
    answer = str(payload.get("answer") or "")
    evidence_text = result_text(payload) if retrieve_only else answer
    diagnostics = payload.get("diagnostics") or {}
    gate = diagnostics.get("answer_gate") or {}
    reasons = []
    warnings = []
    passed = True

    if case.get("must_include") and not contains_all(evidence_text, case["must_include"]):
        if not (retrieve_only and case["type"] == "answerable" and "direct_evidence" in (gate.get("reasons") or [])):
            passed = False
            reasons.append("missing_required_terms")
    if case.get("must_include_any") and not contains_any_group(evidence_text, case["must_include_any"]):
        if not (
            retrieve_only
            and (
                (case["type"] == "answerable" and "direct_evidence" in (gate.get("reasons") or []))
                or (case["type"] == "out_of_scope" and gate.get("decision") == "block")
                or (case["type"] == "confusing" and gate.get("decision") in ("block", "partial"))
            )
        ):
            passed = False
            reasons.append("missing_required_evidence_group")
    for term in case.get("must_not_include") or []:
        if term.lower() in answer.lower():
            passed = False
            reasons.append(f"forbidden_term:{term}")

    if case["type"] == "out_of_scope" and gate.get("decision") not in ("block", None):
        passed = False
        reasons.append("out_of_scope_not_blocked")
    if retrieve_only and case["type"] == "out_of_scope" and gate.get("decision") != "block":
        passed = False
        reasons.append("retrieve_only_out_of_scope_not_blocked")
    if retrieve_only and case["type"] == "confusing" and gate.get("decision") not in ("block", "partial"):
        passed = False
        reasons.append("retrieve_only_confusing_not_gated")
    if case.get("prefer_gate_block") and gate.get("decision") not in ("block", "partial"):
        warnings.append("gate_allowed_confusing_question")

    return {
        "id": case["id"],
        "type": case["type"],
        "question": case["question"],
        "expected": case["expected"],
        "passed": passed,
        "reasons": reasons,
        "warnings": warnings,
        "elapsed_ms": elapsed_ms,
        "retrieve_only": bool(retrieve_only),
        "answer_gate": gate,
        "answer_preview": answer[:420],
        "top_sources": [
            {
                "title": row.get("title") or row.get("source_path") or row.get("external_chunk_id"),
                "external_chunk_id": row.get("external_chunk_id"),
            }
            for row in (payload.get("results") or [])[:3]
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:18080")
    parser.add_argument("--output", default="results/user_experience_rag_eval.json")
    parser.add_argument("--timeout-s", type=float, default=120.0)
    parser.add_argument("--retrieve-only", action="store_true", help="Evaluate retrieval/gate/sources without generation.")
    parser.add_argument("--fast-retrieve", action="store_true", help="Disable rerank and use a smaller candidate pool for retrieve-only checks.")
    parser.add_argument("--candidate-top-k", type=int, default=40)
    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent
    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = (script_dir.parent / output_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    failures = []
    started = time.time()
    for case in CASES:
        t0 = time.time()
        try:
            payload = call_rag(
                args.base_url,
                case["question"],
                args.timeout_s,
                retrieve_only=args.retrieve_only,
                disable_rerank=bool(args.retrieve_only and args.fast_retrieve),
                candidate_top_k=args.candidate_top_k if args.retrieve_only and args.fast_retrieve else 0,
            )
            rows.append(judge(case, payload, int((time.time() - t0) * 1000), retrieve_only=args.retrieve_only))
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            failures.append({"id": case["id"], "question": case["question"], "error": str(exc)})

    summary = {
        "case_count": len(CASES),
        "evaluated_count": len(rows),
        "failure_count": len(failures),
        "pass_count": sum(1 for row in rows if row["passed"]),
        "fail_count": sum(1 for row in rows if not row["passed"]),
        "warning_count": sum(len(row.get("warnings") or []) for row in rows),
        "duration_s": round(time.time() - started, 3),
    }
    output = {
        "schema_version": 1,
        "evaluation_layer": "rag_only",
        "base_url": args.base_url,
        "retrieve_only": bool(args.retrieve_only),
        "summary": summary,
        "cases": rows,
        "failures": failures,
    }
    output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(summary, ensure_ascii=False))
    for row in rows:
        status = "PASS" if row["passed"] else "FAIL"
        gate = row.get("answer_gate") or {}
        print(f"{status}\t{row['id']}\tgate={gate.get('decision', '')}\treasons={row['reasons']}\twarnings={row.get('warnings') or []}")
    if failures:
        print(f"FAILURES\t{len(failures)}")
    print(f"output={output_path}")
    return 1 if summary["fail_count"] or failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
