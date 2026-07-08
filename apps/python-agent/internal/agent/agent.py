# agent — Python 版统一智能体：对齐主分支 Go 版的路由与响应结构
import hashlib
import json
import logging
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from config.config import APIConfig
from internal.agent.subagents import SubAgentTask, default_subagents
from internal.infra.infra import Infrastructure
from internal.llm.llm import Client as LLMClient, Message
from internal.memory.guard import filter_memory_kvs, inspect_memory_content
from internal.memory.memory import LongTerm, Preference, ShortTerm
from internal.promptctx.promptctx import (
    ContextQuery,
    PlannerSnapshot,
    StepObservation,
    TaskMemBuffer,
    ToolCallTrace,
    ToolStateTracker,
    build_default_assembler,
)
from internal.rag.rag import Engine as RAGEngine
from internal.runtime import build_replan
from internal.runtime.runtime import RuntimePhase, RuntimeState
from internal.tools.tools import Tool, ToolExecutor, default_tools, new_mcp_tool

logger = logging.getLogger(__name__)


class StepType:
    THOUGHT = "Thought"
    ACTION = "Action"
    OBSERVATION = "Observation"
    FINAL_ANSWER = "Final Answer"


@dataclass
class ReActStep:
    type: str
    content: str
    tool: str = ""
    params: Optional[Dict[str, str]] = None


@dataclass
class ChatOptions:
    use_rag: bool = False
    selected_tools: Optional[List[str]] = None
    explicit: bool = False
    user_id: str = "default_user"
    skip_memory_update: bool = False


@dataclass
class Response:
    query: str
    answer: str = ""
    mode: str = "chat"
    steps: List[ReActStep] = field(default_factory=list)
    tool_call: Optional[Dict[str, Any]] = None
    search_results: List[dict] = field(default_factory=list)
    rag_diagnostics: Dict[str, Any] = field(default_factory=dict)
    task: Optional[dict] = None
    extracted_info: str = ""
    short_term_count: int = 0
    long_term_count: int = 0
    preferences: Dict[str, str] = field(default_factory=dict)
    interrupted: bool = False


# 工具关键字触发表（与 main 分支保持一致）
_TOOL_TRIGGERS = [
    ("当前时间", "get_time"),
    ("现在时间", "get_time"),
    ("现在几点", "get_time"),
    ("几点", "get_time"),
    ("几号", "get_time"),
    ("日期", "get_time"),
    ("时间", "get_time"),
    ("天气", "get_weather"),
    ("温度", "get_weather"),
    ("搜索", "search_web"),
    ("查找", "search_web"),
    ("联网", "search_web"),
    ("写文档", "write_document"),
    ("保存文档", "write_document"),
    ("生成文档", "write_document"),
    ("列出文档", "list_documents"),
    ("文档列表", "list_documents"),
    ("读取文档", "read_document"),
    ("查看文档", "read_document"),
    ("文档内容", "read_document"),
    ("文档入库", "ingest_document"),
    ("索引文档", "ingest_document"),
    ("ingest_document", "ingest_document"),
    ("write_document", "write_document"),
    ("list_documents", "list_documents"),
    ("read_document", "read_document"),
    ("知识", "rag_search"),
    ("文档", "rag_search"),
    ("执行命令", "exec_command"),
    ("运行命令", "exec_command"),
    ("终端命令", "exec_command"),
    ("exec", "exec_command"),
]

_DIRECT_TOOL_NAMES = {"get_time", "get_weather", "search_web", "exec_command"}
_DOCUMENT_TOOL_NAMES = {"write_document", "list_documents", "read_document", "ingest_document"}
_DIRECT_TOOL_NAMES.update(_DOCUMENT_TOOL_NAMES)
_MEMORY_WRITE_MARKERS = (
    "记住",
    "帮我记",
    "请记",
    "以后",
    "我的偏好",
    "我偏好",
    "我喜欢",
    "我爱",
    "我叫",
    "我是",
    "我的名字",
)
_QUESTION_MARKERS = ("?", "？", "什么", "多少", "哪", "吗", "如何", "怎么", "为什么")
_IDENTITY_PREFERENCE_KEYS = {
    "AI名称",
    "AI模型类型",
    "创造公司",
    "创建公司",
    "模型版本",
    "模型类型",
    "名称",
    "知识截止日期",
    "知识更新截止日期",
    "上下文长度",
    "收费模式",
    "支持功能",
    "支持上传的文件类型",
    "实时显示时间功能",
    "联网搜索",
    "搜索主题",
    "搜索关键词",
    "不查看历史记忆",
}
_INTERNAL_PREFERENCE_VALUE_MARKERS = (
    "原任务ID:",
    "原任务状态:",
    "重规划原因:",
    "重规划动作:",
    "避免重复工具:",
)
_IDENTITY_QUERY_MARKERS = (
    "你是谁",
    "你是啥",
    "你是什么",
    "你叫什么",
    "是不是mock",
    "是不是 mock",
    "是mock吗",
    "是 mock 吗",
)
_IDENTITY_MODEL_MARKERS = (
    "当前模型",
    "调用的是哪个模型",
    "用的是哪个模型",
    "用的什么模型",
    "现在调用的是哪个模型",
    "你用的是",
    "你调用的是",
    "你现在是",
    "provider",
    "模型配置",
)


class UnifiedAgent:
    def __init__(self, cfg: APIConfig, inf: Infrastructure):
        self.cfg = cfg
        self.inf = inf
        self.llm = LLMClient(cfg)
        self.user_id = "default_user"
        self._profiles: Dict[str, Dict[str, Any]] = {}
        self.stm = ShortTerm(cfg.short_term_max_turns)
        self.ltm = LongTerm(cfg, inf, self.user_id)
        self.preference = Preference(self.user_id, inf)
        self.rag = RAGEngine(cfg, inf, self.llm)
        self.tool_executor = ToolExecutor(default_tools(cfg))
        self._register_document_tools()
        self.max_iterations = cfg.max_iterations
        self.max_retries = cfg.max_retries
        self._cancel_event = threading.Event()
        self._memory_lock = threading.Lock()
        self._runtime_lock = threading.RLock()
        self._runtime_state: Optional[RuntimeState] = None
        self._task_mem = TaskMemBuffer(max_items=20)
        self._tool_tracker = ToolStateTracker(max_items=10)
        self.subagents = default_subagents(self)

        self.ltm.set_embed_fn(self.llm.embed)
        self.ltm.set_query_embed_fn(lambda text: self.llm.embed(text, purpose="query"))
        self.rag.set_generate_fn(self._llm_generate)
        self.ltm.load_from_storage()
        self._context_assembler = build_default_assembler(
            preference_provider=lambda _user_id: self._profile_preferences(),
            recall_fn=lambda text, top_k: self.ltm.recall_lexical(text, top_k),
            tool_provider=lambda: self.tool_executor._tool_map,
            planner_provider=self._planner_snapshot,
            task_mem=self._task_mem,
            tool_tracker=self._tool_tracker,
        )

        logger.info("✅ UnifiedAgent 初始化完成")

    def _normalize_user_id(self, user_id: str = "") -> str:
        cleaned = re.sub(r"[^A-Za-z0-9_.@-]", "_", str(user_id or "").strip())
        return cleaned[:64] or "default_user"

    def _ensure_user_context(self, user_id: str = "") -> str:
        target = self._normalize_user_id(user_id)
        current = getattr(self, "user_id", "default_user")
        if target == current:
            return target

        if hasattr(self, "stm") and hasattr(self, "ltm") and hasattr(self, "preference"):
            self._profiles[current] = {
                "stm": self.stm,
                "ltm": self.ltm,
                "preference": self.preference,
            }

        profile = self._profiles.get(target)
        if profile is None:
            ltm = LongTerm(self.cfg, self.inf, target)
            ltm.set_embed_fn(self.llm.embed)
            ltm.set_query_embed_fn(lambda text: self.llm.embed(text, purpose="query"))
            ltm.load_from_storage()
            profile = {
                "stm": ShortTerm(self.cfg.short_term_max_turns),
                "ltm": ltm,
                "preference": Preference(target, self.inf),
            }
            self._profiles[target] = profile

        self.user_id = target
        self.stm = profile["stm"]
        self.ltm = profile["ltm"]
        self.preference = profile["preference"]
        return target

    def _save_chat_history(self, role: str, content: str, user_id: str):
        try:
            self.inf.save_chat_history(role, content, user_id)
        except TypeError:
            self.inf.save_chat_history(role, content)

    def _llm_generate(self, system_prompt: str, user_msg: str) -> str:
        return self.llm.chat([Message(role="user", content=user_msg)], system_prompt=system_prompt)

    def cancel(self):
        self._cancel_event.set()

    def _reset_cancel(self):
        self._cancel_event.clear()

    def process(self, query: str) -> Response:
        return self.process_with_options(query, ChatOptions(explicit=False))

    def resume_from_snapshot(self, snapshot: Dict[str, Any], instruction: str = "", opts: Optional[ChatOptions] = None) -> Response:
        state = (snapshot or {}).get("state") or {}
        task_id = (snapshot or {}).get("task_id") or state.get("task_id", "")
        original_query = state.get("query", "")
        status = state.get("status", "saved")
        mode = state.get("mode") or state.get("response_mode") or "chat"
        timeline = []
        for event in state.get("events") or []:
            label = event.get("name") or event.get("event", "event")
            tool = f" ({event.get('tool')})" if event.get("tool") else ""
            timeline.append(f"- {label}{tool}")
        if not timeline:
            for step in state.get("steps") or []:
                label = step.get("content") or step.get("type", "step")
                tool = f" ({step.get('tool')})" if step.get("tool") else ""
                timeline.append(f"- {label}{tool}")
        replan = build_replan(snapshot, instruction, self.cfg)
        replan_lines = "\n".join(f"- {action}" for action in replan.get("actions", [])) or "（无）"
        avoid_tools = "、".join(replan.get("avoid_tools", [])) or "（无）"
        resume_query = f"""继续执行历史任务，不要重复已完成且有副作用的工具调用。

原任务ID: {task_id}
原任务状态: {status}
原任务模式: {mode}
原始请求: {original_query or '（无）'}
已完成步骤:
{chr(10).join(timeline) if timeline else '（无）'}
重规划原因: {replan.get('reason', 'resume')}
重规划动作:
{replan_lines}
避免重复工具: {avoid_tools}

继续要求: {instruction.strip() or '从中断处继续，并给出当前可完成的结果。'}"""
        resume_opts = opts or ChatOptions(explicit=True)
        resume_opts.skip_memory_update = True
        resp = self.process_with_options(resume_query, resume_opts)
        public_instruction = instruction.strip() or "从中断处继续，并给出当前可完成的结果。"
        resp.query = f"继续任务 {task_id or 'snapshot'}：{public_instruction}"
        if self._looks_like_resume_echo(resp.answer):
            resp.answer = "已根据任务快照继续执行，并保留重规划结果。"
        if isinstance(getattr(resp, "task", None), dict):
            resp.task["replan"] = replan
            resp.task["resume_query"] = resp.query
        return resp

    def process_with_options(self, query: str, opts: ChatOptions) -> Response:
        user_id = self._ensure_user_context(getattr(opts, "user_id", "default_user"))
        self._reset_cancel()
        resp = Response(query=query)
        runtime = self._start_runtime(query)
        self.stm.add("user", query)
        self._save_chat_history("user", query, user_id)

        # 偏好提取统一在异步线程做（避免主线程阻塞 + 重复提取）
        if not opts.skip_memory_update:
            self._async_update_memory(query, resp)

        hist_msgs = self._build_history_messages(query)

        if self._cancel_event.is_set():
            resp.interrupted = True
            resp.answer = "[已中断] 请求在开始前被取消"
            runtime.interrupt()
            resp.task = runtime.snapshot()
            self._save_runtime_snapshot(runtime, resp)
            return resp

        try:
            if opts.explicit:
                if opts.selected_tools:
                    filtered = self._filter_tools(opts.selected_tools)
                    if self._need_react_from_tools(filtered):
                        resp.mode = "react"
                        self._activate_runtime(runtime, resp.mode)
                        mem_prefix = self._assemble_runtime_context_prefix(query, resp.mode, runtime.task_id)
                        resp.answer, resp.steps, resp.task = self._run_react_with_tools(query, filtered, mem_prefix, hist_msgs)
                    else:
                        resp.mode = "tool"
                        self._activate_runtime(runtime, resp.mode)
                        mem_prefix = self._assemble_runtime_context_prefix(query, resp.mode, runtime.task_id)
                        resp.answer, resp.tool_call = self._run_tool_from_set(query, filtered, mem_prefix, hist_msgs)
                elif self._need_subagents(query):
                    resp.mode = "subagents"
                    self._activate_runtime(runtime, resp.mode)
                    resp.answer, resp.steps = self._run_subagents(query, runtime.task_id)
                elif self._need_direct_tool(query):
                    resp.mode = "tool"
                    self._activate_runtime(runtime, resp.mode)
                    mem_prefix = self._assemble_runtime_context_prefix(query, resp.mode, runtime.task_id)
                    resp.answer, resp.tool_call = self._run_tool_from_set(
                        query,
                        self._direct_tools_map(),
                        mem_prefix,
                        hist_msgs,
                    )
                elif opts.use_rag and self.rag.loaded and not self._is_identity_question(query):
                    resp.mode = "rag"
                    self._activate_runtime(runtime, resp.mode)
                    resp.answer, resp.search_results = self.rag.query(query)
                    resp.rag_diagnostics = self.rag.diagnostics() if hasattr(self.rag, "diagnostics") else {}
                elif self._is_identity_question(query):
                    resp.mode = "chat"
                    self._activate_runtime(runtime, resp.mode)
                    resp.answer = self._identity_answer(query)
                else:
                    resp.mode = "chat"
                    self._activate_runtime(runtime, resp.mode)
                    mem_prefix = self._assemble_runtime_context_prefix(query, resp.mode, runtime.task_id)
                    resp.answer = self._chat_response(mem_prefix, hist_msgs)
            else:
                if self._need_subagents(query):
                    resp.mode = "subagents"
                    self._activate_runtime(runtime, resp.mode)
                    resp.answer, resp.steps = self._run_subagents(query, runtime.task_id)
                elif self._need_document_tool(query):
                    resp.mode = "tool"
                    self._activate_runtime(runtime, resp.mode)
                    mem_prefix = self._assemble_runtime_context_prefix(query, resp.mode, runtime.task_id)
                    resp.answer, resp.tool_call = self._run_tool_from_set(query, self.tool_executor._tool_map, mem_prefix, hist_msgs)
                elif self._need_react(query):
                    resp.mode = "react"
                    self._activate_runtime(runtime, resp.mode)
                    mem_prefix = self._assemble_runtime_context_prefix(query, resp.mode, runtime.task_id)
                    resp.answer, resp.steps, resp.task = self._run_react_with_tools(query, self.tool_executor._tool_map, mem_prefix, hist_msgs)
                elif self._need_tool(query):
                    resp.mode = "tool"
                    self._activate_runtime(runtime, resp.mode)
                    mem_prefix = self._assemble_runtime_context_prefix(query, resp.mode, runtime.task_id)
                    resp.answer, resp.tool_call = self._run_tool_from_set(query, self.tool_executor._tool_map, mem_prefix, hist_msgs)
                elif self._need_rag(query):
                    resp.mode = "rag"
                    self._activate_runtime(runtime, resp.mode)
                    resp.answer, resp.search_results = self.rag.query(query)
                    resp.rag_diagnostics = self.rag.diagnostics() if hasattr(self.rag, "diagnostics") else {}
                elif self._is_identity_question(query):
                    resp.mode = "chat"
                    self._activate_runtime(runtime, resp.mode)
                    resp.answer = self._identity_answer(query)
                else:
                    resp.mode = "chat"
                    self._activate_runtime(runtime, resp.mode)
                    mem_prefix = self._assemble_runtime_context_prefix(query, resp.mode, runtime.task_id)
                    resp.answer = self._chat_response(mem_prefix, hist_msgs)
        except Exception as e:
            runtime.fail(str(e))
            resp.task = runtime.snapshot()
            self._save_runtime_snapshot(runtime, resp)
            raise

        if self._cancel_event.is_set():
            resp.interrupted = True
            runtime.interrupt()
        elif runtime.status.value not in {"failed", "interrupted"}:
            runtime.complete()

        self.stm.add("assistant", resp.answer)
        self._save_chat_history("assistant", resp.answer, user_id)
        threading.Thread(target=self._maybe_consolidate_memory, daemon=True).start()

        self.inf.publish_event("agent.chat", json.dumps({"query": query, "mode": resp.mode}, ensure_ascii=False))
        if isinstance(resp.task, dict):
            resp.task.setdefault("runtime", runtime.snapshot())
        else:
            resp.task = runtime.snapshot()
        self._save_runtime_snapshot(runtime, resp)
        resp.short_term_count = self.stm.count()
        resp.long_term_count = len(self.ltm.items)
        resp.preferences = self._profile_preferences()
        return resp

    def route(self, user_input: str, use_rag: bool = False) -> str:
        return self.process_with_options(user_input, ChatOptions(use_rag=use_rag, explicit=False)).answer

    def get_tools(self) -> List[Dict[str, Any]]:
        return self.tool_executor.get_tool_descriptions()

    def add_tool(self, tool: Tool):
        self.tool_executor.add_tool(tool)

    def register_mcp_tool(self, name: str, description: str, params: List[Dict[str, str]], func):
        self.add_tool(new_mcp_tool(name, description, params, func))

    def rag_ingest(self, document: str, *, title: str = "Uploaded Document", source_path: str = "upload") -> int:
        return self.rag.ingest(document, title=title, source_path=source_path)

    def rag_query(self, question: str) -> tuple:
        return self.rag.query(question)

    def _register_document_tools(self):
        for tool in self._document_tools():
            self.add_tool(tool)

    def _document_tools(self) -> List[Tool]:
        return [
            Tool(
                name="write_document",
                description="将 Markdown 文档写入本地 RAG 文档库，可用于保存报告、总结或研究结果。",
                params=[
                    {"name": "title", "type": "string", "description": "文档标题"},
                    {"name": "content_md", "type": "string", "description": "Markdown 正文"},
                    {"name": "source", "type": "string", "description": "来源标识，默认 agent_document"},
                ],
                func=self._tool_write_document,
            ),
            Tool(
                name="list_documents",
                description="列出本地 RAG 文档库中的文档。",
                params=[{"name": "limit", "type": "integer", "description": "返回数量上限"}],
                func=self._tool_list_documents,
            ),
            Tool(
                name="read_document",
                description="读取本地 RAG 文档库中的指定文档内容。",
                params=[
                    {"name": "document_id", "type": "string", "description": "文档 ID"},
                    {"name": "max_chunks", "type": "integer", "description": "最多读取的切片数量"},
                ],
                func=self._tool_read_document,
            ),
            Tool(
                name="ingest_document",
                description="将传入文本写入 RAG 索引；也可检查指定文档是否已入库。",
                params=[
                    {"name": "document_id", "type": "string", "description": "已有文档 ID"},
                    {"name": "title", "type": "string", "description": "文档标题"},
                    {"name": "content_md", "type": "string", "description": "Markdown 正文"},
                ],
                func=self._tool_ingest_document,
            ),
        ]

    def _tool_list_documents(self, args: Dict[str, Any]) -> str:
        limit = self._bounded_int(args.get("limit"), 10, 1, 50)
        if hasattr(self.inf, "list_documents"):
            docs = self.inf.list_documents(limit=limit)
        elif hasattr(self.inf, "list_rag_documents"):
            docs = self.inf.list_rag_documents(limit=limit)
        else:
            docs = self.inf.list_uploaded_documents(limit=limit)
        return self._json_tool_payload({"documents": docs, "count": len(docs)})

    def _tool_read_document(self, args: Dict[str, Any]) -> str:
        doc_id = str(args.get("document_id") or args.get("doc_id") or "").strip()
        if not doc_id:
            return self._json_tool_payload({"success": False, "error": "document_id 不能为空"})
        if hasattr(self.inf, "get_document"):
            try:
                data = self.inf.get_document(doc_id)
                document = data.get("document") or {}
                version = data.get("version") or {}
                return self._json_tool_payload({
                    "success": True,
                    "document_id": document.get("id") or doc_id,
                    "title": document.get("title") or "Document",
                    "content": version.get("content_md") or "",
                    "document": document,
                    "version": version,
                })
            except Exception:
                pass
        max_chunks = self._bounded_int(args.get("max_chunks"), 20, 1, 100)
        rows = self.inf.load_rag_chunks_by_doc_ids([doc_id], limit=max_chunks) if hasattr(self.inf, "load_rag_chunks_by_doc_ids") else []
        if not rows:
            return self._json_tool_payload({"success": False, "document_id": doc_id, "error": "未找到文档"})
        chunks = [
            {
                "chunk_idx": int(row.get("chunk_idx") or 0),
                "content": row.get("content", ""),
                "external_chunk_id": row.get("external_chunk_id", ""),
            }
            for row in rows
        ]
        content = "\n\n".join(item["content"] for item in chunks if item["content"])
        return self._json_tool_payload({
            "success": True,
            "document_id": doc_id,
            "title": rows[0].get("title") or "Document",
            "chunk_count": len(chunks),
            "content": content,
            "chunks": chunks,
        })

    def _tool_write_document(self, args: Dict[str, Any]) -> str:
        title = str(args.get("title") or "Agent Document").strip() or "Agent Document"
        content = str(args.get("content_md") or args.get("content") or "").strip()
        if hasattr(self.inf, "write_document"):
            try:
                data = self.inf.write_document(
                    document_id=str(args.get("document_id") or "").strip(),
                    title=title,
                    doc_type=str(args.get("doc_type") or "note").strip() or "note",
                    source=str(args.get("source") or "agent_generated").strip() or "agent_generated",
                    created_by=str(args.get("created_by") or "agent").strip() or "agent",
                    content_md=content,
                    summary=str(args.get("summary") or ""),
                    metadata=args.get("metadata") if isinstance(args.get("metadata"), dict) else {},
                )
                data["success"] = True
                return self._json_tool_payload(data)
            except Exception as e:
                return self._json_tool_payload({"success": False, "error": str(e)})
        source = str(args.get("source") or "agent_document").strip() or "agent_document"
        return self._ingest_document_content(title, content, source)

    def _tool_ingest_document(self, args: Dict[str, Any]) -> str:
        content = str(args.get("content_md") or args.get("content") or "").strip()
        title = str(args.get("title") or "Agent Document").strip() or "Agent Document"
        if content:
            return self._ingest_document_content(title, content, str(args.get("source") or "agent_document"))
        doc_id = str(args.get("document_id") or args.get("doc_id") or "").strip()
        if not doc_id:
            return self._json_tool_payload({"success": False, "error": "请提供 document_id 或 content_md"})
        if hasattr(self.inf, "get_document") or hasattr(self.inf, "get_document_version"):
            try:
                version_id = str(args.get("version_id") or "").strip()
                if version_id and hasattr(self.inf, "get_document_version"):
                    version = self.inf.get_document_version(version_id)
                else:
                    data = self.inf.get_document(doc_id)
                    version = data.get("version") or {}
                chunk_count = self.rag_ingest(
                    version.get("content_md") or "",
                    title=title,
                    source_path=f"document:{doc_id}",
                )
                return self._json_tool_payload({
                    "success": chunk_count > 0,
                    "document_id": doc_id or version.get("document_id", ""),
                    "version_id": version.get("id") or version_id,
                    "chunk_count": chunk_count,
                })
            except Exception as e:
                return self._json_tool_payload({"success": False, "document_id": doc_id, "error": str(e)})
        rows = self.inf.load_rag_chunks_by_doc_ids([doc_id], limit=100) if hasattr(self.inf, "load_rag_chunks_by_doc_ids") else []
        return self._json_tool_payload({
            "success": bool(rows),
            "document_id": doc_id,
            "status": "already_indexed" if rows else "not_found",
            "chunk_count": len(rows),
        })

    def _ingest_document_content(self, title: str, content: str, source: str = "agent_document") -> str:
        if not content:
            return self._json_tool_payload({"success": False, "error": "content_md 不能为空"})
        chunk_count = self.rag_ingest(content, title=title, source_path=source or "agent_document")
        doc_id = hashlib.sha256(content.encode("utf-8")).hexdigest()[:16] if chunk_count > 0 else ""
        return self._json_tool_payload({
            "success": chunk_count > 0,
            "document_id": doc_id,
            "title": title,
            "source_path": source or "agent_document",
            "chunk_count": chunk_count,
        })

    def _bounded_int(self, value: Any, default: int, lower: int, upper: int) -> int:
        try:
            parsed = int(value)
        except (TypeError, ValueError):
            parsed = default
        return min(max(parsed, lower), upper)

    def _json_tool_payload(self, payload: Dict[str, Any]) -> str:
        return json.dumps(payload, ensure_ascii=False, indent=2, default=str)

    # ── Memory / Prompt 拼装 ────────────────────────────────────────────────

    def _build_memory_system_prefix(self, query: str = "") -> str:
        parts: List[str] = []
        prefs = self._profile_preferences()
        if prefs:
            parts.append(f"用户偏好: {json.dumps(prefs, ensure_ascii=False)}")
        memories = self.ltm.recall_lexical(query, self.cfg.long_term_top_k) if query else []
        if memories:
            parts.append("相关记忆:\n" + "\n".join(f"- {m.content}" for m in memories))
        return "\n".join(parts)

    def _assemble_runtime_context_prefix(self, query: str, mode: str, task_id: str = "") -> str:
        assembler = getattr(self, "_context_assembler", None)
        if not assembler:
            return self._build_memory_system_prefix(query)
        rendered = assembler.assemble(
            ContextQuery(
                text=query,
                mode=mode,
                task_id=task_id,
                user_id=getattr(self, "user_id", "default_user"),
            )
        ).render()
        return rendered or self._build_memory_system_prefix(query)

    def _profile_preferences(self) -> Dict[str, str]:
        return self._public_preferences(self.preference.get_all())

    def _public_preferences(self, prefs: Dict[str, str]) -> Dict[str, str]:
        return {
            key: value
            for key, value in (prefs or {}).items()
            if key not in _IDENTITY_PREFERENCE_KEYS and not self._looks_internal_preference_value(value)
        }

    def _looks_internal_preference_value(self, value: Any) -> bool:
        text = str(value or "")
        return any(marker in text for marker in _INTERNAL_PREFERENCE_VALUE_MARKERS)

    def _looks_like_resume_echo(self, answer: str) -> bool:
        text = str(answer or "")
        return "继续执行历史任务" in text and "原任务ID:" in text and "重规划动作:" in text

    def _start_runtime(self, query: str) -> RuntimeState:
        runtime = RuntimeState(task_id=f"task_{int(time.time() * 1000)}", query=query)
        if not hasattr(self, "_runtime_lock"):
            self._runtime_lock = threading.RLock()
        if not hasattr(self, "_task_mem"):
            self._task_mem = TaskMemBuffer(max_items=20)
        if not hasattr(self, "_tool_tracker"):
            self._tool_tracker = ToolStateTracker(max_items=10)
        with self._runtime_lock:
            self._runtime_state = runtime
            self._task_mem.reset()
        return runtime

    def _activate_runtime(self, runtime: RuntimeState, mode: str):
        if runtime.status.value == "created":
            runtime.start(mode)
        else:
            runtime.mode = mode

    def _planner_snapshot(self) -> Optional[PlannerSnapshot]:
        with self._runtime_lock:
            runtime = self._runtime_state
        if not runtime:
            return None
        return PlannerSnapshot(
            task_id=runtime.task_id,
            query=runtime.query,
            status=runtime.status.value,
            phase=runtime.phase.value,
            total_steps=runtime.total_steps,
            current_step=runtime.current_step,
            interrupted_at=runtime.interrupted_at,
        )

    def _build_history_messages(self, query: str) -> List[Message]:
        msgs = [Message(role=m["role"], content=m["content"]) for m in self.stm.get()]
        if not msgs or msgs[-1].content != query:
            msgs.append(Message(role="user", content=query))
        return msgs

    def _chat_response(self, mem_prefix: str, hist_msgs: List[Message]) -> str:
        system_prompt = self._identity_system_prompt() + "\n\n你是一个简洁的AI助手。结合你掌握的用户信息，使回答更个性化。"
        if mem_prefix:
            system_prompt = mem_prefix + "\n\n" + system_prompt
        return self.llm.chat(hist_msgs, system_prompt=system_prompt)

    def _identity_system_prompt(self) -> str:
        provider = getattr(self.cfg, "llm_provider", "") or "unknown"
        model = getattr(self.cfg, "llm_model", "") or "unknown"
        return (
            f"当前运行模型配置：provider={provider}, model={model}。"
            "当用户询问你是谁、是否为 mock、由谁提供或当前模型是什么时，"
            "必须依据当前运行模型配置回答；不要使用用户偏好、长期记忆或历史对话中的模型名称覆盖当前身份。"
        )

    def _identity_answer(self, query: str = "") -> str:
        provider = getattr(self.cfg, "llm_provider", "") or "unknown"
        model = getattr(self.cfg, "llm_model", "") or "unknown"
        if self._wants_model_identity_detail(query):
            return f"我是 AGI-saber Agent 助手，当前对话模型是 {model}，提供方是 {provider}，不是 mock。"
        return "我是 AGI-saber Agent 助手，可以帮你做知识库问答、工具调用和任务执行。"

    # ── 路由判断 ────────────────────────────────────────────────────────────

    def _need_tool(self, query: str) -> bool:
        q = query.lower()
        return any(trigger in q for trigger, _ in _TOOL_TRIGGERS)

    def _need_direct_tool(self, query: str) -> bool:
        tool_name = self._detect_tool(query, self.tool_executor._tool_map)
        return tool_name in _DIRECT_TOOL_NAMES

    def _need_document_tool(self, query: str) -> bool:
        tool_name = self._detect_tool(query, self.tool_executor._tool_map)
        return tool_name in _DOCUMENT_TOOL_NAMES

    def _need_rag(self, query: str) -> bool:
        return (
            self.rag.loaded
            and not self._is_identity_question(query)
            and not self._should_write_memory(query)
            and not self._need_tool(query)
            and not self._need_react(query)
        )

    def _is_identity_question(self, query: str) -> bool:
        text = re.sub(r"\s+", " ", (query or "").strip().lower())
        if not text:
            return False
        compact = text.replace(" ", "")
        if any(marker in text or marker.replace(" ", "") in compact for marker in _IDENTITY_QUERY_MARKERS):
            return True
        if any(marker in text or marker.replace(" ", "") in compact for marker in _IDENTITY_MODEL_MARKERS):
            return True
        asks_self = any(marker in compact for marker in ("你", "当前", "现在", "正在", "调用"))
        asks_model = any(marker in compact for marker in ("模型", "llm", "mock", "mimo", "deepseek", "provider"))
        return asks_self and asks_model

    def _wants_model_identity_detail(self, query: str) -> bool:
        text = re.sub(r"\s+", " ", (query or "").strip().lower())
        compact = text.replace(" ", "")
        return any(marker in text or marker.replace(" ", "") in compact for marker in _IDENTITY_MODEL_MARKERS) or any(
            marker in compact for marker in ("模型", "llm", "mock", "mimo", "deepseek", "provider")
        )

    def _need_react(self, query: str) -> bool:
        q = query.lower()
        seen = set()
        for trigger, tool_name in _TOOL_TRIGGERS:
            if trigger in q:
                seen.add(tool_name)
        # 命中两类及以上工具或显式包含"总结/汇总"等汇总语义时进 ReAct
        return len(seen) >= 2 or any(k in q for k in ["总结", "汇总", "分析"]) and seen

    def _need_react_from_tools(self, tools_map: Dict[str, Tool]) -> bool:
        return len(tools_map) > 1

    def _need_subagents(self, query: str) -> bool:
        compact = re.sub(r"\s+", "", (query or "").strip().lower())
        return any(
            marker in compact
            for marker in (
                "多智能体",
                "子agent",
                "子智能体",
                "subagent",
                "subagents",
                "research_agent",
                "writer_agent",
                "review_agent",
            )
        )

    def _filter_tools(self, names: List[str]) -> Dict[str, Tool]:
        return {n: self.tool_executor._tool_map[n] for n in names if n in self.tool_executor._tool_map}

    def _direct_tools_map(self) -> Dict[str, Tool]:
        return {
            name: tool
            for name, tool in self.tool_executor._tool_map.items()
            if name in _DIRECT_TOOL_NAMES
        }

    # ── 工具调用 ────────────────────────────────────────────────────────────

    def _parse_tool_params(self, tool_name: str, user_input: str) -> Dict[str, str]:
        params: Dict[str, str] = {}
        if tool_name == "get_weather":
            match = re.search(r"([A-Za-z\u4e00-\u9fff]{1,30})(?:的)?(?:天气|温度)", user_input)
            if match:
                city = match.group(1)
                for noise in ("请问", "帮我查", "帮我看", "查询", "查一下", "看一下", "现在", "当前", "实时", "今天", "今日", "明天"):
                    city = city.replace(noise, "")
                params["city"] = city.strip() or "北京"
            else:
                match = re.search(r"(?:天气|温度)[^\w\u4e00-\u9fff]{0,4}([A-Za-z\u4e00-\u9fff]{1,30})", user_input)
                if match:
                    params["city"] = match.group(1).strip()
                else:
                    params["city"] = "北京"
        elif tool_name in {"search_web", "rag_search"}:
            match = re.search(r"(搜索|查找|知识|文档)\s*(.*)", user_input)
            if match and match.group(2).strip():
                params["query"] = match.group(2).strip()
            else:
                params["query"] = user_input
        elif tool_name == "exec_command":
            match = re.search(r"(?:执行命令|运行命令|终端命令|exec)\s*[:：]?\s*(.+)", user_input, re.I | re.S)
            params["command"] = (match.group(1).strip() if match else user_input.strip())
        elif tool_name == "list_documents":
            match = re.search(r"(?:limit|数量|最多)\s*[:：]?\s*(\d+)", user_input, re.I)
            if match:
                params["limit"] = match.group(1)
        elif tool_name == "read_document":
            match = re.search(r"(?:document_id|doc_id|文档ID|文档id|读取文档|查看文档)\s*[:：]?\s*([A-Za-z0-9_.@-]{4,128})", user_input, re.I)
            if match:
                params["document_id"] = match.group(1)
        elif tool_name in {"write_document", "ingest_document"}:
            title_match = re.search(r"(?:标题|title)\s*[:：]\s*(.+)", user_input)
            content_match = re.search(r"(?:内容|正文|content_md|content)\s*[:：]\s*(.+)", user_input, re.I | re.S)
            if title_match:
                params["title"] = title_match.group(1).strip().splitlines()[0][:120]
            if content_match:
                params["content_md"] = content_match.group(1).strip()
            elif tool_name == "write_document":
                params["content_md"] = user_input.strip()
            doc_match = re.search(r"(?:document_id|doc_id|文档ID|文档id)\s*[:：]?\s*([A-Za-z0-9_.@-]{4,128})", user_input, re.I)
            if doc_match:
                params["document_id"] = doc_match.group(1)
        return params

    def _run_tool_from_set(self, query: str, tools_map: Dict[str, Tool], mem_prefix: str, hist_msgs: List[Message]):
        tool_name = self._detect_tool(query, tools_map)
        if not tool_name:
            return self._chat_response(mem_prefix, hist_msgs), None
        params = self._parse_tool_params(tool_name, query)
        structured = self.tool_executor.call_structured(tool_name, params)
        result = structured.to_call_result()
        self._record_tool_trace(tool_name, result)
        runtime = getattr(self, "_runtime_state", None)
        if runtime:
            runtime.step(name=f"调用工具 {tool_name}", tool=tool_name)
        answer = result.content if result.success else f"工具调用失败: {result.error}"
        tool_call = {
            "tool_name": tool_name,
            "params": params,
            "tool_result": result.content,
            "success": result.success,
            "error": result.error,
            "duration_ms": result.duration_ms,
            "error_code": result.error_code,
            "retryable": result.retryable,
            "metadata": result.metadata or {},
            "payload_json": structured.payload_json,
        }
        return answer, tool_call

    def _detect_tool(self, query: str, tools_map: Dict[str, Tool]) -> Optional[str]:
        q = query.lower()
        for trigger, tool_name in _TOOL_TRIGGERS:
            if trigger in q and tool_name in tools_map:
                return tool_name
        return None

    # ── Subagents ──────────────────────────────────────────────────────────

    def _run_subagents(self, query: str, task_id: str) -> tuple[str, List[ReActStep]]:
        if not hasattr(self, "subagents"):
            self.subagents = default_subagents(self)
        runtime = getattr(self, "_runtime_state", None)
        steps: List[ReActStep] = []
        upstream: Dict[str, str] = {}
        for name in ("research_agent", "writer_agent", "review_agent"):
            subagent = self.subagents.get(name)
            if not subagent:
                continue
            if self._cancel_event.is_set():
                steps.append(ReActStep(type=StepType.OBSERVATION, content="[已中断]", tool=name))
                break
            task = SubAgentTask(
                task_id=task_id,
                goal=subagent.description,
                query=query,
                upstream=dict(upstream),
            )
            result = subagent.run(task)
            upstream[name] = result
            if runtime:
                runtime.step(name=f"子 Agent {name}", tool=name)
            steps.append(ReActStep(type=StepType.ACTION, content=subagent.description, tool=name))
            steps.append(ReActStep(type=StepType.OBSERVATION, content=result, tool=name))

        if runtime:
            runtime.set_phase(RuntimePhase.GENERATING)
        final = self._format_subagent_answer(query, upstream)
        steps.append(ReActStep(type=StepType.FINAL_ANSWER, content=final))
        return final, steps

    def _format_subagent_answer(self, query: str, upstream: Dict[str, str]) -> str:
        research = upstream.get("research_agent", "").strip()
        draft = upstream.get("writer_agent", "").strip()
        review = upstream.get("review_agent", "").strip()
        lines = [f"多智能体结果：{query}"]
        if research:
            lines.append(research)
        if draft and draft != research:
            lines.append(draft)
        if review:
            lines.append(review)
        return "\n\n".join(lines)

    # ── ReAct ───────────────────────────────────────────────────────────────

    def _run_react_with_tools(self, query: str, tools_map: Dict[str, Tool], mem_prefix: str, hist_msgs: List[Message]):
        steps: List[ReActStep] = []
        runtime = getattr(self, "_runtime_state", None)
        task_id = runtime.task_id if runtime else f"task_{int(time.time())}"
        task = {"task_id": task_id, "query": query, "status": "running", "steps": []}
        for _ in range(self.max_iterations):
            if self._cancel_event.is_set():
                task["status"] = "interrupted"
                if runtime:
                    runtime.interrupt()
                return "[已中断]", steps, task
            thought = self._generate_thought(query, steps, mem_prefix, tools_map)
            steps.append(ReActStep(type=StepType.THOUGHT, content=thought))
            if self._is_complete(thought):
                if runtime:
                    runtime.set_phase(RuntimePhase.GENERATING)
                final_answer = self._generate_final_answer(query, steps, mem_prefix)
                steps.append(ReActStep(type=StepType.FINAL_ANSWER, content=final_answer))
                break
            action, tool_name, params = self._parse_action(thought, tools_map)
            if not tool_name:
                final_answer = self._generate_final_answer(query, steps, mem_prefix)
                steps.append(ReActStep(type=StepType.FINAL_ANSWER, content=final_answer))
                break
            if tool_name not in tools_map:
                steps.append(ReActStep(type=StepType.OBSERVATION, content=f"工具 {tool_name} 不可用"))
                break
            # 工具调用带重试
            result = self._call_tool_with_retry(tool_name, params)
            if runtime:
                runtime.step(name=action, tool=tool_name)
            steps.append(ReActStep(type=StepType.ACTION, content=action, tool=tool_name, params=params))
            steps.append(ReActStep(type=StepType.OBSERVATION, content=result.content if result.success else f"失败: {result.error}"))
            self._task_mem.push(
                StepObservation(
                    step_id=len([s for s in steps if s.type == StepType.ACTION]),
                    tool_name=tool_name,
                    result=result.content,
                    error=result.error or "",
                    success=result.success,
                )
            )
            self._save_snapshot(task["task_id"], steps)
        else:
            # 达到最大迭代后强制总结
            if runtime:
                runtime.set_phase(RuntimePhase.GENERATING)
            final_answer = self._generate_final_answer(query, steps, mem_prefix)
            steps.append(ReActStep(type=StepType.FINAL_ANSWER, content=final_answer))

        answer = self._format_react_response(steps)
        task["status"] = "completed"
        task["steps"] = [{"type": s.type, "content": s.content, "tool": s.tool, "params": s.params} for s in steps]
        return answer, steps, task

    def _call_tool_with_retry(self, tool_name: str, params: Dict[str, str]):
        last = None
        for attempt in range(max(1, self.max_retries)):
            structured = self.tool_executor.call_structured(tool_name, params)
            last = structured.to_call_result()
            self._record_tool_trace(tool_name, last)
            if last.success:
                return last
            if not last.retryable:
                return last
            time.sleep(self.cfg.retry_delay_ms / 1000.0)
        return last

    def _record_tool_trace(self, tool_name: str, result):
        if not hasattr(self, "_tool_tracker"):
            self._tool_tracker = ToolStateTracker(max_items=10)
        summary = result.content if result.success else (result.error or "")
        self._tool_tracker.record(
            ToolCallTrace(
                tool_name=tool_name,
                success=result.success,
                summary=summary,
            )
        )

    def _generate_thought(self, query: str, steps: List[ReActStep], mem_prefix: str, tools_map: Dict[str, Tool]) -> str:
        steps_str = "\n".join(f"{s.type}: {s.content}" for s in steps) or "（暂无）"
        tools_desc = "\n".join(
            f"- {name}: {tool.description}; 参数: {[p['name'] for p in tool.params]}"
            for name, tool in tools_map.items()
        )
        prompt = f"""你是一个 ReAct 推理助手。请基于任务和已有步骤决定下一步。

可用工具：
{tools_desc}

任务: {query}

记忆上下文:
{mem_prefix or '（无）'}

历史步骤:
{steps_str}

请输出一条决策，必须严格满足以下两种格式之一：
1) 需要调用工具：    Action: tool_name(key1="value1", key2="value2")
2) 已可给出答案：    Final: <最终结论>

不要输出额外内容。
"""
        messages = [Message(role="user", content=prompt)]
        return self.llm.chat(messages, system_prompt="你是一个擅长推理的助手，按要求格式输出决策。")

    def _is_complete(self, thought: str) -> bool:
        return bool(re.search(r"^\s*Final\s*[:：]", thought, re.MULTILINE))

    def _parse_action(self, thought: str, tools_map: Dict[str, Tool]):
        # 匹配 Action: tool_name(k=v, k="v")
        m = re.search(r"Action\s*[:：]\s*([a-zA-Z_][\w]*)\s*\((.*?)\)", thought, re.DOTALL)
        if not m:
            return "", "", {}
        tool_name = m.group(1)
        if tool_name not in tools_map:
            return "", "", {}
        params: Dict[str, str] = {}
        raw = m.group(2).strip()
        if raw:
            for pair in re.split(r",(?![^\"]*\")", raw):
                if "=" not in pair:
                    continue
                k, v = pair.split("=", 1)
                v = v.strip().strip('"').strip("'")
                params[k.strip()] = v
        return f"调用工具 {tool_name}", tool_name, params

    def _generate_final_answer(self, query: str, steps: List[ReActStep], mem_prefix: str) -> str:
        steps_str = "\n".join(f"{s.type}: {s.content}" for s in steps)
        prompt = f"""基于以下推理过程，给出最终答案。

任务: {query}

记忆上下文:
{mem_prefix or '（无）'}

推理过程:
{steps_str}

请用自然语言总结最终答案，不要包含 Action/Final 等关键字。
"""
        messages = [Message(role="user", content=prompt)]
        return self.llm.chat(messages, system_prompt="你是一个总结助手，能够基于推理过程给出简洁的最终答案。")

    def _format_react_response(self, steps: List[ReActStep]) -> str:
        lines = []
        for s in steps:
            if s.type == StepType.THOUGHT:
                lines.append(f"💭 {s.content}")
            elif s.type == StepType.ACTION:
                lines.append(f"⚡ {s.tool}({s.params})")
            elif s.type == StepType.OBSERVATION:
                lines.append(f"👁 {s.content}")
            elif s.type == StepType.FINAL_ANSWER:
                lines.append(f"\n📝 最终答案:\n{s.content}")
        return "\n".join(lines)

    def _save_snapshot(self, task_id: str, steps: List[ReActStep]):
        snapshot = {
            "task_id": task_id,
            "steps": [{"type": s.type, "content": s.content, "tool": s.tool, "params": s.params} for s in steps],
            "timestamp": time.time(),
        }
        self.inf.save_snapshot(task_id, json.dumps(snapshot, ensure_ascii=False))

    def _save_runtime_snapshot(self, runtime: RuntimeState, resp: Optional[Response] = None):
        if not hasattr(self.inf, "save_snapshot"):
            return
        snapshot = runtime.snapshot()
        snapshot["type"] = "runtime"
        if resp:
            snapshot["response_mode"] = resp.mode
            snapshot["interrupted"] = resp.interrupted
            if resp.tool_call:
                snapshot["tool_call"] = resp.tool_call
            if resp.task and isinstance(resp.task, dict) and "steps" in resp.task:
                snapshot["steps"] = resp.task["steps"]
        self.inf.save_snapshot(runtime.task_id, json.dumps(snapshot, ensure_ascii=False))

    # ── 异步记忆维护 ────────────────────────────────────────────────────────

    def _async_update_memory(self, user_input: str, resp: Response):
        """单一入口：抽偏好 + 写长期记忆。结果通过 resp.extracted_info 反馈。"""
        if not self._should_write_memory(user_input):
            return
        inspection = inspect_memory_content(user_input)
        if not inspection.safe:
            logger.info("跳过记忆写入: risk=%s reason=%s", inspection.risk, inspection.reason)
            return

        # 同步规则提取（用于即时反馈）
        from internal.llm.llm import _extract_rule_based
        with self._memory_lock:
            quick = filter_memory_kvs(_extract_rule_based(user_input))
            if quick:
                self.preference.save_batch(quick)
                resp.extracted_info = "已记住：" + ", ".join(f"{k}={v}" for k, v in quick.items())

        def update():
            try:
                with self._memory_lock:
                    extracted = filter_memory_kvs(self.llm.extract_preferences(user_input))
                    if extracted:
                        self.preference.save_batch(extracted)
                self.ltm.add(user_input)
            except Exception as e:
                logger.warning("异步更新记忆失败: %s", e)

        threading.Thread(target=update, daemon=True).start()

    def _should_write_memory(self, user_input: str) -> bool:
        text = (user_input or "").strip()
        if not text:
            return False
        if not any(marker in text for marker in _MEMORY_WRITE_MARKERS):
            return False
        if not inspect_memory_content(text).safe:
            return False
        has_explicit_remember = any(marker in text for marker in ("记住", "帮我记", "请记", "以后"))
        if has_explicit_remember:
            return True
        return not any(marker in text for marker in _QUESTION_MARKERS)

    def _maybe_consolidate_memory(self):
        try:
            with self._memory_lock:
                if self.ltm.need_consolidation():
                    self.ltm.consolidate()
        except Exception as e:
            logger.warning("记忆合并失败: %s", e)
