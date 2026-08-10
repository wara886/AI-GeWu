import os
import json
import sys
import tempfile
import threading
import time
from pathlib import Path
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch


APP_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if APP_ROOT not in sys.path:
    sys.path.insert(0, APP_ROOT)

from internal.agent.agent import ChatOptions, UnifiedAgent
from internal.handler.handler import _anonymous_session_context, _build_artifact_items, _resolve_user_scope
from internal.memory.memory import Preference, ShortTerm
from internal.security import redact_sensitive_text
from internal.rag.query_variants import build_query_variants
from internal.rag.rag import Engine
from internal.skills import SkillHubService
from internal.skills.paper_daily import PaperDailyDigestRunner
from internal.tools.tools import ToolResult


class ProductBlackboxRegressionTests(unittest.TestCase):
    """Regression contracts captured from the July 14 real-client screenshots."""

    def test_configured_llm_failure_is_not_presented_as_mock_success(self):
        from internal.llm.llm import Client, MODEL_UNAVAILABLE_MESSAGE, Message

        cfg = SimpleNamespace(
            is_real_llm=lambda: True,
            llm_model="demo",
            temperature=0.1,
            llm_api_key="configured",
            llm_api_url="https://example.test/chat",
        )
        client = Client(cfg)
        client._call_chat = MagicMock(side_effect=RuntimeError("402 insufficient balance"))

        answer = client.chat([Message(role="user", content="红烧肉怎么做？")])

        self.assertEqual(answer, MODEL_UNAVAILABLE_MESSAGE)
        self.assertNotIn("模拟 LLM", answer)

    def test_chat_history_persistence_redacts_credentials(self):
        agent = UnifiedAgent.__new__(UnifiedAgent)
        agent.inf = SimpleNamespace(save_chat_history=MagicMock())
        agent._save_chat_history(
            "user",
            "api_key=sk-1234567890123456 bearer eyJheader.payload.signature",
            "alice",
            "session-a",
        )

        persisted = agent.inf.save_chat_history.call_args.args[1]
        self.assertNotIn("sk-1234567890123456", persisted)
        self.assertNotIn("eyJheader.payload.signature", persisted)
        self.assertIn("[已隐藏]", persisted)

    def test_think_panel_does_not_inject_process_rows_as_html(self):
        component = (
            Path(APP_ROOT)
            / "frontend"
            / "vue-tools"
            / "src"
            / "components"
            / "ThinkPanel.ce.vue"
        ).read_text(encoding="utf-8")

        self.assertNotIn('v-html="row"', component)
        self.assertIn("parseLegacyRow", component)
        self.assertIn("{{ row.content }}", component)

    def test_non_retryable_provider_failure_opens_bounded_circuit(self):
        from internal.llm.llm import Client, MODEL_UNAVAILABLE_MESSAGE, Message

        cfg = SimpleNamespace(
            is_real_llm=lambda: True,
            llm_model="demo",
            temperature=0.1,
            llm_api_key="configured",
            llm_api_url="https://example.test/chat",
            llm_timeout_s=5,
        )
        response = SimpleNamespace(
            status_code=402,
            text='{"error":{"type":"insufficient_balance"}}',
        )
        client = Client(cfg)
        with patch("internal.llm.llm.requests.post", return_value=response) as post:
            first = client.chat([Message(role="user", content="第一次")])
            second = client.chat([Message(role="user", content="第二次")])

        self.assertEqual(first, MODEL_UNAVAILABLE_MESSAGE)
        self.assertEqual(second, MODEL_UNAVAILABLE_MESSAGE)
        self.assertEqual(post.call_count, 1)
        self.assertTrue(client._provider_is_blocked())

    def test_openai_compatible_reasoning_effort_is_sent_to_chat_and_stream(self):
        from internal.llm.llm import Client, Message

        cfg = SimpleNamespace(
            is_real_llm=lambda: True,
            llm_model="gpt-5.6-terra",
            llm_provider="openai-compatible",
            llm_reasoning_effort="medium",
            temperature=0.7,
            llm_api_key="configured",
            llm_api_url="https://example.test/v1/chat/completions",
            llm_timeout_s=5,
        )

        non_stream = SimpleNamespace(
            status_code=200,
            text='{"choices":[{"message":{"content":"OK"}}]}',
            json=lambda: {"choices": [{"message": {"content": "OK"}}]},
        )

        class StreamResponse:
            status_code = 200
            text = ""

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def iter_lines(self, decode_unicode=False):
                yield b'data: {"choices":[{"delta":{"content":"OK"}}]}'
                yield b"data: [DONE]"

        with patch("internal.llm.llm.requests.post", side_effect=[non_stream, StreamResponse()]) as post:
            client = Client(cfg)
            self.assertEqual(client._call_chat("", [Message(role="user", content="ping")]), "OK")
            self.assertEqual(list(client.stream_chat([Message(role="user", content="ping")])), ["OK"])

        self.assertEqual(post.call_args_list[0].kwargs["json"]["reasoning_effort"], "medium")
        self.assertEqual(post.call_args_list[1].kwargs["json"]["reasoning_effort"], "medium")

    def test_json_chat_allows_deterministic_temperature_override(self):
        from internal.llm.llm import Client, Message

        cfg = SimpleNamespace(
            is_real_llm=lambda: True,
            llm_model="gpt-5.6-terra",
            llm_provider="openai-compatible",
            llm_reasoning_effort="medium",
            temperature=0.7,
            llm_api_key="configured",
            llm_api_url="https://example.test/v1/chat/completions",
            llm_timeout_s=5,
        )
        response = SimpleNamespace(
            status_code=200,
            text='{"choices":[{"message":{"content":"{}"}}]}',
            json=lambda: {"choices": [{"message": {"content": "{}"}}]},
        )

        with patch("internal.llm.llm.requests.post", return_value=response) as post:
            answer = Client(cfg).chat_json(
                [Message(role="user", content="parse")],
                temperature=0.0,
                json_schema={
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {},
                },
            )

        self.assertEqual(answer, "{}")
        payload = post.call_args.kwargs["json"]
        self.assertEqual(payload["temperature"], 0.0)
        self.assertEqual(payload["response_format"]["type"], "json_schema")
        self.assertTrue(payload["response_format"]["json_schema"]["strict"])
        self.assertFalse(
            payload["response_format"]["json_schema"]["schema"][
                "additionalProperties"
            ]
        )

    def test_reasoning_chat_aggregates_stream_to_avoid_non_stream_gateway_timeout(self):
        from internal.llm.llm import Client, Message

        cfg = SimpleNamespace(
            is_real_llm=lambda: True,
            llm_model="gpt-5.6-terra",
            llm_provider="openai-compatible",
            llm_reasoning_effort="medium",
            temperature=0.7,
            llm_api_key="configured",
            llm_api_url="https://example.test/v1/chat/completions",
            llm_timeout_s=5,
        )

        class StreamResponse:
            status_code = 200
            text = ""

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def iter_lines(self, decode_unicode=False):
                yield b'data: {"choices":[{"delta":{"content":"long "}}]}'
                yield b'data: {"choices":[{"delta":{"content":"answer"}}]}'
                yield b"data: [DONE]"

        with patch("internal.llm.llm.requests.post", return_value=StreamResponse()) as post:
            answer = Client(cfg).chat([Message(role="user", content="plan")])

        self.assertEqual(answer, "long answer")
        self.assertTrue(post.call_args.kwargs["stream"])

    def test_anonymous_request_cannot_claim_an_authenticated_user_id(self):
        auth = MagicMock()
        context_token = _anonymous_session_context.set("anonymous-session-1234567890")
        try:
            owner = _resolve_user_scope(auth, None, "war-database-id")
        finally:
            _anonymous_session_context.reset(context_token)

        self.assertTrue(owner.startswith("anon_"))
        self.assertNotEqual(owner, "war-database-id")
        self.assertNotEqual(owner, "default_user")
        auth.verify_token.assert_not_called()

    def test_anonymous_sessions_receive_distinct_stable_owner_scopes(self):
        auth = MagicMock()
        first_token = _anonymous_session_context.set("anonymous-session-aaaaaaaa")
        try:
            first = _resolve_user_scope(auth, None)
            repeated = _resolve_user_scope(auth, None)
        finally:
            _anonymous_session_context.reset(first_token)
        second_token = _anonymous_session_context.set("anonymous-session-bbbbbbbb")
        try:
            second = _resolve_user_scope(auth, None)
        finally:
            _anonymous_session_context.reset(second_token)
        self.assertEqual(first, repeated)
        self.assertNotEqual(first, second)

    def test_authenticated_request_uses_token_subject_not_query_user_id(self):
        auth = MagicMock()
        auth.verify_token.return_value = {"sub": "war-account-id", "username": "war"}

        owner = _resolve_user_scope(auth, "Bearer signed-token", "default_user")

        self.assertEqual(owner, "war-account-id")
        auth.verify_token.assert_called_once_with("signed-token")

    def test_frontend_switches_conversations_between_anonymous_and_account_scopes(self):
        with open(os.path.join(APP_ROOT, "frontend", "index.html"), encoding="utf-8") as handle:
            html = handle.read()

        self.assertIn("return `ai_sessions:${normalizeUserId(userId)}`", html)
        self.assertIn("setUserId(ANONYMOUS_USER_ID)", html)
        self.assertIn("authToken ? normalizeUserId(value) : ANONYMOUS_USER_ID", html)
        self.assertIn('id="userIdInput" value="anonymous" maxlength="64" readonly', html)
        self.assertIn("sessionStoreForUser", html)
        self.assertIn("'X-Anonymous-Session': anonymousSessionId", html)

    def test_anonymous_sidebar_does_not_call_private_uploaded_documents_api(self):
        source = (Path(APP_ROOT) / "frontend" / "vue-tools" / "src" / "stores" / "documents.js").read_text(
            encoding="utf-8"
        )
        self.assertIn("if (hasAuthToken())", source)
        self.assertIn("if (![401, 403].includes", source)

        component = (Path(APP_ROOT) / "frontend" / "vue-tools" / "src" / "components" / "SidebarDocuments.vue").read_text(
            encoding="utf-8"
        )
        self.assertIn("匿名会话不保存个人文件", component)
        self.assertIn('v-if="authenticated" class="vue-doc-icon-button"', component)

    def test_ephemeral_memory_does_not_load_or_persist(self):
        inf = MagicMock()
        preference = Preference("anon_test", inf, persistent=False)
        preference.set("theme", "dark")
        self.assertEqual(preference.get("theme"), "dark")
        inf.load_preferences.assert_not_called()
        inf.save_preference.assert_not_called()

        agent = UnifiedAgent.__new__(UnifiedAgent)
        agent.inf = inf
        agent._save_chat_history("user", "private text", "anon_test")
        inf.save_chat_history.assert_not_called()

    def test_log_redaction_hides_credentials(self):
        value = redact_sensitive_text(
            "postgres://demo:secret-pass@localhost/db Authorization=Bearer abcdefghijklmnopqrstuvwxyz "
            "api_key=tvly-dev-abcdefghijklmnopqrstuvwxyz"
        )
        self.assertNotIn("secret-pass", value)
        self.assertNotIn("abcdefghijklmnopqrstuvwxyz", value)
        self.assertIn("***", value)

    def test_paper_task_card_exposes_source_and_download_funnel(self):
        with open(os.path.join(APP_ROOT, "frontend", "index.html"), encoding="utf-8") as handle:
            html = handle.read()

        self.assertIn("paperDigestDiagnosticsHtml", html)
        self.assertIn("discovery_funnel", html)
        self.assertIn("download_failures", html)
        self.assertIn("partial_result", html)
        self.assertIn("失败类型", html)
        self.assertIn("可在产物工作区下载", html)
        self.assertIn("检索诊断", html)
        self.assertIn("const diagnosticsOpen = Boolean(card.querySelector('.paper-task-diagnostics')?.open)", html)
        self.assertIn("if (diagnostics) diagnostics.open = diagnosticsOpen", html)
        self.assertIn("restoreActivePaperDigestTasks", html)
        self.assertIn("paperDigestPollingTaskIds", html)
        self.assertIn("/api/artifacts?limit=100", html)
        self.assertIn("Date.now() - latestUpdatedAt <= 24 * 60 * 60 * 1000", html)
        self.assertIn("await restoreActivePaperDigestTasks()", html)
        self.assertIn("verifyAuthSession().then(() => restoreActivePaperDigestTasks())", html)

    def test_image_attachment_routes_context_modes_through_unified_chat(self):
        with open(os.path.join(APP_ROOT, "frontend", "index.html"), encoding="utf-8") as handle:
            html = handle.read()

        self.assertIn("const webRequested = Boolean(webOn)", html)
        self.assertIn("const ragRequested = Boolean(ragOn)", html)
        self.assertIn("const requiresContextFusion", html)
        self.assertIn("const attachmentPrompt = requiresContextFusion", html)
        self.assertIn("body.append('context_prompt', requestText)", html)
        self.assertIn("body.append('use_web', 'false')", html)
        self.assertIn("await sendChatMessage(requestText", html)
        self.assertIn("multimodal_context: freshContexts", html)
        self.assertIn("multimodal_context: mergeMultimodalContexts(", html)
        self.assertIn("signals: feedbackSignalsFromData(data)", html)
        self.assertIn("'feedback-signals': JSON.stringify", html)
        self.assertIn("/api/multimodal/analyze-batch", html)
        self.assertIn("submitAttachments:", html)
        self.assertIn("buildReply({ ...data, mode: data.mode || 'multimodal' })", html)
        self.assertIn("multimodal: '多模态解析'", html)
        self.assertIn("/^#{1,6}\\s+/", html)
        self.assertIn("currentMultimodalContexts(),", html)
        self.assertIn("deriveMultimodalContextsFromMessages", html)
        self.assertIn(".slice(-8)", html)

    def test_artifact_workspace_aggregates_safe_user_visible_records(self):
        documents = [{
            "id": "doc-1", "title": "实验报告", "latest_version": 2,
            "source": "agent_report", "status": "active", "updated_at": "2026-07-17T10:00:00+08:00",
        }]
        paper_tasks = [{
            "task_id": "paper-1", "status": "completed", "paper_count": 2,
            "date": "2026-07-17", "updated_at": "2026-07-17T11:00:00+08:00",
            "artifacts": {
                "report": "/private/runtime/paper-digest.docx",
                "pdfs": ["/private/runtime/paper-a.pdf", "/private/runtime/paper-b.pdf"],
            },
        }]
        snapshots = [
            {
                "task_id": "sandbox-1", "created_at": "2026-07-17T12:00:00+08:00",
                "state": {
                    "user_id": "alice", "query": "运行单元测试", "status": "completed",
                    "tool_call": {
                        "tool_name": "exec_command", "success": True,
                        "payload_json": {
                            "command": "pytest -q", "stdout": "381 passed", "backend": "docker",
                            "exit_code": 0, "duration_ms": 1200,
                        },
                    },
                },
            },
            {
                "task_id": "sandbox-older", "created_at": "2026-07-17T11:59:00+08:00",
                "state": {
                    "user_id": "alice", "query": "再次运行单元测试", "status": "completed",
                    "tool_call": {
                        "tool_name": "exec_command", "success": True,
                        "payload_json": {
                            "command": "pytest -q", "stdout": "381 passed", "backend": "docker",
                            "exit_code": 0, "duration_ms": 1300,
                        },
                    },
                },
            },
            {
                "task_id": "sandbox-foreign", "created_at": "2026-07-17T12:01:00+08:00",
                "state": {
                    "user_id": "bob", "query": "secret", "status": "completed",
                    "tool_call": {"tool_name": "exec_command", "payload_json": {"command": "whoami"}},
                },
            },
        ]

        items = _build_artifact_items(documents, paper_tasks, snapshots, user_id="alice")

        self.assertEqual(
            {item["kind"] for item in items},
            {"document", "paper_report", "paper_pdf", "sandbox_run"},
        )
        self.assertEqual(sum(item["kind"] == "paper_pdf" for item in items), 2)
        sandbox_items = [item for item in items if item["kind"] == "sandbox_run"]
        self.assertEqual(len(sandbox_items), 1)
        self.assertEqual(sandbox_items[0]["task_id"], "sandbox-1")
        self.assertEqual(sandbox_items[0]["metadata"]["repeat_count"], 2)
        self.assertFalse(any(item.get("task_id") == "sandbox-foreign" for item in items))
        serialized = str(items)
        self.assertNotIn("/private/runtime", serialized)
        self.assertIn("/api/skills/paper-daily-digest/tasks/paper-1/artifacts/report", serialized)

    def test_artifact_workspace_exposes_partial_paper_pdfs_without_report(self):
        paper_tasks = [{
            "task_id": "paper-partial",
            "status": "failed",
            "paper_count": 4,
            "date": "2026-07-17",
            "message": "来源不足，已保留 2 篇论文",
            "artifacts": {
                "pdfs": [
                    "/private/runtime/partial-a.pdf",
                    "/private/runtime/partial-b.pdf",
                ],
                "manifest": "/private/runtime/manifest.json",
            },
        }]

        items = _build_artifact_items([], paper_tasks, [], user_id="alice")

        pdf_items = [item for item in items if item["kind"] == "paper_pdf"]
        self.assertEqual(len(pdf_items), 2)
        self.assertTrue(all(item["status"] == "failed" for item in pdf_items))
        self.assertEqual(
            [item["download_path"] for item in pdf_items],
            [
                "/api/skills/paper-daily-digest/tasks/paper-partial/artifacts/pdf-0",
                "/api/skills/paper-daily-digest/tasks/paper-partial/artifacts/pdf-1",
            ],
        )
        self.assertNotIn("/private/runtime", str(items))

    def test_vue_artifact_workspace_is_built_and_mounted(self):
        frontend = os.path.join(APP_ROOT, "frontend")
        with open(os.path.join(frontend, "index.html"), encoding="utf-8") as handle:
            html = handle.read()
        with open(os.path.join(frontend, "assets", "vue-tools", "app.js"), encoding="utf-8") as handle:
            bundle = handle.read()

        self.assertIn('id="artifact-workspace-root"', html)
        self.assertIn('/assets/vue-tools/app.css', html)
        self.assertIn('/assets/vue-tools/app.js', html)
        self.assertIn("window.AGISaberBridge", html)
        self.assertIn("产物工作区", bundle)
        self.assertTrue(os.path.isfile(os.path.join(frontend, "assets", "vue-tools", "app.css")))
        self.assertTrue(os.path.isfile(os.path.join(frontend, "vue-tools", "package-lock.json")))

    def test_vue_migration_has_shared_client_and_base_stores(self):
        source_root = os.path.join(APP_ROOT, "frontend", "vue-tools", "src")
        expected = [
            "stores/auth.js",
            "stores/chat.js",
            "stores/documents.js",
            "stores/sessions.js",
            "stores/snapshots.js",
            "stores/skills.js",
        ]
        for relative_path in expected:
            self.assertTrue(os.path.isfile(os.path.join(source_root, relative_path)), relative_path)

        with open(os.path.join(source_root, "api.js"), encoding="utf-8") as handle:
            api_source = handle.read()
        with open(os.path.join(source_root, "main.js"), encoding="utf-8") as handle:
            main_source = handle.read()
        self.assertIn("export async function streamSSE", api_source)
        self.assertIn("export class ApiError", api_source)
        self.assertIn("agi:chat-mode-changed", main_source)
        self.assertIn("useSessionStore", main_source)
        self.assertTrue(os.path.isfile(os.path.join(source_root, "components", "SidebarSessions.vue")))
        self.assertTrue(os.path.isfile(os.path.join(source_root, "components", "SidebarSnapshots.vue")))
        self.assertTrue(os.path.isfile(os.path.join(source_root, "components", "SidebarDocuments.vue")))
        self.assertTrue(os.path.isfile(os.path.join(source_root, "components", "ThinkPanel.ce.vue")))
        self.assertTrue(os.path.isfile(os.path.join(source_root, "components", "SourcePanel.ce.vue")))
        self.assertTrue(os.path.isfile(os.path.join(source_root, "components", "ChatInput.vue")))
        self.assertTrue(os.path.isfile(os.path.join(source_root, "components", "MessageBubble.ce.vue")))
        self.assertTrue(os.path.isfile(os.path.join(source_root, "components", "SkillHub.vue")))
        self.assertTrue(os.path.isfile(os.path.join(source_root, "components", "ToolCenter.vue")))

        with open(os.path.join(APP_ROOT, "frontend", "index.html"), encoding="utf-8") as handle:
            html = handle.read()
        self.assertIn('id="sidebar-sessions-root"', html)
        self.assertIn('id="sidebar-snapshots-root"', html)
        self.assertIn('id="sidebar-documents-root"', html)
        self.assertIn('id="chat-input-root"', html)
        self.assertIn('id="skill-hub-root"', html)
        self.assertIn('id="tool-center-root"', html)
        self.assertNotIn("<span>🔧</span>", html)
        self.assertIn("<agi-think-panel", html)
        self.assertIn("<agi-source-panel", html)
        self.assertIn("document.createElement('agi-message-bubble')", html)
        self.assertIn("getSessions: () =>", html)

    def test_paper_skill_natural_language_alias_routes_and_executes(self):
        query = "使用论文下载skill"
        with tempfile.TemporaryDirectory() as tmp:
            service = SkillHubService(tmp, enabled=True)
            service.install("paper-daily-digest", user_id="alice")
            matches = service.active_instructions(
                query,
                user_id="alice",
                max_skills=1,
                allow_embedding=False,
            )

        self.assertEqual(matches[0]["id"], "paper-daily-digest")
        self.assertIn(matches[0]["match_reason"], {"keyword", "semantic_alias"})

        agent = UnifiedAgent.__new__(UnifiedAgent)
        agent._request_local = threading.local()
        agent._request_local.user_id = "alice"
        agent._request_local.skill_matches = matches
        agent._active_skill_prompt = MagicMock(return_value="skill prompt")
        agent.paper_daily_runner = MagicMock()
        agent.paper_daily_runner.start.return_value = {
            "task_id": "paper-task",
            "status": "queued",
            "run_dir": "/tmp/papers/2026-07-14",
        }

        execution = agent._maybe_execute_skill_request(query)

        self.assertIsNotNone(execution)
        answer, tool_call = execution
        self.assertIn("任务卡片", answer)
        self.assertNotIn("/api/skills/", answer)
        self.assertEqual(tool_call["payload_json"]["task_id"], "paper-task")
        self.assertEqual(tool_call["params"]["mode"], "execute")
        agent.paper_daily_runner.start.assert_called_once()

    def test_pinned_superpowers_skill_install_match_and_uninstall_lifecycle(self):
        skill_body = """---
name: systematic-debugging
description: Find root cause before proposing fixes.
---
# Systematic Debugging
Always reproduce the issue and gather evidence before changing code.
"""
        with tempfile.TemporaryDirectory() as tmp:
            service = SkillHubService(tmp, enabled=True)
            manifest = service.marketplace["superpowers"]
            self.assertIn("d884ae04edebef577e82ff7c4e143debd0bbec99", manifest.remote_skill_url)
            self.assertEqual(manifest.permissions, ["instructions:read"])

            response = MagicMock(content=skill_body.encode("utf-8"))
            response.raise_for_status.return_value = None
            with patch("internal.skills.skillhub.requests.get", return_value=response) as get:
                installed = service.install("superpowers", user_id="demo")

            self.assertTrue(installed["skill"]["installed"])
            get.assert_called_once_with(manifest.remote_skill_url, timeout=(3, 15))
            matches = service.active_instructions(
                "使用 $superpowers 系统化诊断接口超时问题", user_id="demo", allow_embedding=False,
            )
            self.assertEqual(matches[0]["id"], "superpowers")
            self.assertEqual(matches[0]["match_reason"], "explicit")
            self.assertEqual([item["id"] for item in matches[0]["adapters"]], ["global", "superpowers"])
            self.assertGreater(matches[0]["adapter_chars"], 0)
            self.assertIn("PostgreSQL", matches[0]["adapters"][0]["content"])
            self.assertIn("rag_consistency_jobs", matches[0]["adapters"][1]["content"])
            removed = service.uninstall("superpowers", user_id="demo")
            self.assertTrue(removed["removed"])
            self.assertEqual(service.active_instructions("$superpowers 调试", user_id="demo"), [])

    def test_global_skill_adapter_loads_only_after_a_skill_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            service = SkillHubService(tmp, enabled=True)
            service.install("literature-review", user_id="demo")

            self.assertEqual(service.active_instructions("今天天气怎么样", user_id="demo", allow_embedding=False), [])
            matches = service.active_instructions("使用 literature-review 做文献综述", user_id="demo", allow_embedding=False)

            self.assertEqual([item["id"] for item in matches[0]["adapters"]], ["global"])
            self.assertLessEqual(matches[0]["adapter_chars"], 1600)

    def test_paper_skill_information_question_does_not_start_download(self):
        agent = UnifiedAgent.__new__(UnifiedAgent)
        agent._request_local = threading.local()
        agent._request_local.user_id = "alice"
        agent._request_local.skill_matches = [{"id": "paper-daily-digest"}]
        agent._active_skill_prompt = MagicMock(return_value="skill prompt")
        agent.paper_daily_runner = MagicMock()

        execution = agent._maybe_execute_skill_request("论文下载 Skill 有什么功能，怎么使用？")

        self.assertIsNone(execution)
        agent.paper_daily_runner.start.assert_not_called()
        agent.paper_daily_runner.plan.assert_not_called()

    def test_paper_skill_incremental_followup_starts_two_new_papers(self):
        agent = UnifiedAgent.__new__(UnifiedAgent)
        agent._request_local = threading.local()
        agent._request_local.user_id = "alice"
        agent._request_local.skill_matches = [{"id": "paper-daily-digest"}]
        agent._active_skill_prompt = MagicMock(return_value="skill prompt")
        agent.paper_daily_runner = MagicMock()
        agent.paper_daily_runner.start.return_value = {
            "task_id": "incremental-task", "status": "queued", "paper_count": 2,
        }

        answer, tool_call = agent._maybe_execute_skill_request("再下载两篇论文")

        self.assertIn("1 篇非成像光学和 1 篇 Agent", answer)
        self.assertEqual(tool_call["params"]["per_track"], 1)
        self.assertTrue(tool_call["params"]["force_new"])
        agent.paper_daily_runner.start.assert_called_once_with(
            user_id="alice", run_date="", per_track=1, force_new=True,
        )

    def test_paper_skill_elliptical_followup_uses_completed_task_context(self):
        with tempfile.TemporaryDirectory() as tmp:
            service = SkillHubService(tmp, enabled=True)
            service.install("paper-daily-digest", user_id="alice")
            agent = UnifiedAgent.__new__(UnifiedAgent)
            agent.skillhub = service
            agent._request_local = threading.local()
            agent._request_local.user_id = "alice"
            agent._active_skill_prompt = MagicMock(return_value="skill prompt")
            agent.paper_daily_runner = MagicMock()
            agent.paper_daily_runner.list_tasks.return_value = [
                {"task_id": "completed-task", "status": "completed"},
            ]
            agent.paper_daily_runner.start.return_value = {
                "task_id": "incremental-task", "status": "queued", "paper_count": 2,
            }

            self.assertTrue(agent._preferred_skill_route("再次下载两篇"))
            answer, tool_call = agent._maybe_execute_skill_request("再次下载两篇")

            self.assertIn("1 篇非成像光学和 1 篇 Agent", answer)
            self.assertEqual(tool_call["params"]["per_track"], 1)
            self.assertTrue(tool_call["params"]["force_new"])
            agent.paper_daily_runner.start.assert_called_once_with(
                user_id="alice", run_date="", per_track=1, force_new=True,
            )

    def test_paper_skill_elliptical_followup_without_task_context_does_not_route(self):
        with tempfile.TemporaryDirectory() as tmp:
            service = SkillHubService(tmp, enabled=True)
            service.install("paper-daily-digest", user_id="alice")
            agent = UnifiedAgent.__new__(UnifiedAgent)
            agent.skillhub = service
            agent._request_local = threading.local()
            agent._request_local.user_id = "alice"
            agent.paper_daily_runner = MagicMock()
            agent.paper_daily_runner.list_tasks.return_value = []

            self.assertFalse(agent._preferred_skill_route("再次下载两篇"))

    def test_paper_skill_each_track_request_starts_a_new_batch(self):
        agent = UnifiedAgent.__new__(UnifiedAgent)
        agent._request_local = threading.local()
        agent._request_local.user_id = "alice"
        agent._request_local.skill_matches = [{"id": "paper-daily-digest"}]
        agent._active_skill_prompt = MagicMock(return_value="skill prompt")
        agent.paper_daily_runner = MagicMock()
        agent.paper_daily_runner.start.return_value = {
            "task_id": "new-batch-task", "status": "queued", "paper_count": 2,
        }

        answer, tool_call = agent._maybe_execute_skill_request(
            "再次运行论文下载skill，我要下载最新的各自一篇论文"
        )

        self.assertIn("1 篇非成像光学和 1 篇 Agent", answer)
        self.assertEqual(tool_call["params"]["per_track"], 1)
        self.assertTrue(tool_call["params"]["force_new"])
        agent.paper_daily_runner.start.assert_called_once_with(
            user_id="alice", run_date="", per_track=1, force_new=True,
        )

    def test_explicit_web_language_is_synthesized_instead_of_returning_raw_tool_text(self):
        with open(os.path.join(APP_ROOT, "internal", "agent", "agent.py"), encoding="utf-8") as handle:
            source = handle.read()

        marker = "elif priority_direct_tools:"
        direct_blocks = source.split(marker)[1:]
        self.assertGreaterEqual(len(direct_blocks), 2)
        for block in direct_blocks[:2]:
            branch = block.split("elif opts.use_web", 1)[0]
            self.assertIn(
                "_chat_with_web_search",
                branch,
                "显式“联网搜索”不能通过 _run_fast_tool 直接回显 Tavily 原始文本",
            )

    def test_explicit_web_language_skips_intent_clarification(self):
        agent = UnifiedAgent.__new__(UnifiedAgent)
        agent._request_local = threading.local()
        agent._request_local.user_id = "alice"
        agent.skillhub = MagicMock()
        agent.skillhub.active_instructions.return_value = []
        agent.rag = SimpleNamespace(loaded=True)
        agent.tool_executor = SimpleNamespace(
            _tool_map={"search_web": SimpleNamespace(name="search_web")}
        )
        agent._should_auto_use_rag = lambda *_args, **_kwargs: False
        agent._is_learning_plan_request = lambda _query: False

        result = agent._maybe_clarify_intent(
            "联网搜索 FastAPI 官方文档中 Depends 的作用，并给出来源链接。",
            ChatOptions(explicit=False),
        )

        self.assertEqual(result, {})

    def test_direct_web_language_covers_commands_without_routing_meta_questions(self):
        agent = UnifiedAgent.__new__(UnifiedAgent)

        for query in (
            "先联网查 Go 当前支持策略，然后基于结果总结升级建议。",
            "联网查一下 FastAPI 最新版本。",
            "请联网检索 Kubernetes 官方支持周期。",
            "帮我上网查 Python 3.14 的发布说明。",
            "网上查一下 Docker 当前稳定版。",
        ):
            with self.subTest(query=query):
                self.assertTrue(agent._is_direct_web_search_request(query))

        for query in (
            "不要联网，直接根据已有信息回答。",
            "别联网查这个问题。",
            "为什么联网增强没生效？",
            "联网功能怎么设计？",
            "联网模式的路由逻辑是什么？",
            "如何优化联网搜索功能？",
        ):
            with self.subTest(query=query):
                self.assertFalse(agent._is_direct_web_search_request(query))

    def test_case_017_explicit_network_lookup_selects_priority_web_route(self):
        agent = UnifiedAgent.__new__(UnifiedAgent)
        web_tool = SimpleNamespace(name="search_web")
        agent.tool_executor = SimpleNamespace(_tool_map={"search_web": web_tool})

        selected = agent._priority_direct_tools(
            "先联网查 Go 当前支持策略，然后基于结果总结升级建议。"
        )

        self.assertEqual(selected, {"search_web": web_tool})

    def test_unknown_explicit_skill_is_clarified_before_rag(self):
        agent = UnifiedAgent.__new__(UnifiedAgent)
        superpowers = SimpleNamespace(
            id="superpowers",
            name="Superpowers · 系统化调试",
            description="先复现和收集证据，再定位根因。",
        )
        agent.skillhub = SimpleNamespace(
            marketplace={"superpowers": superpowers},
            installed=lambda _user_id: {
                "skills": [{"id": "superpowers", "enabled": True}],
            },
        )

        result = agent._unknown_explicit_skill_intent(
            "简历内容简单概括，不足在哪里？使用 superstar skill 分析",
            user_id="alice",
            skill_route=False,
        )

        self.assertEqual(result["reason"], "unknown_explicit_skill")
        self.assertEqual(result["requested_skill"], "superstar")
        self.assertEqual(result["suggested_skill"], "superpowers")
        self.assertIn("不适合简历分析", result["message"])
        self.assertEqual(
            [item["intent"] for item in result["candidates"]],
            ["chat", "rag_query"],
        )
        self.assertNotIn("superstar", result["candidates"][0]["query"].lower())
        self.assertEqual(result["candidates"][0]["query"], "简历内容简单概括，不足在哪里？")

    def test_unknown_skill_clarification_can_correct_a_debugging_typo(self):
        agent = UnifiedAgent.__new__(UnifiedAgent)
        superpowers = SimpleNamespace(
            id="superpowers",
            name="Superpowers · 系统化调试",
            description="先复现和收集证据，再定位根因。",
        )
        agent.skillhub = SimpleNamespace(
            marketplace={"superpowers": superpowers},
            installed=lambda _user_id: {
                "skills": [{"id": "superpowers", "enabled": True}],
            },
        )

        result = agent._unknown_explicit_skill_intent(
            "使用 superstar skill 排查 FastAPI 500",
            user_id="alice",
            skill_route=False,
        )

        corrected = next(item for item in result["candidates"] if item["intent"] == "skill")
        self.assertIn("$superpowers", corrected["query"])

    def test_frontend_uses_candidate_query_when_correcting_skill_name(self):
        with open(os.path.join(APP_ROOT, "frontend", "index.html"), encoding="utf-8") as handle:
            html = handle.read()

        self.assertIn("sendChatMessage(candidate.query || stored.query", html)

    def test_clarification_does_not_pollute_conversation_history(self):
        agent = UnifiedAgent.__new__(UnifiedAgent)
        agent.llm = SimpleNamespace()
        agent.stm = ShortTerm(5)
        agent._ensure_user_context = lambda user_id, session_id="default": user_id
        agent._should_auto_use_rag = lambda *_args: False
        agent._start_runtime = MagicMock(return_value=SimpleNamespace(
            wait_for_user=lambda _reason: None,
            snapshot=lambda: {"status": "waiting_for_user"},
        ))
        agent._preferred_skill_route = lambda _query: False
        agent._unknown_explicit_skill_intent = lambda *_args, **_kwargs: {
            "intent": "clarify",
            "need_clarification": True,
            "message": "Skill 不存在",
            "candidates": [],
        }
        agent._save_runtime_snapshot = lambda *_args: None
        agent._save_chat_history = MagicMock()
        agent._async_update_memory = MagicMock()

        response = agent._process_with_options_locked(
            "使用 superstar skill 分析简历",
            ChatOptions(user_id="alice", use_rag=True, explicit=True),
        )

        self.assertEqual(response.mode, "clarify")
        self.assertEqual(response.task["status"], "waiting_for_user")
        self.assertEqual(agent.stm.count(), 0)
        agent._save_chat_history.assert_not_called()
        agent._async_update_memory.assert_not_called()

    def test_compound_web_queries_are_collected_concurrently(self):
        barrier = threading.Barrier(2)
        active_lock = threading.Lock()
        active = 0
        max_active = 0

        class SlowExecutor:
            def call_structured(self, _tool_name, args):
                nonlocal active, max_active
                with active_lock:
                    active += 1
                    max_active = max(max_active, active)
                try:
                    barrier.wait(timeout=0.5)
                    return ToolResult(
                        success=True,
                        payload=(
                            f"Tavily 搜索结果：{args['query']}\n\n"
                            "1. 官方来源\nhttps://example.com/source\n可核验证据"
                        ),
                    )
                finally:
                    with active_lock:
                        active -= 1

        agent = UnifiedAgent.__new__(UnifiedAgent)
        agent.tool_executor = SlowExecutor()
        agent.llm = SimpleNamespace()
        agent.cfg = SimpleNamespace(
            search_cost_per_request=0.0,
            web_authority_budget_enabled=True,
            web_conditional_retry_enabled=True,
        )
        agent._record_tool_trace = lambda *_args, **_kwargs: None
        agent._current_runtime = lambda: None

        evidence, tool_call = agent._collect_web_evidence("周杰伦最新的作品是什么？梅西进世界杯了吗？")

        self.assertTrue(tool_call["success"])
        self.assertEqual(tool_call["metadata"]["query_count"], "2")
        diagnostics = tool_call["payload_json"]["query_diagnostics"]
        self.assertEqual(len(diagnostics), 2)
        self.assertTrue(all(item["source_count"] == 1 for item in diagnostics))
        self.assertTrue(all(item["success"] for item in diagnostics))
        self.assertIn("周杰伦", evidence)
        self.assertIn("梅西", evidence)
        self.assertEqual(max_active, 2, "两个独立搜索没有重叠执行")

    def test_compound_web_questions_receive_structured_atomic_intents_without_dropping_parts(self):
        agent = UnifiedAgent.__new__(UnifiedAgent)
        agent.llm = SimpleNamespace(chat=MagicMock(return_value=json.dumps({
            "questions": [
                {"subject": "运动员甲", "relation": "participation_status", "event": "国际赛事", "time_scope": "current", "answer_type": "boolean_with_status"},
                {"subject": "运动员甲", "relation": "event_progress", "event": "国际赛事", "time_scope": "current", "answer_type": "boolean_with_status"},
                {"subject": "国际赛事", "relation": "event_winner", "event": "国际赛事", "time_scope": "current", "answer_type": "person_or_entity"},
                {"subject": "歌曲乙", "relation": "release_metadata", "event": "", "time_scope": "unspecified", "answer_type": "fact"},
            ],
        }, ensure_ascii=False)))

        rows = agent._decompose_web_questions(
            "运动员甲参加国际赛事吗？进决赛了吗？今年谁夺冠？歌曲乙收录在哪张专辑？"
        )

        self.assertEqual(len(rows), 4)
        self.assertEqual([row["id"] for row in rows], ["q1", "q2", "q3", "q4"])
        self.assertEqual(rows[1]["subject"], "运动员甲")
        self.assertEqual(rows[2]["relation"], "event_winner")
        self.assertTrue(all(row["decomposition"] == "structured_model" for row in rows))

    def test_structured_web_intent_keeps_original_and_bounds_query_variants(self):
        original = "人物甲目前参加国际赛事吗？"
        agent = UnifiedAgent.__new__(UnifiedAgent)
        agent.llm = SimpleNamespace(chat=MagicMock(return_value=json.dumps({
            "questions": [{
                "subject": "人物甲",
                "relation": "participation_status",
                "event": "国际赛事",
                "time_scope": "current",
                "answer_type": "boolean_with_status",
                "query_variants": [
                    "人物甲 国际赛事 参赛状态 官方",
                    "人物甲 国际赛事 最新名单",
                    "不得进入的第四条",
                ],
            }],
        }, ensure_ascii=False)))

        rows = agent._decompose_web_questions(original)

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["query_variants"][0], original)
        self.assertEqual(len(rows[0]["query_variants"]), 2)
        self.assertNotIn("人物甲 国际赛事 最新名单", rows[0]["query_variants"])
        self.assertNotIn("不得进入的第四条", rows[0]["query_variants"])

    def test_case_017_structured_web_intent_uses_clean_atomic_question(self):
        agent = UnifiedAgent.__new__(UnifiedAgent)
        agent.llm = SimpleNamespace(chat_json=MagicMock(return_value=json.dumps({
            "questions": [{
                "subject": "Go programming language",
                "relation": "release_support_policy",
                "event": "",
                "time_scope": "current",
                "answer_type": "explanation",
                "query_variants": [
                    "Go 当前支持策略",
                    "Go language current release support policy",
                ],
            }],
        }, ensure_ascii=False)))

        rows = agent._decompose_web_questions(
            "先联网查 Go 当前支持策略，然后基于结果总结升级建议。"
        )

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["question"], "Go 当前支持策略")
        self.assertEqual(rows[0]["query_variants"][0], "Go 当前支持策略")
        self.assertNotIn("升级建议", " ".join(rows[0]["query_variants"]))

    def test_structured_web_intent_uses_fast_json_path_and_corrects_stale_dynamic_year(self):
        agent = UnifiedAgent.__new__(UnifiedAgent)
        agent.llm = SimpleNamespace(chat_json=MagicMock(return_value=json.dumps({
            "questions": [{
                "subject": "运动员丁", "relation": "participation_status", "event": "赛事",
                "time_scope": "current", "answer_type": "boolean_with_status",
                "query_variants": ["运动员丁是否参加2024年赛事"],
            }],
        }, ensure_ascii=False)))

        rows = agent._decompose_web_questions("运动员丁目前参加本赛季赛事吗？")

        agent.llm.chat_json.assert_called_once()
        self.assertIn(time.strftime("%Y"), rows[0]["query_variants"][1])
        self.assertNotIn("2024", rows[0]["query_variants"][1])

    def test_query_variants_deduplicate_same_source_inside_one_atomic_question(self):
        class Executor:
            def call_structured(self, _tool_name, args):
                return ToolResult(
                    success=True,
                    payload=(
                        f"Tavily 搜索结果：{args['query']}\n\n"
                        "1. 同一权威来源\nhttps://example.com/report?utm_source=variant\n证据"
                    ),
                )

        agent = UnifiedAgent.__new__(UnifiedAgent)
        agent.tool_executor = Executor()
        agent.llm = SimpleNamespace(chat=MagicMock(return_value=json.dumps({
            "questions": [{
                "subject": "人物甲", "relation": "participation_status", "event": "赛事",
                "time_scope": "current", "answer_type": "boolean_with_status",
                "query_variants": ["人物甲参赛吗？", "人物甲 赛事 官方名单"],
            }],
        }, ensure_ascii=False)))
        agent.cfg = SimpleNamespace(
            search_cost_per_request=0.0,
            web_authority_budget_enabled=True,
            web_conditional_retry_enabled=True,
        )
        agent._record_tool_trace = lambda *_args, **_kwargs: None
        agent._current_runtime = lambda: None

        evidence, tool_call = agent._collect_web_evidence("人物甲参赛吗？")

        self.assertEqual(tool_call["metadata"]["query_count"], "2")
        self.assertEqual(evidence.count("https://example.com/report"), 1)

    def test_second_web_query_is_skipped_when_initial_authoritative_source_is_sufficient(self):
        class Executor:
            calls = []

            def call_structured(self, _tool_name, args):
                self.calls.append(args["query"])
                return ToolResult(
                    success=True,
                    payload=(
                        f"Tavily 搜索结果：{args['query']}\n\n"
                        "1. Official documentation\nhttps://docs.example.dev/reference\nAPI reference"
                    ),
                )

        agent = UnifiedAgent.__new__(UnifiedAgent)
        agent.tool_executor = Executor()
        agent.llm = SimpleNamespace(chat=MagicMock(return_value=json.dumps({
            "questions": [{
                "subject": "Example", "relation": "definition", "event": "",
                "time_scope": "unspecified", "answer_type": "explanation",
                "query_variants": ["Example API 是什么？", "Example API official documentation"],
            }],
        }, ensure_ascii=False)))
        agent.cfg = SimpleNamespace(
            search_cost_per_request=0.0,
            web_authority_budget_enabled=True,
            web_conditional_retry_enabled=True,
        )
        agent._record_tool_trace = lambda *_args, **_kwargs: None
        agent._current_runtime = lambda: None

        _evidence, tool_call = agent._collect_web_evidence("Example API 是什么？")

        self.assertEqual(agent.tool_executor.calls, ["Example API 是什么？"])
        self.assertEqual(tool_call["metadata"]["conditional_retry_count"], "0")
        decision = tool_call["payload_json"]["retry_decisions"][0]
        self.assertFalse(decision["second_query_executed"])

    def test_authority_budget_feature_defaults_to_legacy_unconditional_variants(self):
        class Executor:
            calls = []

            def call_structured(self, _tool_name, args):
                self.calls.append(dict(args))
                return ToolResult(
                    success=True,
                    payload=(
                        f"Tavily 搜索结果：{args['query']}\n\n"
                        "1. Official documentation\nhttps://docs.example.dev/reference\nAPI reference"
                    ),
                )

        agent = UnifiedAgent.__new__(UnifiedAgent)
        agent.tool_executor = Executor()
        agent.llm = SimpleNamespace(chat=MagicMock(return_value=json.dumps({
            "questions": [{
                "subject": "Example", "relation": "definition", "event": "",
                "time_scope": "unspecified", "answer_type": "explanation",
                "query_variants": ["Example API 是什么？", "Example API official documentation"],
            }],
        }, ensure_ascii=False)))
        agent.cfg = SimpleNamespace(search_cost_per_request=0.0, web_authority_budget_enabled=False)
        agent._record_tool_trace = lambda *_args, **_kwargs: None
        agent._current_runtime = lambda: None

        _evidence, tool_call = agent._collect_web_evidence("Example API 是什么？")

        self.assertEqual(len(agent.tool_executor.calls), 2)
        self.assertTrue(all(call["max_results"] == "2" for call in agent.tool_executor.calls))
        self.assertEqual(tool_call["metadata"]["authority_budget_enabled"], "false")
        self.assertEqual(tool_call["metadata"]["conditional_retry_count"], "0")

    def test_authority_budget_uses_one_query_when_conditional_retry_is_disabled(self):
        class Executor:
            calls = []

            def call_structured(self, _tool_name, args):
                self.calls.append(dict(args))
                return ToolResult(
                    success=True,
                    payload=(
                        f"Tavily 搜索结果：{args['query']}\n\n"
                        "1. 普通来源\nhttps://example.com/status\n历史介绍"
                    ),
                )

        agent = UnifiedAgent.__new__(UnifiedAgent)
        agent.tool_executor = Executor()
        agent.llm = SimpleNamespace(chat=MagicMock(return_value=json.dumps({
            "questions": [{
                "subject": "对象甲", "relation": "current_status", "event": "",
                "time_scope": "current", "answer_type": "fact",
                "query_variants": ["对象甲当前状态？", "对象甲 current official status"],
            }],
        }, ensure_ascii=False)))
        agent.cfg = SimpleNamespace(
            search_cost_per_request=0.0,
            web_authority_budget_enabled=True,
            web_conditional_retry_enabled=False,
        )
        agent._record_tool_trace = lambda *_args, **_kwargs: None
        agent._current_runtime = lambda: None

        _evidence, tool_call = agent._collect_web_evidence("对象甲当前状态？")

        self.assertEqual(len(agent.tool_executor.calls), 1)
        self.assertEqual(agent.tool_executor.calls[0]["max_results"], "3")
        self.assertEqual(tool_call["metadata"]["authority_budget_enabled"], "true")
        self.assertEqual(tool_call["metadata"]["conditional_retry_enabled"], "false")

    def test_second_web_query_runs_for_dynamic_fact_without_authority(self):
        class Executor:
            calls = []

            def call_structured(self, _tool_name, args):
                self.calls.append(args["query"])
                return ToolResult(
                    success=True,
                    payload=(
                        f"Tavily 搜索结果：{args['query']}\n\n"
                        f"1. 普通来源 {len(self.calls)}\nhttps://example{len(self.calls)}.com/status\n历史介绍"
                    ),
                )

        agent = UnifiedAgent.__new__(UnifiedAgent)
        agent.tool_executor = Executor()
        agent.llm = SimpleNamespace(chat=MagicMock(return_value=json.dumps({
            "questions": [{
                "subject": "对象甲", "relation": "current_status", "event": "",
                "time_scope": "current", "answer_type": "fact",
                "query_variants": ["对象甲目前状态？", "对象甲 current official status"],
            }],
        }, ensure_ascii=False)))
        agent.cfg = SimpleNamespace(
            search_cost_per_request=0.0,
            web_authority_budget_enabled=True,
            web_conditional_retry_enabled=True,
        )
        agent._record_tool_trace = lambda *_args, **_kwargs: None
        agent._current_runtime = lambda: None

        _evidence, tool_call = agent._collect_web_evidence("对象甲目前状态？")

        self.assertEqual(len(agent.tool_executor.calls), 2)
        self.assertEqual(tool_call["metadata"]["conditional_retry_count"], "1")
        retry = tool_call["payload_json"]["query_diagnostics"][1]
        self.assertEqual(retry["retrieval_phase"], "conditional_retry")
        self.assertIn("no_authoritative_source", retry["retry_trigger"])

    def test_dynamic_fact_with_undated_authority_uses_guard_instead_of_second_query(self):
        class Executor:
            calls = []

            def call_structured(self, _tool_name, args):
                self.calls.append(args["query"])
                return ToolResult(
                    success=True,
                    payload=(
                        f"Tavily 搜索结果：{args['query']}\n\n"
                        "1. Official status page\nhttps://docs.example.dev/status\nUndated current status\n\n"
                        "2. Official status mirror\nhttps://status.example.org/current\nUndated current status"
                    ),
                )

        agent = UnifiedAgent.__new__(UnifiedAgent)
        agent.tool_executor = Executor()
        agent.llm = SimpleNamespace(chat=MagicMock(return_value=json.dumps({
            "questions": [{
                "subject": "Example", "relation": "current_status", "event": "",
                "time_scope": "current", "answer_type": "fact",
                "query_variants": ["Example 当前状态？", "Example current official status"],
            }],
        }, ensure_ascii=False)))
        agent.cfg = SimpleNamespace(
            search_cost_per_request=0.0,
            web_authority_budget_enabled=True,
            web_conditional_retry_enabled=True,
        )
        agent._record_tool_trace = lambda *_args, **_kwargs: None
        agent._current_runtime = lambda: None

        _evidence, tool_call = agent._collect_web_evidence("Example 当前状态？")

        self.assertEqual(agent.tool_executor.calls, ["Example 当前状态？"])
        self.assertEqual(tool_call["metadata"]["conditional_retry_count"], "0")
        self.assertEqual(tool_call["payload_json"]["retry_decisions"][0]["reasons"], [])

    def test_conditional_retry_overlaps_with_other_atomic_initial_searches(self):
        class Executor:
            def call_structured(self, _tool_name, args):
                query = args["query"]
                if query == "对象甲当前状态？":
                    time.sleep(0.05)
                    source = "1. 普通历史来源\nhttps://example.com/history\n历史介绍"
                elif query == "对象甲 current official status":
                    time.sleep(0.15)
                    source = "1. 当前状态来源\nhttps://status.example.org/current\ncurrent status"
                else:
                    time.sleep(0.20)
                    source = "1. Official documentation\nhttps://docs.example.dev/reference\nAPI reference"
                return ToolResult(success=True, payload=f"Tavily 搜索结果：{query}\n\n{source}")

        agent = UnifiedAgent.__new__(UnifiedAgent)
        agent.tool_executor = Executor()
        agent.llm = SimpleNamespace(chat=MagicMock(return_value=json.dumps({
            "questions": [
                {
                    "subject": "对象甲", "relation": "current_status", "event": "",
                    "time_scope": "current", "answer_type": "fact",
                    "query_variants": ["对象甲当前状态？", "对象甲 current official status"],
                },
                {
                    "subject": "Example", "relation": "definition", "event": "",
                    "time_scope": "unspecified", "answer_type": "explanation",
                    "query_variants": ["Example API 是什么？", "Example API official docs"],
                },
            ],
        }, ensure_ascii=False)))
        agent.cfg = SimpleNamespace(
            search_cost_per_request=0.0,
            web_authority_budget_enabled=True,
            web_conditional_retry_enabled=True,
        )
        agent._record_tool_trace = lambda *_args, **_kwargs: None
        agent._current_runtime = lambda: None

        started = time.monotonic()
        _evidence, tool_call = agent._collect_web_evidence("对象甲当前状态？Example API 是什么？")
        elapsed = time.monotonic() - started

        self.assertEqual(tool_call["metadata"]["query_count"], "3")
        self.assertLess(elapsed, 0.27, "条件补查等待所有首查结束，仍存在全局阶段屏障")

    def test_invalid_structured_decomposition_falls_back_without_losing_questions(self):
        agent = UnifiedAgent.__new__(UnifiedAgent)
        agent.llm = SimpleNamespace(chat=MagicMock(return_value='{"questions":[]}'))

        rows = agent._decompose_web_questions("人物甲参赛吗？今年谁获胜？歌曲乙是谁唱的？")

        self.assertEqual(len(rows), 3)
        self.assertTrue(all(row["decomposition"] == "deterministic_fallback" for row in rows))
        self.assertEqual(rows[1]["relation"], "event_winner")

    def test_structured_decomposition_cannot_promote_static_question_to_current(self):
        agent = UnifiedAgent.__new__(UnifiedAgent)
        agent.llm = SimpleNamespace(chat=MagicMock(return_value=json.dumps({
            "questions": [{
                "subject": "Example", "relation": "definition", "event": "",
                "time_scope": "current", "answer_type": "explanation",
                "query_variants": ["Example API 是什么？", "Example API documentation"],
            }],
        }, ensure_ascii=False)))

        rows = agent._decompose_web_questions("Example API 是什么？")

        self.assertEqual(rows[0]["time_scope"], "unspecified")

    def test_structured_decomposition_keeps_original_pronoun_query_before_contextualized_retry(self):
        agent = UnifiedAgent.__new__(UnifiedAgent)
        agent.llm = SimpleNamespace(chat=MagicMock(return_value=json.dumps({
            "questions": [{
                "subject": "European Union Artificial Intelligence Act",
                "relation": "enacted_by",
                "event": "",
                "time_scope": "specified",
                "answer_type": "person_or_entity",
                "query_variants": [
                    "As of 2024-08-01, which body enacted it?",
                    "Which EU body enacted the European Union Artificial Intelligence Act?",
                ],
            }],
        }, ensure_ascii=False)))

        rows = agent._decompose_web_questions("As of 2024-08-01, which body enacted it?")

        self.assertEqual(
            rows[0]["query_variants"][0],
            "As of 2024-08-01, which body enacted it?",
        )
        self.assertIn("Artificial Intelligence Act", rows[0]["query_variants"][1])
        self.assertEqual(rows[0]["time_scope"], "specified")

    def test_paper_task_message_is_persisted_as_current_state_and_trace(self):
        with tempfile.TemporaryDirectory() as tmp:
            runner = PaperDailyDigestRunner.__new__(PaperDailyDigestRunner)
            runner._lock = threading.RLock()
            runner._tasks_path = Path(tmp) / "tasks.json"
            run_dir = Path(tmp) / "task"
            runner._tasks = {
                "paper-1": {
                    "task_id": "paper-1",
                    "status": "running",
                    "stage": "discovery",
                    "created_at": "2026-07-20T10:00:00+08:00",
                    "updated_at": "2026-07-20T10:00:00+08:00",
                    "stage_started_at": "2026-07-20T10:00:00+08:00",
                    "run_dir": str(run_dir),
                    "trace": [],
                }
            }

            runner._update("paper-1", progress=25, message="已取得 2/4 篇合法开放 PDF")

            task = runner._tasks["paper-1"]
            self.assertEqual(task["message"], "已取得 2/4 篇合法开放 PDF")
            self.assertEqual(task["trace"][-1]["message"], task["message"])
            persisted = __import__("json").loads((run_dir / "run.json").read_text(encoding="utf-8"))
            self.assertEqual(persisted["message"], task["message"])

    def test_runtime_configures_rotating_persistent_log(self):
        source = (Path(APP_ROOT) / "main.py").read_text(encoding="utf-8")
        self.assertIn("RotatingFileHandler", source)
        self.assertIn("AGI_LOG_PATH", source)
        self.assertIn("backupCount=5", source)

    def test_runtime_repository_root_is_safe_in_shallow_container_path(self):
        source = (Path(APP_ROOT) / "main.py").read_text(encoding="utf-8")
        self.assertIn("len(APP_ROOT.parents) > 1", source)
        self.assertIn("AGI_REPOSITORY_ROOT", source)

    def test_diskann_rewrite_preserves_optimization_and_storage_semantics(self):
        variants = build_query_variants("Milvus 的 DISKANN 磁盘索引应该如何优化？", max_variants=4)
        joined = " ".join(variants).lower()

        self.assertIn("diskann", joined)
        self.assertTrue(
            any(term in joined for term in ("on_disk", "disk-based", "磁盘索引")),
            variants,
        )
        self.assertTrue(
            any(term in joined for term in ("optimiz", "tuning", "调优", "优化")),
            variants,
        )

    def test_diskann_official_configuration_evidence_passes_answer_gate(self):
        engine = Engine.__new__(Engine)
        engine.cfg = SimpleNamespace(
            rag_answer_gate_enabled=True,
            rag_answer_gate_top_k=5,
            rag_answer_gate_direct_min=2.0,
            rag_answer_gate_metadata_min=3.0,
            rag_answer_gate_min_term_coverage=0.12,
            rag_answer_gate_confidence_threshold=0.22,
        )
        row = {
            "title": "Enable DISKANN in Milvus",
            "source_path": "site/en/userGuide/indexes/floating-vector/diskann.md",
            "content": (
                "Configure DISKANN in milvus.yaml. Set queryNode enableDisk: true so query nodes "
                "load and search using the on-disk index. Optimize Storage for DISKANN by mounting "
                "Milvus data on a fast NVMe SSD for indexing and search operations."
            ),
            "metadata_score": 10.0,
        }

        gate = engine._evaluate_answer_evidence(
            "Milvus 的 DISKANN 磁盘索引应该如何优化？",
            [row],
            row["content"],
        )

        self.assertEqual(gate["decision"], "allow", gate)
        self.assertGreaterEqual(gate["direct_evidence_max"], 2.0)

    def test_diskann_insufficient_generation_is_replaced_with_grounded_evidence(self):
        engine = Engine.__new__(Engine)
        context = (
            "Enable DISKANN in Milvus. In milvus.yaml set indexNode enableDisk: true and "
            "queryNode enableDisk: true to load and search using the on-disk index. "
            "Optimize Storage for DISKANN by mounting the data directory on an NVMe SSD. "
            "Restart Milvus for the settings to take effect."
        )

        answer = engine._correct_generated_answer(
            "Milvus 的 DISKANN 磁盘索引应该如何优化？",
            "上下文未提供具体优化参数。",
            context,
        )

        self.assertIn("enableDisk", answer)
        self.assertIn("NVMe SSD", answer)
        self.assertIn("重启", answer)
        self.assertNotIn("上下文未提供", answer)

    def test_cpc_insufficient_generation_is_replaced_with_grounded_definition_and_formula(self):
        engine = Engine.__new__(Engine)
        context = (
            "CPC stands for Compound Parabolic Concentrator（复合抛物面聚光器）. "
            "In non-imaging optics it concentrates rays accepted within a designed angular range rather than forming an image. "
            "For a lossless rotationally symmetric concentrator in air, Cmax = 1 / sin(theta_a)^2, "
            "where theta_a is the acceptance half-angle."
        )

        answer = engine._correct_generated_answer(
            "CPC 在非成像光学中的含义是什么？理想最大聚光比公式是什么？",
            "上下文未提供 CPC 的完整含义和公式。",
            context,
        )

        self.assertIn("Compound Parabolic Concentrator", answer)
        self.assertIn("复合抛物面聚光器", answer)
        self.assertIn(r"C_{\max}", answer)
        self.assertIn(r"\sin^2", answer)
        self.assertNotIn("上下文未提供", answer)

    def test_cpc_model_unavailable_uses_grounded_formula_fallback(self):
        engine = Engine.__new__(Engine)
        context = (
            "CPC stands for Compound Parabolic Concentrator（复合抛物面聚光器） in non-imaging optics. "
            "For a lossless rotationally symmetric concentrator in air, Cmax = 1 / sin(theta_a)^2, "
            "where theta_a is the acceptance half-angle."
        )

        answer = engine._correct_generated_answer(
            "CPC 理想最大聚光比公式是什么？",
            "模型服务暂时不可用，请检查账户状态或稍后重试。",
            context,
        )

        self.assertIn(r"C_{\max}", answer)
        self.assertIn(r"\sin^2", answer)
        self.assertNotIn("模型服务暂时不可用", answer)

    def test_named_upload_formula_does_not_require_cpc_definition(self):
        engine = Engine.__new__(Engine)
        context = (
            "In a lossless passive rotationally symmetric concentrator in air, "
            "Cmax = 1 / sin(theta_a)^2, where theta_a is the acceptance half-angle."
        )

        answer = engine._correct_generated_answer(
            "根据刚上传的 release-optics.md，Cmax 与 theta_a 的关系是什么？",
            "模型服务暂时不可用，请检查账户状态或稍后重试。",
            context,
        )

        self.assertIn(r"C_{\max}", answer)
        self.assertIn(r"\sin^2", answer)
        self.assertIn("无损", answer)

    def test_skill_action_layout_wraps_without_vertical_character_breaking(self):
        with open(os.path.join(APP_ROOT, "frontend", "index.html"), encoding="utf-8") as handle:
            html = handle.read()

        actions_css = html.split(".skill-actions {", 1)[1].split("}", 1)[0]
        button_css = html.split(".skill-action-btn {", 1)[1].split("}", 1)[0]
        self.assertIn("flex-wrap: wrap", actions_css)
        self.assertIn("white-space: nowrap", button_css)

    def test_skill_metadata_does_not_stretch_cards_vertically(self):
        with open(os.path.join(APP_ROOT, "frontend", "index.html"), encoding="utf-8") as handle:
            html = handle.read()

        grid_css = html.split(".skill-grid {", 1)[1].split("}", 1)[0]
        metadata_css = html.split(".skill-meta {", 1)[1].split("}", 1)[0]
        footer_metadata_css = html.split(".skill-card-foot > .skill-meta {", 1)[1].split("}", 1)[0]
        self.assertIn("align-items: start", grid_css)
        self.assertNotIn("flex:", metadata_css)
        self.assertIn("flex: 1 1 180px", footer_metadata_css)

    def test_chat_triggered_paper_skill_renders_and_polls_task_card(self):
        with open(os.path.join(APP_ROOT, "frontend", "index.html"), encoding="utf-8") as handle:
            html = handle.read()

        self.assertIn("function paperDigestTaskCardHtml", html)
        self.assertIn("function updatePaperDigestTaskCards", html)
        self.assertIn("if (tc.tool_name === 'run_skill')", html)
        self.assertIn("startPaperDigestTaskPolling(paperTask.task_id)", html)
        self.assertIn("后台任务已创建，进度和产物会在任务卡片中持续更新。", html)
        self.assertIn("适配层", html)

    def test_document_delete_is_optimistic_and_snapshot_completed_has_no_resume_button(self):
        with open(os.path.join(APP_ROOT, "frontend", "index.html"), encoding="utf-8") as handle:
            html = handle.read()

        delete_block = html.split("async function deleteDocument", 1)[1].split("function renderDocs", 1)[0]
        replay_block = html.split("async function replaySnapshot", 1)[1].split("async function resumeSnapshot", 1)[0]
        self.assertIn("uploadedDocs = uploadedDocs.filter", delete_block)
        self.assertIn("button.disabled = true", delete_block)
        self.assertIn("data.status === 'pending_retry'", delete_block)
        self.assertIn("轨迹已结束", replay_block)
        self.assertIn("const completed", replay_block)

    def test_plain_scientific_formula_is_normalized_before_katex_rendering(self):
        with open(os.path.join(APP_ROOT, "frontend", "index.html"), encoding="utf-8") as handle:
            html = handle.read()

        self.assertIn("function normalizeScientificMath", html)
        self.assertIn("normalizeScientificMath(rawSource)", html)

    def test_katex_supports_dollar_and_latex_math_delimiters(self):
        with open(os.path.join(APP_ROOT, "frontend", "index.html"), encoding="utf-8") as handle:
            html = handle.read()

        normalize_block = html.split("function normalizeScientificMath", 1)[1].split(
            "function looksStructuredAnswer", 1
        )[0]
        markdown_block = html.split("function renderMarkdownBlock", 1)[1].split(
            "function isMarkdownDivider", 1
        )[0]
        inline_block = html.split("function renderInlineMarkdown", 1)[1].split(
            "function renderMathExpression", 1
        )[0]

        self.assertIn(r"\\\[[\s\S]*?\\\]", normalize_block)
        self.assertIn(r"\\\([^\n]*?\\\)", normalize_block)
        self.assertIn(r"/^\\\[[\s\S]*\\\]$/", markdown_block)
        self.assertIn(r"/\\\(([^\n]*?)\\\)/g", inline_block)
        self.assertIn("renderMathExpression(expression, false)", inline_block)

    def test_malformed_single_dollar_display_math_is_normalized(self):
        with open(os.path.join(APP_ROOT, "frontend", "index.html"), encoding="utf-8") as handle:
            html = handle.read()

        normalize_block = html.split("function normalizeScientificMath", 1)[1].split(
            "function looksStructuredAnswer", 1
        )[0]
        self.assertIn("formula-looking variant", normalize_block)
        self.assertIn("expression.trim()", normalize_block)
        markdown_block = html.split("function renderMarkdownBlock", 1)[1].split(
            "function isMarkdownDivider", 1
        )[0]
        self.assertIn("standaloneInlineMath", markdown_block)
        self.assertIn("renderMathExpression(standaloneInlineMath[1].trim(), true)", markdown_block)

    def test_anonymous_vue_stores_do_not_request_private_resources(self):
        source_root = os.path.join(APP_ROOT, "frontend", "vue-tools", "src", "stores")
        for filename in ("snapshots.js", "backgroundTasks.js", "artifacts.js"):
            with open(os.path.join(source_root, filename), encoding="utf-8") as handle:
                source = handle.read()
            self.assertIn("hasAuthToken", source, filename)
            self.assertIn("if (!hasAuthToken())", source, filename)

    def test_compression_count_is_observed_independently_from_summary_version(self):
        with open(os.path.join(APP_ROOT, "internal", "agent", "response_finalizer.py"), encoding="utf-8") as handle:
            source = handle.read()

        self.assertNotIn('"compression_count_total": summary.version', source)
        self.assertIn('"compression_trigger_reason"', source)
        self.assertIn('"compressed_message_count"', source)

    def test_unconfigured_component_cost_is_not_rendered_as_zero(self):
        with open(os.path.join(APP_ROOT, "frontend", "index.html"), encoding="utf-8") as handle:
            html = handle.read()

        self.assertIn("componentCostConfigured", html)
        self.assertIn("费用未配置", html)

    def test_stream_failure_with_task_id_never_reposts_original_request(self):
        with open(os.path.join(APP_ROOT, "frontend", "index.html"), encoding="utf-8") as handle:
            html = handle.read()

        send_block = html.split("async function sendChatMessage", 1)[1].split("async function sendMultimodalAttachment", 1)[0]
        self.assertIn("if (streamErr && streamErr.taskId) throw streamErr", send_block)
        self.assertNotIn("data = await postChat(body", send_block)
        self.assertIn("async function recoverStreamTask", html)
        self.assertIn("events?after_seq=${lastSeq}", html)
        self.assertIn("/result`)", html)
        self.assertIn("return await recoverStreamTask(taskId, handleEvent, signal)", html)
        self.assertIn("if (!finalData && taskId) return await recoverStreamTask(taskId, handleEvent, signal);", html)
        self.assertIn("handleEvent(item.event, data)", html)
        self.assertIn("'node_failed', 'graph_layer_done'", html)
        self.assertIn("readonlyRecoveryOn = Boolean(s.graph_readonly_resume_enabled)", html)
        self.assertIn("Number(s.run_lease_seconds || 30) * 1000", html)
        self.assertIn("Date.now() - lastProgressAt >= readonlyRecoveryDelayMs", html)
        self.assertIn("/resume-readonly`)", html)
        self.assertIn("![404, 409].includes(resumeResponse.status)", html)

    def test_file_workspace_is_additive_and_disabled_by_default(self):
        with open(os.path.join(APP_ROOT, "config", "config.py"), encoding="utf-8") as handle:
            config = handle.read()
        with open(os.path.join(APP_ROOT, "internal", "handler", "handler.py"), encoding="utf-8") as handle:
            handler = handle.read()
        with open(os.path.join(APP_ROOT, ".env.example"), encoding="utf-8") as handle:
            env_example = handle.read()

        self.assertIn("self.file_workspace_enabled = False", config)
        self.assertIn('AGI_FILE_WORKSPACE_ENABLED", c.file_workspace_enabled', config)
        self.assertIn('@app.get("/api/workspace/files")', handler)
        self.assertIn('"file_workspace_enabled": bool(', handler)
        self.assertIn('"file_workspace_cleanup_enabled": bool(', handler)
        self.assertIn("AGI_FILE_WORKSPACE_ENABLED=false", env_example)
        self.assertIn("self.document_ingest_worker_enabled = False", config)
        self.assertIn('@app.get("/api/document-ingest/tasks/{task_id}")', handler)
        self.assertIn("AGI_DOCUMENT_INGEST_WORKER_ENABLED=false", env_example)
        self.assertIn("self.research_report_worker_enabled = False", config)
        self.assertIn("self.sandbox_task_worker_enabled = False", config)
        self.assertIn("AGI_RESEARCH_REPORT_WORKER_ENABLED=false", env_example)
        self.assertIn("AGI_SANDBOX_TASK_WORKER_ENABLED=false", env_example)

    def test_stop_button_cancels_the_active_stream_task(self):
        with open(os.path.join(APP_ROOT, "frontend", "index.html"), encoding="utf-8") as handle:
            html = handle.read()

        stop_block = html.split("function stopChat()", 1)[1].split("async function send()", 1)[0]
        self.assertIn("const taskId = activeChatTaskId", stop_block)
        self.assertIn("cancelParams.set('task_id', taskId)", stop_block)
        self.assertLess(stop_block.index("fetch(cancelUrl"), stop_block.index("chatAbortCtrl.abort()"))
        self.assertIn("X-Task-ID", html)


if __name__ == "__main__":
    unittest.main()
