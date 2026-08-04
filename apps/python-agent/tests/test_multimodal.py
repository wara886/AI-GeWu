import shutil
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from config.config import APIConfig
from internal.llm.llm import Client, Message
from internal.agent.agent import UnifiedAgent
from internal.multimodal import MultimodalService


class MultimodalTests(unittest.TestCase):
    @staticmethod
    def _mimo_client() -> Client:
        cfg = APIConfig()
        cfg.llm_api_url = "https://api.xiaomimimo.com/v1/chat/completions"
        cfg.llm_api_key = "test-key"
        cfg.llm_model = "mimo-v2.5"
        cfg.llm_provider = "mimo"
        return Client(cfg)

    @staticmethod
    def _terra_client(*, with_mimo: bool = True, stream: bool = False) -> Client:
        cfg = APIConfig()
        cfg.llm_api_url = "https://terra.example/v1/chat/completions"
        cfg.llm_api_key = "terra-test-key"
        cfg.llm_model = "gpt-5.6-terra"
        cfg.llm_provider = "openai-compatible"
        cfg.llm_reasoning_effort = "medium"
        cfg.vision_stream = stream
        cfg.mimo_api_url = "https://api.xiaomimimo.com/v1/chat/completions"
        cfg.mimo_api_key = "mimo-test-key" if with_mimo else ""
        cfg.mimo_vision_model = "mimo-v2.5"
        return Client(cfg)

    @patch("internal.llm.llm.requests.post")
    def test_image_payload_uses_openai_content_parts_and_base64_data_url(self, post):
        response = MagicMock(status_code=200)
        response.json.return_value = {
            "choices": [{"message": {"content": "图片里有一条折线。"}}],
            "usage": {"prompt_tokens": 12, "completion_tokens": 8},
        }
        post.return_value = response
        client = self._mimo_client()

        answer = client.analyze_image(b"\x89PNG\r\n\x1a\ncontent", "image/png", "解释曲线")

        self.assertIn("折线", answer)
        payload = post.call_args.kwargs["json"]
        self.assertEqual(payload["model"], "mimo-v2.5")
        parts = payload["messages"][1]["content"]
        self.assertEqual(parts[0]["type"], "image_url")
        self.assertTrue(parts[0]["image_url"]["url"].startswith("data:image/png;base64,"))
        self.assertEqual(parts[1], {"type": "text", "text": "解释曲线"})

    @patch.dict("os.environ", {"MIMO_VISION_MODEL": ""}, clear=False)
    @patch("internal.llm.llm.requests.post")
    def test_pro_chat_model_uses_dedicated_default_vision_model(self, post):
        response = MagicMock(status_code=200)
        response.json.return_value = {
            "choices": [{"message": {"content": "图片解析完成。"}}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2},
        }
        post.return_value = response
        client = self._mimo_client()
        client.cfg.llm_model = "mimo-v2.5-pro"

        client.analyze_image(b"\x89PNG\r\n\x1a\ncontent", "image/png", "解释")

        self.assertEqual(post.call_args.kwargs["json"]["model"], "mimo-v2.5")

    @patch("internal.llm.provider_router.requests.post")
    def test_terra_primary_supports_streaming_vision_content_parts(self, post):
        response = MagicMock(status_code=200)
        response.iter_lines.return_value = [
            b'data: {"choices":[{"delta":{"content":"\\u56fe\\u4e2d\\u662f"}}]}',
            b'data: {"choices":[{"delta":{"content":" Terra \\u89c6\\u89c9\\u6d4b\\u8bd5"}}]}',
            b'data: {"choices":[],"usage":{"prompt_tokens":12,"completion_tokens":5}}',
            b"data: [DONE]",
        ]
        post.return_value = response
        client = self._terra_client(stream=True)

        answer = client.analyze_image(b"\x89PNG\r\n\x1a\ncontent", "image/png", "识别图片")

        self.assertEqual(answer, "图中是 Terra 视觉测试")
        payload = post.call_args.kwargs["json"]
        self.assertEqual(payload["model"], "gpt-5.6-terra")
        self.assertTrue(payload["stream"])
        self.assertEqual(payload["reasoning_effort"], "medium")
        trace = client.last_vision_route()
        self.assertEqual(trace["selected_route"], "primary")
        self.assertEqual(trace["selected_model"], "gpt-5.6-terra")
        self.assertFalse(trace["fallback_used"])

    @patch("internal.llm.provider_router.requests.post")
    def test_vision_provider_failure_falls_back_and_circuit_skips_primary(self, post):
        primary_failure = MagicMock(status_code=503, text="temporarily unavailable")
        backup_success = MagicMock(status_code=200)
        backup_success.json.return_value = {
            "choices": [{"message": {"content": "MiMo 已接管图片解析。"}}],
            "usage": {"prompt_tokens": 9, "completion_tokens": 6},
        }
        second_backup_success = MagicMock(status_code=200)
        second_backup_success.json.return_value = {
            "choices": [{"message": {"content": "MiMo 第二次解析。"}}],
        }
        post.side_effect = [primary_failure, backup_success, second_backup_success]
        client = self._terra_client()

        first = client.analyze_image(b"\x89PNG\r\n\x1a\ncontent", "image/png", "识别图片")
        first_trace = client.last_vision_route()
        second = client.analyze_image(b"\x89PNG\r\n\x1a\ncontent", "image/png", "再次识别")
        second_trace = client.last_vision_route()

        self.assertIn("MiMo 已接管", first)
        self.assertEqual(first_trace["selected_route"], "mimo")
        self.assertTrue(first_trace["fallback_used"])
        self.assertEqual([item["status"] for item in first_trace["attempts"]], ["failed", "success"])
        self.assertEqual(second, "MiMo 第二次解析。")
        self.assertEqual([item["status"] for item in second_trace["attempts"]], ["circuit_open", "success"])
        self.assertEqual(post.call_count, 3)
        self.assertEqual(post.call_args_list[0].args[0], "https://terra.example/v1/chat/completions")
        self.assertEqual(post.call_args_list[1].args[0], "https://api.xiaomimimo.com/v1/chat/completions")

    @patch("internal.llm.provider_router.requests.post")
    def test_invalid_image_request_does_not_replay_to_backup_provider(self, post):
        response = MagicMock(status_code=400, text="invalid image bytes")
        post.return_value = response
        client = self._terra_client()

        with self.assertRaisesRegex(RuntimeError, "invalid_request"):
            client.analyze_image(b"\x89PNG\r\n\x1a\ncontent", "image/png", "识别图片")

        self.assertEqual(post.call_count, 1)
        trace = client.last_vision_route()
        self.assertEqual(trace["attempts"][0]["status"], "failed")
        self.assertEqual(trace["attempts"][0]["reason"], "invalid_request")

    @patch("internal.llm.provider_router.requests.post")
    def test_content_policy_rejection_does_not_replay_to_backup_provider(self, post):
        response = MagicMock(status_code=403, text="blocked by content policy")
        post.return_value = response
        client = self._terra_client()

        with self.assertRaisesRegex(RuntimeError, "content_rejected"):
            client.analyze_image(b"\x89PNG\r\n\x1a\ncontent", "image/png", "识别图片")

        self.assertEqual(post.call_count, 1)

    @patch("internal.llm.provider_router.requests.post")
    def test_content_filter_finish_reason_does_not_replay_to_backup_provider(self, post):
        response = MagicMock(status_code=200)
        response.json.return_value = {
            "choices": [{"message": {"content": ""}, "finish_reason": "content_filter"}],
        }
        post.return_value = response
        client = self._terra_client()

        with self.assertRaisesRegex(RuntimeError, "content_rejected"):
            client.analyze_image(b"\x89PNG\r\n\x1a\ncontent", "image/png", "识别图片")

        self.assertEqual(post.call_count, 1)

    def test_provider_status_is_sanitized(self):
        status = self._terra_client().vision_provider_status()

        self.assertEqual(status["provider_order"], ["primary", "mimo"])
        self.assertTrue(all("api_key" not in row and "api_url" not in row for row in status["providers"]))
        self.assertEqual(status["providers"][0]["model"], "gpt-5.6-terra")
        self.assertEqual(status["providers"][0]["health"], "unchecked")
        self.assertTrue(status["providers"][0]["routing_eligible"])

    @patch("internal.llm.llm.requests.post")
    def test_audio_payload_uses_dedicated_asr_model_and_single_audio_part(self, post):
        response = MagicMock(status_code=200)
        response.json.return_value = {
            "choices": [{"message": {"content": "这是一段测试语音。"}}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 10, "seconds": 3},
        }
        post.return_value = response
        client = self._mimo_client()

        transcript = client.transcribe_audio(b"RIFF0000WAVEdata", "audio/wav", language="zh")

        self.assertIn("测试语音", transcript)
        payload = post.call_args.kwargs["json"]
        self.assertEqual(payload["model"], "mimo-v2.5-asr")
        self.assertEqual(payload["asr_options"], {"language": "zh"})
        part = payload["messages"][0]["content"][0]
        self.assertEqual(part["type"], "input_audio")
        self.assertTrue(part["input_audio"]["data"].startswith("data:audio/wav;base64,"))

    def test_service_rejects_spoofed_mime_and_unsupported_types(self):
        service = MultimodalService(MagicMock(), output_root=Path("/tmp/unused"), max_bytes=100)
        with self.assertRaisesRegex(ValueError, "声明的文件类型"):
            service.process(
                user_id="alice", filename="fake.png", content=b"not-a-png", content_type="image/png",
            )
        with self.assertRaisesRegex(ValueError, "支持常见"):
            service.process(
                user_id="alice", filename="archive.zip", content=b"PK-data", content_type="application/zip",
            )

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg toolchain is required")
    def test_short_video_uses_bounded_keyframes_and_returns_timestamped_artifact(self):
        llm = MagicMock()
        llm.analyze_image.return_value = "蓝色画面。"
        llm.transcribe_audio.return_value = "测试音轨。"
        llm.chat.return_value = "视频全程为蓝色画面，关键帧证据见时间位置。"
        with tempfile.TemporaryDirectory() as tmp:
            video_path = Path(tmp) / "sample.mp4"
            completed = subprocess.run(
                [
                    shutil.which("ffmpeg"), "-nostdin", "-loglevel", "error", "-y",
                    "-f", "lavfi", "-i", "color=c=blue:s=160x120:d=1",
                    "-f", "lavfi", "-i", "sine=frequency=440:duration=1", "-shortest",
                    "-c:v", "mpeg4", "-pix_fmt", "yuv420p", "-c:a", "aac", str(video_path),
                ],
                capture_output=True,
                timeout=30,
                check=False,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr.decode(errors="replace"))
            service = MultimodalService(llm, output_root=Path(tmp) / "artifacts")
            result = service.process(
                user_id="alice", filename="sample.mp4", content=video_path.read_bytes(),
                content_type="video/mp4", prompt="概括画面",
            )
            artifact_text = service.artifact_for_user("alice", result["artifact"]["artifact_id"]).read_text()

        self.assertEqual(result["kind"], "video")
        self.assertGreaterEqual(len(result["frames"]), 1)
        self.assertLessEqual(len(result["frames"]), 6)
        self.assertEqual(result["parser_version"], "ffmpeg-keyframe-audio-v1")
        self.assertEqual(result["transcript"], "测试音轨。")
        llm.transcribe_audio.assert_called_once()
        self.assertIn("关键帧索引", artifact_text)
        self.assertIn("[timestamp=", llm.chat.call_args.args[0][0].content)

    def test_audio_generates_user_isolated_markdown_artifact(self):
        llm = MagicMock()
        llm.transcribe_audio.return_value = "第一句。\n\n第二句。"
        with tempfile.TemporaryDirectory() as tmp:
            service = MultimodalService(llm, output_root=Path(tmp))
            result = service.process(
                user_id="alice",
                filename="meeting.wav",
                content=b"RIFF0000WAVEdata",
                content_type="audio/wav",
                language="auto",
            )

            artifact_id = result["artifact"]["artifact_id"]
            alice_path = service.artifact_for_user("alice", artifact_id)
            self.assertIsNotNone(alice_path)
            self.assertIn("# 语音转写", alice_path.read_text(encoding="utf-8"))
            self.assertIn("第一句", alice_path.read_text(encoding="utf-8"))
            self.assertIsNone(service.artifact_for_user("bob", artifact_id))
            self.assertEqual(result["mode"], "multimodal")
            self.assertEqual([step["title"] for step in result["steps"]], [
                "识别附件任务", "语音模型转写", "输出转写结果",
            ])

    def test_multimodal_artifact_registers_once_in_workspace_and_legacy_download_works(self):
        class Workspace:
            enabled = True

            def __init__(self, root):
                self.root = Path(root)
                self.rows = {}

            def stage(self, content, *, owner_id, filename, content_type, kind):
                file_id = "wf-artifact"
                path = self.root / f"{file_id}.source"
                path.write_bytes(content)
                row = {
                    "file_id": file_id,
                    "user_id": owner_id,
                    "filename": filename,
                    "content_type": content_type,
                    "kind": kind,
                    "status": "staged",
                    "metadata": {},
                }
                self.rows[(owner_id, file_id)] = row
                return dict(row)

            def mark(self, file_id, *, owner_id, status, metadata=None, **_kwargs):
                row = self.rows[(owner_id, file_id)]
                row["status"] = status
                row["metadata"] = {**row["metadata"], **(metadata or {})}
                return dict(row)

            def list(self, *, owner_id, limit=200):
                return [
                    dict(row)
                    for (owner, _), row in self.rows.items()
                    if owner == owner_id
                ][:limit]

            def path_for(self, file_id, *, owner_id):
                if (owner_id, file_id) not in self.rows:
                    return None
                return self.root / f"{file_id}.source"

        llm = MagicMock()
        llm.transcribe_audio.return_value = "工作区转写。"
        with tempfile.TemporaryDirectory() as tmp:
            workspace = Workspace(Path(tmp))
            service = MultimodalService(
                llm,
                output_root=Path(tmp) / "legacy",
                workspace_repository=workspace,
            )
            result = service.process(
                user_id="alice",
                filename="meeting.wav",
                content=b"RIFF0000WAVEdata",
                content_type="audio/wav",
            )
            artifact_id = result["artifact"]["artifact_id"]
            path = service.artifact_for_user("alice", artifact_id)

            self.assertEqual(result["artifact"]["workspace_file_id"], "wf-artifact")
            self.assertEqual(
                result["artifact"]["download_path"],
                "/api/workspace/files/wf-artifact/download",
            )
            self.assertEqual(
                result["artifact"]["legacy_download_path"],
                f"/api/multimodal/artifacts/{artifact_id}",
            )
            self.assertIsNotNone(path)
            self.assertIn("工作区转写", path.read_text(encoding="utf-8"))
            self.assertFalse((Path(tmp) / "legacy").exists())
            self.assertIsNone(service.artifact_for_user("bob", artifact_id))

    def test_audio_question_is_answered_only_from_transcript(self):
        llm = MagicMock()
        llm.transcribe_audio.return_value = "张三负责周五前提交实验报告。"
        llm.chat.return_value = "行动项：张三在周五前提交实验报告。"
        with tempfile.TemporaryDirectory() as tmp:
            service = MultimodalService(llm, output_root=Path(tmp))
            result = service.process(
                user_id="alice", filename="meeting.wav", content=b"RIFF0000WAVEdata",
                content_type="audio/wav", prompt="总结行动项",
            )

            self.assertIn("基于转写的回答", result["answer"])
            self.assertIn("张三", result["answer"])
            sent = llm.chat.call_args.args[0][0].content
            self.assertIn("只根据转写回答", sent)

    def test_audio_can_use_one_post_transcription_web_enhancement(self):
        llm = MagicMock()
        llm.transcribe_audio.return_value = "讨论了 FastAPI Depends。"
        enhancer = MagicMock(return_value={
            "web_requested": True,
            "web_enhanced": True,
            "answer": "转写提到 Depends，官网将其用于依赖注入。",
            "search_results": [{"title": "FastAPI", "source_url": "https://fastapi.tiangolo.com/"}],
        })
        with tempfile.TemporaryDirectory() as tmp:
            service = MultimodalService(llm, output_root=Path(tmp), web_enhancer=enhancer)
            result = service.process(
                user_id="alice", filename="talk.wav", content=b"RIFF0000WAVEdata",
                content_type="audio/wav", prompt="结合官网核验", use_web=True,
            )
            artifact_text = service.artifact_for_user("alice", result["artifact"]["artifact_id"]).read_text()

        enhancer.assert_called_once()
        self.assertTrue(result["web_enhanced"])
        self.assertIn("联网核验", artifact_text)

    def test_image_processor_is_replaceable_for_future_media_extensions(self):
        service = MultimodalService(MagicMock(), output_root=Path("/tmp/unused"))
        service.register_processor("image", lambda **kwargs: {"success": True, "kind": "custom"})

        result = service.process(
            user_id="alice",
            filename="plot.png",
            content=b"\x89PNG\r\n\x1a\ncontent",
            content_type="image/png",
        )

        self.assertEqual(result["kind"], "custom")

    def test_image_web_enhancer_is_optional_and_preserves_structured_sources(self):
        llm = MagicMock()
        llm.analyze_image.return_value = "图中是某公开产品。"
        enhancer = MagicMock(return_value={
            "web_requested": True,
            "web_enhanced": True,
            "web_reason": "grounded",
            "web_query": "公开产品 官方资料",
            "answer": "结合图片和官网资料后的回答。",
            "search_results": [{"title": "官网", "source_url": "https://example.com"}],
            "tool_call": {"tool_name": "search_web", "success": True},
        })
        with tempfile.TemporaryDirectory() as tmp:
            service = MultimodalService(llm, output_root=Path(tmp), web_enhancer=enhancer)
            result = service.process(
                user_id="alice", filename="product.png", content=b"\x89PNG\r\n\x1a\ncontent",
                content_type="image/png", prompt="这是什么产品？", use_web=True,
            )

        enhancer.assert_called_once_with("这是什么产品？", "图中是某公开产品。")
        self.assertTrue(result["web_enhanced"])
        self.assertEqual(result["search_results"][0]["title"], "官网")
        self.assertIn("官网资料", result["answer"])
        self.assertEqual(result["mode"], "multimodal")
        self.assertIn("检索公开资料", [step["title"] for step in result["steps"]])
        self.assertIn("校验联网证据", [step["title"] for step in result["steps"]])

    def test_document_web_enhancer_combines_attachment_and_public_evidence(self):
        llm = MagicMock()
        llm.chat.return_value = "附件说明 FastAPI 使用 Depends 注入依赖。"
        enhancer = MagicMock(return_value={
            "web_requested": True,
            "web_enhanced": True,
            "web_reason": "grounded",
            "web_query": "FastAPI Depends official",
            "answer": "附件内容与官方资料相互印证。",
            "search_results": [{"title": "FastAPI", "source_url": "https://fastapi.tiangolo.com/"}],
            "tool_call": {"tool_name": "search_web", "success": True},
        })
        with tempfile.TemporaryDirectory() as tmp:
            service = MultimodalService(llm, output_root=Path(tmp), web_enhancer=enhancer)
            result = service.process(
                user_id="alice", filename="notes.md", content=b"# Depends\nDependency injection",
                content_type="text/markdown", prompt="结合官方资料解释 Depends", use_web=True,
            )

        enhancer.assert_called_once_with("结合官方资料解释 Depends", "附件说明 FastAPI 使用 Depends 注入依赖。")
        self.assertTrue(result["web_enhanced"])
        self.assertEqual(result["search_results"][0]["title"], "FastAPI")
        self.assertEqual(result["parser_version"], result["parser"])
        self.assertEqual(result["attachment_id"], result["artifact"]["artifact_id"])

    def test_multiple_attachments_are_parsed_separately_before_source_aware_synthesis(self):
        llm = MagicMock()
        llm.chat.side_effect = ["A 文件结论。", "B 文件结论。", "A 与 B 的差异已按文件列出。"]
        with tempfile.TemporaryDirectory() as tmp:
            service = MultimodalService(llm, output_root=Path(tmp))
            result = service.process_many(
                user_id="alice",
                attachments=[
                    {"filename": "a.md", "content": b"# A\nalpha", "content_type": "text/markdown"},
                    {"filename": "b.py", "content": b"def beta():\n    return 2\n", "content_type": "text/x-python"},
                ],
                prompt="比较两个附件",
            )

        self.assertEqual(result["kind"], "attachment_batch")
        self.assertEqual([item["filename"] for item in result["items"]], ["a.md", "b.py"])
        self.assertEqual(len(set(result["attachment_ids"])), 2)
        self.assertIn("A 与 B", result["answer"])
        synthesis = llm.chat.call_args_list[2].args[0][0].content
        self.assertIn('filename="a.md"', synthesis)
        self.assertIn('filename="b.py"', synthesis)
        self.assertIn("不要把不同附件", synthesis)
        self.assertEqual(result["parser_version"], "attachment-batch-v1")

    def test_image_result_exposes_provider_fallback_in_process_steps(self):
        llm = MagicMock()
        llm.analyze_image.return_value = "备用视觉模型完成解析。"
        llm.last_vision_route.return_value = {
            "capability": "vision",
            "selected_route": "mimo",
            "selected_provider": "mimo",
            "selected_model": "mimo-v2.5",
            "fallback_used": True,
            "attempts": [
                {"route": "primary", "status": "failed", "reason": "provider_unavailable"},
                {"route": "mimo", "status": "success", "reason": ""},
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            result = MultimodalService(llm, output_root=Path(tmp)).process(
                user_id="alice",
                filename="plot.png",
                content=b"\x89PNG\r\n\x1a\ncontent",
                content_type="image/png",
            )

        self.assertTrue(result["provider_route"]["fallback_used"])
        self.assertEqual(result["provider_route"]["selected_model"], "mimo-v2.5")
        self.assertIn("切换备用视觉通道", [step["title"] for step in result["steps"]])
        self.assertTrue(any("mimo-v2.5" in step["content"] for step in result["steps"]))

    def test_image_without_web_still_returns_structured_process_steps(self):
        llm = MagicMock()
        llm.analyze_image.return_value = "图片中是一份技术简历。"
        with tempfile.TemporaryDirectory() as tmp:
            service = MultimodalService(llm, output_root=Path(tmp))
            result = service.process(
                user_id="alice", filename="resume.png", content=b"\x89PNG\r\n\x1a\ncontent",
                content_type="image/png", prompt="解析这份简历", use_web=False,
            )

        self.assertEqual(result["mode"], "multimodal")
        self.assertEqual([step["type"] for step in result["steps"]], ["Thought", "Action", "Observation"])
        self.assertEqual(result["steps"][1]["title"], "视觉模型解析")

    def test_image_web_query_rejects_sensitive_values_and_non_public_images(self):
        agent = UnifiedAgent.__new__(UnifiedAgent)
        agent.llm = MagicMock()
        agent.llm.chat.side_effect = ["NONE", "张三 13800138000 公司"]

        self.assertEqual(agent._image_web_query("提取公式", "E=mc^2"), "")
        self.assertEqual(agent._image_web_query("查一下这个人", "联系人信息"), "")

    def test_web_source_rows_are_structured_for_source_panel(self):
        evidence = """## 子问题：测试\n1. 官方说明\nhttps://example.com/docs\n可核验内容\n\n2. 新闻稿\nhttps://example.org/news\n最新信息"""
        rows = UnifiedAgent._web_source_rows(evidence)

        self.assertEqual([row["title"] for row in rows], ["官方说明", "新闻稿"])
        self.assertEqual(rows[0]["source_type"], "web")

    def test_recent_multimodal_turns_are_inserted_before_followup_question(self):
        history = [Message(role="user", content="我怎么感觉这张图更像奥拉星的场景呢？")]
        contexts = [{
            "kind": "image",
            "filename": "game.jpg",
            "prompt": "这是什么游戏的图片？",
            "answer": "这是《洛克王国》的游戏截图，画面是游戏内的大启之塔。",
        }]

        updated = UnifiedAgent._history_with_multimodal_context(history, contexts)

        self.assertEqual([message.role for message in updated], ["user", "assistant", "user"])
        self.assertIn("game.jpg", updated[0].content)
        self.assertIn('attachment_status count="1"', updated[0].content)
        self.assertIn("洛克王国", updated[1].content)
        self.assertIn("外部事实需要单独检索核验", updated[1].content)
        self.assertIn("奥拉星", updated[2].content)

    def test_multiple_attachment_contexts_keep_source_identity_and_repair_legacy_pdf(self):
        history = [Message(role="user", content="比较 PDF 和 PPT 的结论")]
        contexts = [
            {
                "kind": "image",
                "filename": "paper.pdf",
                "artifact_id": "doc-1",
                "answer": "PDF 结论",
            },
            {
                "kind": "document",
                "document_kind": "pptx",
                "filename": "slides.pptx",
                "artifact_id": "doc-2",
                "answer": "PPT 结论",
            },
        ]

        updated = UnifiedAgent._history_with_multimodal_context(history, contexts)

        self.assertEqual([message.role for message in updated], ["user", "assistant", "user", "assistant", "user"])
        self.assertIn("PDF 文档", updated[0].content)
        self.assertIn("doc-1", updated[1].content)
        self.assertIn("PPTX 文档", updated[2].content)
        self.assertIn("doc-2", updated[3].content)
        self.assertEqual(updated[-1].content, "比较 PDF 和 PPT 的结论")

    def test_rag_generation_keeps_attachment_history_in_model_context(self):
        class FakeRag:
            def __init__(self):
                self._request_lock = None
                self._generate_fn = lambda _system, _user: "old-generator"
                self._active_owner_id = "shared"
                self._active_document_ids = set()

            def set_generate_fn(self, fn):
                self._generate_fn = fn

            def query(self, question, cancellation_callback=None):
                return self._generate_fn("知识库系统提示", f"知识库证据与问题：{question}"), [{"title": "我的简历"}]

            def diagnostics(self):
                return {"status": "ok", "result_count": 1}

        agent = UnifiedAgent.__new__(UnifiedAgent)
        agent.rag = FakeRag()
        agent.llm = MagicMock()
        agent.llm.chat.return_value = "已比较图片候选人与知识库简历"
        agent._request_local = SimpleNamespace(
            user_id="alice", selected_document_ids=set(), cancel_event=threading.Event(),
        )
        history = [
            Message(role="user", content="[此前上传的图片：candidate.jpg]"),
            Message(role="assistant", content="图片候选人的项目经历"),
            Message(role="user", content="和我的简历相比，谁更适合秋招？"),
        ]
        original_generator = agent.rag._generate_fn

        answer, rows, diagnostics = agent.rag_query_with_diagnostics(
            "和我的简历相比，谁更适合秋招？", history,
        )

        self.assertIn("已比较", answer)
        self.assertEqual(rows[0]["title"], "我的简历")
        self.assertEqual(diagnostics["status"], "ok")
        messages = agent.llm.chat.call_args.args[0]
        self.assertIn("candidate.jpg", messages[0].content)
        self.assertIn("图片候选人的项目经历", messages[1].content)
        self.assertIn("知识库证据", messages[-1].content)
        self.assertIs(agent.rag._generate_fn, original_generator)

    def test_hybrid_web_degradation_keeps_attachment_history_for_rag_generation(self):
        agent = UnifiedAgent.__new__(UnifiedAgent)
        agent.rag_retrieve_with_diagnostics = MagicMock(return_value=(
            [{"title": "我的简历"}], "知识库简历证据", {"status": "ok"},
        ))
        agent._contextual_web_search_query = MagicMock(return_value="2026 秋招 Agent JD")
        agent._collect_web_evidence = MagicMock(return_value=("", {"success": False}))
        agent._filter_web_evidence_for_query = lambda evidence, _query: evidence
        agent.rag_query_with_diagnostics = MagicMock(return_value=(
            "融合后的知识库回答", [{"title": "我的简历"}], {"status": "ok"},
        ))
        history = [Message(role="assistant", content="图片候选人的项目经历")]

        agent._chat_with_hybrid_search("比较两份简历", history)

        agent.rag_query_with_diagnostics.assert_called_once_with("比较两份简历", history)


if __name__ == "__main__":
    unittest.main()
