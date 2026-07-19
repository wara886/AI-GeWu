import tempfile
import unittest
from pathlib import Path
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
        with self.assertRaisesRegex(ValueError, "仅支持"):
            service.process(
                user_id="alice", filename="clip.mp4", content=b"video", content_type="video/mp4",
            )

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
        self.assertIn("洛克王国", updated[1].content)
        self.assertIn("不得自行补充", updated[1].content)
        self.assertIn("奥拉星", updated[2].content)


if __name__ == "__main__":
    unittest.main()
