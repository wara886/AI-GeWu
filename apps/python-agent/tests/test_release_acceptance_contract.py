import unittest
from unittest.mock import patch

from scripts.release_acceptance import (
    AcceptanceRun,
    _contains_cmax_formula,
    _looks_like_cooking_answer,
    _model_unavailable,
)


class ReleaseAcceptanceContractTests(unittest.TestCase):
    def test_semantic_answer_checks_accept_valid_wording_and_latex(self):
        self.assertTrue(_looks_like_cooking_answer("猪肉切块后加料酒和生抽，小火煮熟，最后大火收汁即可。"))
        self.assertFalse(_looks_like_cooking_answer("这个问题无法回答，请换一个问题。"))
        self.assertTrue(_contains_cmax_formula(r"$$C_{\max}=\frac{1}{\sin^2\theta_a}$$"))
        self.assertFalse(_contains_cmax_formula("CPC 的聚光比取决于接收角。"))
        self.assertTrue(_model_unavailable("模型服务暂时不可用，请稍后重试。"))
        self.assertTrue(_model_unavailable("这是模拟 LLM 回复"))
        self.assertFalse(_model_unavailable("这是正常模型回答。"))

    def test_external_tools_accepts_dedicated_web_mode(self):
        responses = iter(
            [
                (200, {
                    "mode": "tool",
                    "answer": "杭州天气晴",
                    "tool_call": {"success": True, "tool_name": "get_weather"},
                }),
                (200, {
                    "mode": "web",
                    "answer": "FastAPI Depends 官方文档",
                    "tool_call": {"success": True, "tool_name": "search_web"},
                }),
            ]
        )
        run = AcceptanceRun("http://127.0.0.1:8080", include_external=True)
        run._primary = ("test-token", "test-user")

        with patch("scripts.release_acceptance._request_json", side_effect=lambda *_args, **_kwargs: next(responses)):
            detail = run.external_tools()

        self.assertEqual(detail, "tools=get_weather,search_web")


if __name__ == "__main__":
    unittest.main()
