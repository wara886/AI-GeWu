import importlib.util
import hashlib
from io import BytesIO
import json
import threading
import sys
import tempfile
import time
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock, patch

APP_ROOT = Path(__file__).resolve().parents[1]
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from internal.skills.paper_daily import PaperDailyDigestRunner
from internal.skills.skillhub import SkillHubService

try:
    from pypdf import PdfWriter
except ImportError:
    from pypdf import PdfWriter


FETCH_SCRIPT = APP_ROOT / "internal" / "skills" / "catalog" / "paper-daily-digest" / "scripts" / "fetch_papers.py"
BUILD_SCRIPT = APP_ROOT / "internal" / "skills" / "catalog" / "paper-daily-digest" / "scripts" / "build_digest_docx.py"


def load_fetch_module():
    spec = importlib.util.spec_from_file_location("paper_daily_fetch_dedup_test", FETCH_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def load_build_module():
    spec = importlib.util.spec_from_file_location("paper_daily_build_test", BUILD_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def write_pdf(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"%PDF" + content)


def paper(track: str, index: int, path: Path) -> dict:
    return {
        "track": track,
        "title": f"{track} paper {index}",
        "doi": f"10.1000/{track}.{index}",
        "arxiv_id": "",
        "landing_url": f"https://example.org/{track}/{index}",
        "pdf_url": f"https://example.org/{track}/{index}.pdf",
        "pdf_path": str(path.resolve()),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


class PaperDailyDedupTests(unittest.TestCase):
    def test_long_running_command_emits_heartbeats(self):
        beats = []

        result = PaperDailyDigestRunner._execute_command(
            [sys.executable, "-c", "import time; time.sleep(0.65)"],
            cwd=str(APP_ROOT),
            timeout=3,
            cancel_event=threading.Event(),
            heartbeat=lambda: beats.append(time.monotonic()),
            heartbeat_interval=0.1,
        )

        self.assertEqual(result.returncode, 0)
        self.assertGreaterEqual(len(beats), 2)

    def test_analysis_callback_emits_heartbeats_without_changing_result(self):
        with tempfile.TemporaryDirectory() as tmp:
            runner = PaperDailyDigestRunner(
                llm=MagicMock(),
                skillhub=MagicMock(),
                app_root=str(APP_ROOT),
                output_root=str(Path(tmp) / "papers"),
                enable_scheduler=False,
            )
            second_heartbeat = threading.Event()

            def record_heartbeat(_task_id):
                if runner._heartbeat.call_count >= 2:
                    second_heartbeat.set()

            runner._heartbeat = MagicMock(side_effect=record_heartbeat)

            result = runner._call_with_heartbeat(
                "analysis-task",
                lambda: (self.assertTrue(second_heartbeat.wait(1.0)), "analyzed")[1],
                heartbeat_interval=0.1,
            )

            self.assertEqual(result, "analyzed")
            self.assertGreaterEqual(runner._heartbeat.call_count, 2)
            runner.shutdown()

    def test_failed_task_collects_only_valid_partial_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = root / "papers" / "alice" / "2026-07-17" / "partial"
            valid_pdf = run_dir / "non-imaging-optics" / "valid.pdf"
            invalid_pdf = run_dir / "ai-agent" / "invalid.pdf"
            write_pdf(valid_pdf, b"-valid")
            invalid_pdf.parent.mkdir(parents=True, exist_ok=True)
            invalid_pdf.write_bytes(b"not-a-pdf")
            manifest_path = run_dir / "manifest.json"
            analysis_path = run_dir / "analysis.json"
            manifest_path.write_text(
                json.dumps({
                    "complete": False,
                    "papers": [
                        {"track": "non-imaging-optics", "pdf_path": str(valid_pdf)},
                        {"track": "ai-agent", "pdf_path": str(invalid_pdf)},
                    ],
                }),
                encoding="utf-8",
            )
            analysis_path.write_text(json.dumps({"papers": []}), encoding="utf-8")

            runner = PaperDailyDigestRunner(
                llm=MagicMock(),
                skillhub=MagicMock(),
                app_root=str(APP_ROOT),
                output_root=str(root / "papers"),
                enable_scheduler=False,
            )
            runner._tasks["partial"] = {
                "task_id": "partial",
                "user_id": "alice",
                "run_dir": str(run_dir),
                "paper_count": 4,
            }

            partial = runner._collect_partial_artifacts("partial")

            self.assertEqual(partial["downloaded_papers"], 1)
            self.assertEqual(partial["expected_papers"], 4)
            self.assertEqual(partial["artifacts"]["pdfs"], [str(valid_pdf.resolve())])
            self.assertEqual(partial["artifacts"]["manifest"], str(manifest_path.resolve()))
            self.assertEqual(partial["artifacts"]["analysis"], str(analysis_path.resolve()))
            self.assertNotIn("digest", partial["artifacts"])
            runner.shutdown()

    def test_partial_artifact_collection_tolerates_non_object_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = root / "papers" / "alice" / "2026-07-17" / "invalid"
            run_dir.mkdir(parents=True)
            (run_dir / "manifest.json").write_text("[]", encoding="utf-8")
            runner = PaperDailyDigestRunner(
                llm=MagicMock(),
                skillhub=MagicMock(),
                app_root=str(APP_ROOT),
                output_root=str(root / "papers"),
                enable_scheduler=False,
            )
            runner._tasks["invalid"] = {
                "task_id": "invalid",
                "user_id": "alice",
                "run_dir": str(run_dir),
                "paper_count": 4,
            }

            partial = runner._collect_partial_artifacts("invalid")

            self.assertFalse(partial["available"])
            self.assertEqual(partial["artifacts"], {})
            runner.shutdown()

    def test_failure_summary_is_structured_by_stage(self):
        timeout = PaperDailyDigestRunner._failure_summary(
            RuntimeError("timeout after 420s"),
            stage="discovery",
        )
        analysis = PaperDailyDigestRunner._failure_summary(
            RuntimeError("论文分析失败"),
            stage="analysis",
        )

        self.assertEqual(timeout["code"], "timeout")
        self.assertTrue(timeout["recoverable"])
        self.assertEqual(analysis["code"], "analysis_failed")
        self.assertEqual(analysis["stage"], "analysis")

    def test_incomplete_discovery_failure_exposes_downloaded_pdfs_for_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            skillhub = SkillHubService(str(root / "skillhub"), enabled=True)
            skillhub.install("paper-daily-digest", user_id="alice")
            runner = PaperDailyDigestRunner(
                llm=MagicMock(),
                skillhub=skillhub,
                app_root=str(APP_ROOT),
                output_root=str(root / "papers"),
                enable_scheduler=False,
            )
            runner._executor.submit = MagicMock()
            accepted = runner.start(
                user_id="alice",
                run_date="2026-07-17",
                per_track=2,
            )
            run_dir = Path(accepted["run_dir"])

            def incomplete_fetch(_command, **_kwargs):
                pdf_path = run_dir / "ai-agent" / "partial.pdf"
                write_pdf(pdf_path, b"-partial")
                (run_dir / "manifest.json").write_text(
                    json.dumps({
                        "complete": False,
                        "papers": [{
                            "track": "ai-agent",
                            "title": "Partial paper",
                            "pdf_path": str(pdf_path),
                        }],
                        "errors": ["OpenAlex timeout"],
                    }),
                    encoding="utf-8",
                )
                return MagicMock(returncode=0, stdout="", stderr="")

            with patch.object(runner, "_execute_command", side_effect=incomplete_fetch):
                runner._run(accepted["task_id"], "")

            status = runner.status(accepted["task_id"], user_id="alice")
            self.assertEqual(status["status"], "failed")
            self.assertEqual(status["failure"]["code"], "source_unavailable")
            self.assertTrue(status["failure"]["recoverable"])
            self.assertEqual(status["partial_result"]["downloaded_papers"], 1)
            self.assertEqual(len(status["artifacts"]["pdfs"]), 1)
            self.assertIn("已保留 1 篇合法 PDF", status["message"])
            runner.shutdown()

    def test_request_honors_session_deadline_and_uses_bounded_retry(self):
        module = load_fetch_module()
        session = MagicMock()
        session._agi_deadline = module.time.monotonic() - 1

        with self.assertRaisesRegex(TimeoutError, "deadline"):
            module.request(session, "https://example.org", timeout=(6, 25))

        session._agi_deadline = None
        response = MagicMock(status_code=503)
        session.get.side_effect = [response, response]
        with patch.object(module.time, "sleep", return_value=None):
            with self.assertRaises(RuntimeError):
                module.request(session, "https://example.org", timeout=(1, 1))
        self.assertEqual(session.get.call_count, 2)

    def test_analysis_json_retries_after_non_json_model_output(self):
        class FlakyLLM:
            def __init__(self):
                self.calls = 0

            def chat_json(self, messages, system_prompt="", max_completion_tokens=4096):
                self.calls += 1
                return "模型服务暂时不可用" if self.calls == 1 else '{"one_liner":"ok"}'

        runner = object.__new__(PaperDailyDigestRunner)
        runner.llm = FlakyLLM()

        result = runner._request_analysis_json("paper", "strict json")

        self.assertEqual(result["one_liner"], "ok")
        self.assertEqual(runner.llm.calls, 2)

    def test_analysis_json_parser_accepts_fence_and_surrounding_text(self):
        raw = '分析完成：```json\n{"one_liner":"ok", "results": []}\n```\n以上。'

        result = PaperDailyDigestRunner._parse_json_object(raw)

        self.assertEqual(result["one_liner"], "ok")

    def test_analysis_json_failure_contains_attempt_diagnostics(self):
        class InvalidLLM:
            def chat_json(self, messages, system_prompt="", max_completion_tokens=4096):
                return "模型输出被截断"

        runner = object.__new__(PaperDailyDigestRunner)
        runner.llm = InvalidLLM()

        with self.assertRaisesRegex(RuntimeError, "已尝试 2 次；错误类型：AnalysisJSONError, AnalysisJSONError"):
            runner._request_analysis_json("paper", "strict json")

    def test_failed_chunk_fallback_is_explicit_and_not_reported_as_verified(self):
        fallback = PaperDailyDigestRunner._fallback_chunk_analysis("第 2/2 个证据块未生成合法 JSON")

        self.assertEqual(fallback["results"], [])
        self.assertIn("analysis_warning", fallback)
        self.assertEqual(fallback["one_liner"], "未报告")

    def test_chunk_merge_falls_back_to_bounded_deterministic_merge(self):
        class InvalidLLM:
            def chat_json(self, messages, system_prompt="", max_completion_tokens=4096):
                return "not-json"

        runner = object.__new__(PaperDailyDigestRunner)
        runner.llm = InvalidLLM()
        analyses = [
            {
                "one_liner": "结论 A", "overview_zh": "概述 A", "abstract_zh": "摘要 A",
                "why_read": "值得看图 2 的方法对比，适合做复现实验的读者。",
                "innovations": ["创新 A"], "method": "方法 A", "data_setup": "设置 A",
                "baselines": ["基线 A"], "limitations": ["局限 A"], "reproducibility": "代码 A",
                "results": [{"metric": "Accuracy", "value": "91%", "evidence_location": "p. 3", "evidence_quote": "x" * 300}],
            },
            {
                "one_liner": "结论 B", "overview_zh": "概述 B", "abstract_zh": "摘要 B",
                "why_read": "值得看表 3 的消融结果，适合评估 Agent 的读者。",
                "innovations": ["创新 B"], "method": "方法 B", "data_setup": "设置 B",
                "baselines": ["基线 B"], "limitations": ["局限 B"], "reproducibility": "代码 B",
                "results": [{"metric": "Latency", "value": "12ms", "evidence_location": "p. 9", "evidence_quote": "evidence"}],
            },
        ]

        merged = runner._merge_chunk_analyses({"title": "Paper"}, analyses)

        self.assertEqual(merged["merge_fallback"], "deterministic_local")
        self.assertEqual(len(merged["results"]), 2)
        self.assertLessEqual(len(merged["results"][0]["evidence_quote"]), 160)
        self.assertIn("创新 A", merged["innovations"])
        self.assertIn("图 2", merged["why_read"])

    def test_retry_reuses_the_failed_tasks_downloaded_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            skillhub = SkillHubService(str(root / "skillhub"), enabled=True)
            skillhub.install("paper-daily-digest", user_id="alice")
            runner = PaperDailyDigestRunner(
                llm=MagicMock(), skillhub=skillhub, app_root=str(APP_ROOT),
                output_root=str(root / "papers"), enable_scheduler=False,
            )
            source_dir = runner._task_run_dir("alice", "2026-07-17", "failed")
            papers = []
            for track in ("non-imaging-optics", "ai-agent"):
                for index in (1, 2):
                    path = source_dir / track / f"{index}.pdf"
                    write_pdf(path, f"-{track}-{index}".encode())
                    papers.append(paper(track, index, path))
            source_dir.mkdir(parents=True, exist_ok=True)
            (source_dir / "manifest.json").write_text(
                json.dumps({"complete": True, "papers": papers}), encoding="utf-8",
            )
            runner._tasks["failed"] = {
                "task_id": "failed", "user_id": "alice", "date": "2026-07-17",
                "papers_per_track": 2, "force_new": False, "status": "failed",
                "run_dir": str(source_dir),
            }
            runner._executor.submit = MagicMock()

            retried = runner.retry("failed", user_id="alice")
            manifest = runner._load_retry_manifest(runner._tasks[retried["task_id"]], 4)

            self.assertEqual(runner._tasks[retried["task_id"]]["retry_of"], "failed")
            self.assertTrue(manifest["reused_downloads"])
            self.assertEqual(len(manifest["papers"]), 4)

    def test_retry_copies_partial_pdfs_into_new_immutable_task_and_supersedes_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            skillhub = SkillHubService(str(root / "skillhub"), enabled=True)
            skillhub.install("paper-daily-digest", user_id="alice")
            runner = PaperDailyDigestRunner(
                llm=MagicMock(), skillhub=skillhub, app_root=str(APP_ROOT),
                output_root=str(root / "papers"), enable_scheduler=False,
            )
            source_dir = runner._task_run_dir("alice", "2026-07-17", "partial-source")
            papers = []
            for index, track in enumerate(("non-imaging-optics", "ai-agent"), start=1):
                path = source_dir / track / f"{index}.pdf"
                write_pdf(path, f"-{track}".encode())
                papers.append(paper(track, index, path))
            (source_dir / "manifest.json").write_text(
                json.dumps({"complete": False, "papers": papers}), encoding="utf-8",
            )
            runner._tasks["partial-source"] = {
                "task_id": "partial-source", "user_id": "alice", "date": "2026-07-17",
                "papers_per_track": 2, "paper_count": 4, "status": "failed",
                "run_dir": str(source_dir), "updated_at": "2026-07-17T10:00:00+08:00",
            }
            runner._executor.submit = MagicMock()

            retried = runner.retry("partial-source", user_id="alice")
            manifest = runner._load_retry_manifest(runner._tasks[retried["task_id"]], 4)

            self.assertEqual(runner._tasks["partial-source"]["status"], "superseded")
            self.assertEqual(runner._tasks["partial-source"]["superseded_by"], retried["task_id"])
            self.assertTrue(manifest["partial_retry"])
            self.assertEqual(manifest["partial_reused_count"], 2)
            target_root = Path(runner._tasks[retried["task_id"]]["run_dir"]).resolve()
            self.assertTrue(all(Path(item["pdf_path"]).resolve().is_relative_to(target_root) for item in manifest["papers"]))
            runner.shutdown()

    def test_start_today_automatically_resumes_latest_valid_failed_download(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            skillhub = SkillHubService(str(root / "skillhub"), enabled=True)
            skillhub.install("paper-daily-digest", user_id="alice")
            runner = PaperDailyDigestRunner(
                llm=MagicMock(), skillhub=skillhub, app_root=str(APP_ROOT),
                output_root=str(root / "papers"), enable_scheduler=False,
            )
            source_dir = runner._task_run_dir("alice", "2026-07-17", "failed")
            papers = []
            for track in ("non-imaging-optics", "ai-agent"):
                for index in (1, 2):
                    path = source_dir / track / f"{index}.pdf"
                    write_pdf(path, f"-{track}-{index}".encode())
                    papers.append(paper(track, index, path))
            (source_dir / "manifest.json").write_text(
                json.dumps({"complete": True, "papers": papers}), encoding="utf-8",
            )
            runner._tasks["failed"] = {
                "task_id": "failed", "user_id": "alice", "date": "2026-07-17",
                "papers_per_track": 2, "status": "failed", "created_at": "2026-07-17T09:00:00+08:00",
                "run_dir": str(source_dir),
            }
            runner._executor.submit = MagicMock()

            resumed = runner.start(user_id="alice", run_date="2026-07-17", per_track=2)

            self.assertEqual(runner._tasks[resumed["task_id"]]["retry_of"], "failed")
            runner.shutdown()

    def test_retry_latest_skips_incomplete_cancelled_task(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            skillhub = SkillHubService(str(root / "skillhub"), enabled=True)
            skillhub.install("paper-daily-digest", user_id="alice")
            runner = PaperDailyDigestRunner(
                llm=MagicMock(), skillhub=skillhub, app_root=str(APP_ROOT),
                output_root=str(root / "papers"), enable_scheduler=False,
            )
            source_dir = runner._task_run_dir("alice", "2026-07-17", "failed-valid")
            papers = []
            for track in ("non-imaging-optics", "ai-agent"):
                for index in (1, 2):
                    path = source_dir / track / f"{index}.pdf"
                    write_pdf(path, f"-{track}-{index}".encode())
                    papers.append(paper(track, index, path))
            (source_dir / "manifest.json").write_text(
                json.dumps({"complete": True, "papers": papers}), encoding="utf-8",
            )
            runner._tasks.update({
                "failed-valid": {
                    "task_id": "failed-valid", "user_id": "alice", "date": "2026-07-17",
                    "papers_per_track": 2, "paper_count": 4, "status": "failed",
                    "updated_at": "2026-07-17T23:00:00+08:00", "run_dir": str(source_dir),
                },
                "cancelled-empty": {
                    "task_id": "cancelled-empty", "user_id": "alice", "date": "2026-07-18",
                    "papers_per_track": 2, "paper_count": 4, "status": "cancelled",
                    "updated_at": "2026-07-18T09:00:00+08:00", "run_dir": str(root / "empty"),
                },
            })
            runner._executor.submit = MagicMock()

            resumed = runner.retry_latest(user_id="alice")

            self.assertEqual(runner._tasks[resumed["task_id"]]["retry_of"], "failed-valid")
            runner.shutdown()

    def test_task_listing_is_user_isolated_and_recent_first(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            skillhub = SkillHubService(str(root / "skillhub"), enabled=True)
            runner = PaperDailyDigestRunner(
                llm=MagicMock(), skillhub=skillhub, app_root=str(APP_ROOT),
                output_root=str(root / "papers"), enable_scheduler=False,
            )
            runner._tasks = {
                "old": {"task_id": "old", "user_id": "alice", "owner_hash": runner._owner_hash("alice"), "updated_at": "2026-07-16"},
                "new": {"task_id": "new", "user_id": "alice", "owner_hash": runner._owner_hash("alice"), "updated_at": "2026-07-17"},
                "foreign": {"task_id": "foreign", "user_id": "bob", "owner_hash": runner._owner_hash("bob"), "updated_at": "2026-07-18"},
            }

            tasks = runner.list_tasks(user_id="alice", limit=10)

            self.assertEqual([item["task_id"] for item in tasks], ["new", "old"])
            runner.shutdown()

    def test_scanned_page_uses_ocr_and_preserves_table_structure(self):
        runner = object.__new__(PaperDailyDigestRunner)
        empty_page = MagicMock()
        empty_page.extract_text.return_value = ""
        fake_reader = MagicMock(pages=[empty_page])
        with patch("internal.skills.paper_daily.PdfReader", return_value=fake_reader), patch.object(
            runner, "_ocr_page", return_value="OCR recovered acceptance angle 30 degrees"
        ), patch.object(
            runner, "_extract_page_tables", return_value=[[[['Metric', 'Value'], ['Efficiency', '91%']]]]
        ):
            pages, diagnostics = runner._extract_document(Path("scanned.pdf"))

        self.assertIn("OCR recovered", pages[0])
        self.assertIn("[Table 1]", pages[0])
        self.assertIn("Efficiency | 91%", pages[0])
        self.assertEqual(diagnostics["ocr_pages"], [1])
        self.assertEqual(diagnostics["table_count"], 1)

    def test_result_verification_requires_metric_value_and_baseline_context(self):
        result = [{
            "metric": "Accuracy", "value": "91%", "baseline": "88%",
            "evidence_location": "p. 1, Table 2", "evidence_quote": "Accuracy 91% versus baseline 88%",
        }]
        pages = [
            "We enrolled 91 participants and used 88 examples for calibration.",
            "Table 2. Accuracy 91% versus baseline 88% on the held-out benchmark.",
        ]

        verified = PaperDailyDigestRunner._verify_results(result, pages)

        self.assertTrue(verified[0]["evidence_verified"])
        self.assertEqual(verified[0]["evidence_page"], 2)
        self.assertEqual(verified[0]["verification_matches"]["metric"], True)
        self.assertEqual(verified[0]["verification_matches"]["baseline"], True)

    def test_figure_pipeline_explains_why_no_chart_is_generated(self):
        path, caption, reason = PaperDailyDigestRunner._build_result_figure(
            Path("paper.pdf"),
            [{"metric": "Accuracy", "value": "91%", "baseline": "88%", "evidence_verified": False}],
        )

        self.assertEqual(path, "")
        self.assertEqual(caption, "")
        self.assertIn("未通过联合证据核验", reason)

    def test_runner_has_cross_user_workers_and_reuses_content_analysis_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            skillhub = SkillHubService(str(root / "skillhub"), enabled=True)
            runner = PaperDailyDigestRunner(
                llm=MagicMock(), skillhub=skillhub, app_root=str(APP_ROOT),
                output_root=str(root / "papers"), enable_scheduler=False,
            )
            self.assertGreaterEqual(runner._executor._max_workers, 2)
            self.assertIsNot(runner._user_lock("alice"), runner._user_lock("bob"))

            pdf = root / "paper.pdf"
            content = b"%PDF-cached-analysis"
            pdf.write_bytes(content)
            sha = hashlib.sha256(content).hexdigest()
            cache_root = root / "cache"
            cache_root.mkdir()
            cached = {
                "title": "Cached paper", "overview_zh": "cached", "results": [],
                "pdf_path": "/old/path.pdf", "sha256": sha, "analysis_schema_version": 3,
            }
            (cache_root / f"{sha}.json").write_text(json.dumps(cached), encoding="utf-8")

            result = runner._analyze_paper({"pdf_path": str(pdf), "sha256": sha}, cache_root=cache_root)

            self.assertTrue(result["analysis_cache_hit"])
            self.assertEqual(result["pdf_path"], str(pdf.resolve()))
            runner.llm.chat.assert_not_called()
            runner.shutdown()

    def test_retention_expires_old_terminal_task_and_removes_only_its_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            skillhub = SkillHubService(str(root / "skillhub"), enabled=True)
            runner = PaperDailyDigestRunner(
                llm=MagicMock(), skillhub=skillhub, app_root=str(APP_ROOT),
                output_root=str(root / "papers"), enable_scheduler=False,
            )
            old_dir = runner._task_run_dir("alice", "2026-05-01", "old")
            old_dir.mkdir(parents=True)
            (old_dir / "digest.docx").write_bytes(b"old")
            runner._tasks["old"] = {
                "task_id": "old", "user_id": "alice", "owner_hash": runner._owner_hash("alice"),
                "date": "2026-05-01", "status": "completed", "run_dir": str(old_dir),
                "artifacts": {"report": str(old_dir / "digest.docx")},
            }

            removed = runner._cleanup_expired_tasks(datetime.fromisoformat("2026-07-14T08:00:00+08:00"))

            self.assertEqual(removed, 1)
            self.assertFalse(old_dir.exists())
            self.assertEqual(runner._tasks["old"]["status"], "expired")
            self.assertEqual(runner._tasks["old"]["artifacts"], {})
            runner.shutdown()

    def test_invalid_completed_task_is_superseded_and_replacement_uses_immutable_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            skillhub = SkillHubService(str(root / "skillhub"), enabled=True)
            skillhub.install("paper-daily-digest", user_id="alice")
            runner = PaperDailyDigestRunner(
                llm=MagicMock(),
                skillhub=skillhub,
                app_root=str(APP_ROOT),
                output_root=str(root / "papers"),
                enable_scheduler=False,
            )
            stale_dir = runner._run_dir("alice", "2026-07-14")
            runner._tasks["stale"] = {
                "task_id": "stale",
                "user_id": "alice",
                "owner_hash": runner._owner_hash("alice"),
                "date": "2026-07-14",
                "status": "completed",
                "created_at": "2026-07-14T08:00:00+08:00",
                "run_dir": str(stale_dir),
                "artifacts": {"report": str(stale_dir / "missing.docx")},
            }
            runner._executor.submit = MagicMock()

            result = runner.start(user_id="alice", run_date="2026-07-14", per_track=2)

            self.assertEqual(runner._tasks["stale"]["status"], "superseded")
            self.assertEqual(runner._tasks["stale"]["superseded_by"], result["task_id"])
            self.assertNotEqual(result["run_dir"], str(stale_dir))
            self.assertIn(result["task_id"], Path(result["run_dir"]).parts)
            self.assertEqual(Path(result["run_dir"]).name, "2026-07-14")
            runner.shutdown()

    def test_completed_same_day_task_is_reused_and_stale_pdf_is_removed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            skillhub = SkillHubService(str(root / "skillhub"), enabled=True)
            skillhub.install("paper-daily-digest", user_id="alice")
            runner = PaperDailyDigestRunner(
                llm=MagicMock(),
                skillhub=skillhub,
                app_root=str(APP_ROOT),
                output_root=str(root / "papers"),
                enable_scheduler=False,
            )
            run_dir = runner._run_dir("alice", "2026-07-14")
            papers = []
            for track in ("non-imaging-optics", "ai-agent"):
                for index in (1, 2):
                    path = run_dir / track / f"{index:02d}.pdf"
                    write_pdf(path, f"-{track}-{index}".encode())
                    papers.append(paper(track, index, path))
            stale = run_dir / "ai-agent" / "99-stale.pdf"
            write_pdf(stale, b"-stale")
            manifest = run_dir / "manifest.json"
            digest = run_dir / "digest.json"
            report = run_dir / "digest.docx"
            manifest.write_text(json.dumps({"complete": True, "papers": papers}), encoding="utf-8")
            digest.write_text("{}", encoding="utf-8")
            report.write_bytes(b"docx")
            runner._tasks["existing"] = {
                "task_id": "existing",
                "user_id": "alice",
                "owner_hash": runner._owner_hash("alice"),
                "date": "2026-07-14",
                "status": "completed",
                "created_at": "2026-07-14T08:00:00+08:00",
                "run_dir": str(run_dir),
                "artifacts": {
                    "pdfs": [item["pdf_path"] for item in papers],
                    "manifest": str(manifest),
                    "digest": str(digest),
                    "report": str(report),
                },
            }
            runner._completed_task_is_reusable = MagicMock(return_value=True)
            runner._executor.submit = MagicMock()

            result = runner.start(user_id="alice", run_date="2026-07-14", per_track=2)

            self.assertEqual(result["task_id"], "existing")
            self.assertTrue(result["reused_existing"])
            self.assertFalse(stale.exists())
            runner._executor.submit.assert_not_called()
            runner.shutdown()

    def test_stale_completed_report_is_rebuilt_from_existing_pdfs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            skillhub = SkillHubService(str(root / "skillhub"), enabled=True)
            skillhub.install("paper-daily-digest", user_id="alice")
            runner = PaperDailyDigestRunner(
                llm=MagicMock(), skillhub=skillhub, app_root=str(APP_ROOT),
                output_root=str(root / "papers"), enable_scheduler=False,
            )
            run_dir = runner._task_run_dir("alice", "2026-07-14", "legacy")
            papers = []
            for index, track in enumerate(("non-imaging-optics", "ai-agent"), start=1):
                path = run_dir / track / f"{index:02d}.pdf"
                write_pdf(path, f"-{track}".encode())
                papers.append(paper(track, index, path))
            manifest = run_dir / "manifest.json"
            manifest.write_text(json.dumps({"complete": True, "papers": papers}), encoding="utf-8")
            analysis = run_dir / "analysis.json"
            digest = run_dir / "digest.json"
            report = run_dir / "legacy.docx"
            analysis.write_text(json.dumps({"papers": []}), encoding="utf-8")
            digest.write_text(json.dumps({"papers": []}), encoding="utf-8")
            report.write_bytes(b"legacy")
            runner._tasks["legacy"] = {
                "task_id": "legacy", "user_id": "alice", "owner_hash": runner._owner_hash("alice"),
                "date": "2026-07-14", "status": "completed", "created_at": "2026-07-14T08:00:00+08:00",
                "papers_per_track": 1, "paper_count": 2, "run_dir": str(run_dir),
                "artifacts": {
                    "pdfs": [item["pdf_path"] for item in papers], "manifest": str(manifest),
                    "analysis": str(analysis), "digest": str(digest), "report": str(report),
                },
            }
            runner._executor.submit = MagicMock()

            replacement = runner.start(user_id="alice", run_date="2026-07-14", per_track=1)

            self.assertEqual(replacement["retry_of"], "legacy")
            self.assertEqual(runner._tasks["legacy"]["status"], "superseded")
            runner._executor.submit.assert_called_once()
            runner.shutdown()

    def test_force_new_creates_incremental_two_paper_task_after_completed_daily_digest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            skillhub = SkillHubService(str(root / "skillhub"), enabled=True)
            skillhub.install("paper-daily-digest", user_id="alice")
            runner = PaperDailyDigestRunner(
                llm=MagicMock(), skillhub=skillhub, app_root=str(APP_ROOT),
                output_root=str(root / "papers"), enable_scheduler=False,
            )
            runner._tasks["existing"] = {
                "task_id": "existing", "user_id": "alice", "owner_hash": runner._owner_hash("alice"),
                "date": "2026-07-14", "status": "completed", "created_at": "2026-07-14T08:00:00+08:00",
                "papers_per_track": 2, "paper_count": 4,
                "run_dir": str(runner._run_dir("alice", "2026-07-14")), "artifacts": {"report": "existing.docx"},
            }
            runner._completed_task_is_reusable = MagicMock(return_value=True)
            runner._executor.submit = MagicMock()

            result = runner.start(
                user_id="alice", run_date="2026-07-14", per_track=1, force_new=True,
            )

            self.assertNotEqual(result["task_id"], "existing")
            self.assertEqual(result["papers_per_track"], 1)
            self.assertEqual(result["paper_count"], 2)
            self.assertTrue(result["force_new"])
            self.assertFalse(result.get("reused_existing", False))
            self.assertEqual(runner._tasks["existing"]["status"], "completed")
            self.assertNotIn("superseded_by", runner._tasks["existing"])
            runner._executor.submit.assert_called_once()
            runner.shutdown()

    def test_standard_digest_does_not_reuse_same_day_incremental_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            skillhub = SkillHubService(str(root / "skillhub"), enabled=True)
            skillhub.install("paper-daily-digest", user_id="alice")
            runner = PaperDailyDigestRunner(
                llm=MagicMock(), skillhub=skillhub, app_root=str(APP_ROOT),
                output_root=str(root / "papers"), enable_scheduler=False,
            )
            runner._tasks["incremental"] = {
                "task_id": "incremental", "user_id": "alice", "owner_hash": runner._owner_hash("alice"),
                "date": "2026-07-14", "status": "completed", "created_at": "2026-07-14T09:00:00+08:00",
                "papers_per_track": 1, "paper_count": 2,
                "run_dir": str(runner._run_dir("alice", "2026-07-14")), "artifacts": {"report": "incremental.docx"},
            }
            runner._completed_task_is_reusable = MagicMock(return_value=True)
            runner._executor.submit = MagicMock()

            result = runner.start(user_id="alice", run_date="2026-07-14", per_track=2)

            self.assertNotEqual(result["task_id"], "incremental")
            self.assertEqual(result["paper_count"], 4)
            self.assertFalse(result.get("reused_existing", False))
            runner._executor.submit.assert_called_once()
            runner.shutdown()

    def test_word_digest_validation_accepts_balanced_two_or_four_papers(self):
        module = load_build_module()

        def digest_paper(track: str, index: int) -> dict:
            return {
                "track": track,
                "title": f"Paper {track} {index}",
                "overview_zh": "概述",
                "abstract_zh": "摘要",
                "why_read": "值得看关键结果图，适合该方向研究者。",
                "innovations": ["创新"],
                "results": [{"metric": "accuracy", "value": "90%"}],
                "landing_url": "https://example.org/paper",
            }

        two = [digest_paper(track, 1) for track in ("非成像光学", "Agent")]
        four = [digest_paper(track, index) for track in ("非成像光学", "Agent") for index in (1, 2)]

        self.assertEqual(len(module.validate({"papers": two})), 2)
        self.assertEqual(len(module.validate({"papers": four})), 4)
        with self.assertRaises(ValueError):
            module.validate({"papers": two[:1]})

    def test_word_digest_uses_requested_chinese_and_latin_fonts(self):
        module = load_build_module()
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "digest.docx"
            papers = []
            for track in ("非成像光学", "Agent"):
                papers.append({
                    "track": track,
                    "title": f"{track} CPC Agent 2026",
                    "authors": ["A. Author"],
                    "venue": "Test Venue",
                    "published": "2026-07-18",
                    "one_liner": "结论 92%",
                    "overview_zh": "中文概述 with Agent 92%.",
                    "abstract_zh": "中文摘要。",
                    "why_read": "值得看 Figure 2 的 92% 结果，适合该方向研究者。",
                    "innovations": ["创新一"],
                    "results": [{"metric": "Accuracy", "value": "92%", "evidence_location": "p. 2"}],
                    "landing_url": "https://example.org/paper",
                })
            module.build({
                "date": "2026-07-18", "retrieved_at": "2026-07-18T08:00:00+08:00", "papers": papers,
            }, output)

            from docx import Document
            from docx.oxml.ns import qn

            doc = Document(output)
            normal = doc.styles["Normal"]
            heading = doc.styles["Heading 3"]
            title_run = next(run for paragraph in doc.paragraphs for run in paragraph.runs if "论文前沿日报" in run.text)
            self.assertEqual(normal.font.size.pt, 12.0)
            self.assertEqual(normal._element.rPr.rFonts.get(qn("w:eastAsia")), "宋体")
            self.assertEqual(normal._element.rPr.rFonts.get(qn("w:ascii")), "Times New Roman")
            self.assertEqual(heading.font.size.pt, 14.0)
            self.assertEqual(heading._element.rPr.rFonts.get(qn("w:eastAsia")), "黑体")
            self.assertEqual(title_run.font.size.pt, 26.0)
            self.assertEqual(title_run._element.rPr.rFonts.get(qn("w:eastAsia")), "黑体")
            self.assertTrue(any("这篇论文值得看的地方" in p.text for p in doc.paragraphs))
            self.assertEqual(PaperDailyDigestRunner._audit_word_report(output), {"ok": True, "errors": []})

            legacy = Path(tmp) / "legacy.docx"
            Document().save(legacy)
            self.assertFalse(PaperDailyDigestRunner._audit_word_report(legacy)["ok"])

    def test_original_figure_requires_explicit_reuse_license(self):
        runner = object.__new__(PaperDailyDigestRunner)
        result = [{"evidence_verified": True, "evidence_page": 2}]

        path, caption, source, reason = runner._extract_permitted_key_figure(
            Path("paper.pdf"), result, license_text="all rights reserved",
        )

        self.assertEqual((path, caption, source), ("", "", ""))
        self.assertIn("未明确允许", reason)
        self.assertTrue(runner._license_allows_figure_reuse("CC BY 4.0"))
        self.assertFalse(runner._license_allows_figure_reuse("arXiv"))

    def test_history_state_matches_doi_arxiv_title_url_and_sha(self):
        module = load_fetch_module()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            previous = root / "2026-07-13"
            previous.mkdir(parents=True)
            previous_paper = {
                "title": "A Frontier Agent Paper",
                "doi": "https://doi.org/10.1000/Agent.1",
                "arxiv_id": "2607.12345v2",
                "landing_url": "https://example.org/paper",
                "pdf_url": "https://example.org/paper.pdf",
                "sha256": "ABCDEF",
            }
            (previous / "manifest.json").write_text(
                json.dumps({"papers": [previous_paper]}), encoding="utf-8"
            )

            keys, hashes, count = module.load_history_state(root, root / "2026-07-14")

            self.assertEqual(count, 1)
            self.assertIn("doi:10.1000/agent.1", keys)
            self.assertIn("arxiv:2607.12345", keys)
            self.assertIn("title:afrontieragentpaper", keys)
            self.assertIn("url:https://example.org/paper.pdf", keys)
            self.assertIn("abcdef", hashes)

    def test_identity_normalizes_tracking_urls_and_links_preprint_title(self):
        module = load_fetch_module()
        journal = {
            "title": "Reliable Tool Use for Language Model Agents",
            "landing_url": "https://EXAMPLE.org/paper/?utm_source=feed&b=2&a=1#results",
        }
        preprint = {
            "title": "Reliable Tool-Use for Language Model Agents (Preprint)",
            "landing_url": "https://example.org/paper?a=1&b=2",
        }

        journal_keys = module.paper_identity_keys(journal)

        self.assertIn("url:https://example.org/paper?a=1&b=2", journal_keys)
        self.assertTrue(module.identity_overlaps(preprint, journal_keys))

    def test_downloaded_pdf_uses_content_addressed_filename(self):
        module = load_fetch_module()
        today = module.date.today().isoformat()
        candidate = {
            "title": "Reliable LLM Agent Tool Use Planning",
            "authors": ["Test Author"],
            "published": today,
            "venue": "Test Conference",
            "doi": "10.1000/content-addressed",
            "arxiv_id": "",
            "provider_id": "content-addressed",
            "provider": "OpenAlex",
            "landing_url": "https://example.org/content-addressed",
            "pdf_url": "https://example.org/content-addressed.pdf",
            "license": "cc-by",
            "abstract_original": "LLM agent planning memory evaluation reliability and tool use.",
            "citation_count": 1,
        }

        def download(_session, _url, target, _max_bytes):
            content = b"%PDF-content-addressed"
            target.write_bytes(content)
            return hashlib.sha256(content).hexdigest(), len(content)

        with tempfile.TemporaryDirectory() as tmp, patch.object(
            module, "search_openalex", return_value=[candidate]
        ), patch.object(module, "search_semantic_scholar", return_value=[]), patch.object(
            module, "search_arxiv", return_value=[]
        ), patch.object(module, "download_pdf", side_effect=download), patch.object(
            module.time, "sleep", return_value=None
        ):
            selected, errors, _counts, stats = module.fetch_track(
                MagicMock(), "ai-agent", Path(tmp), 1, "", "", "", 1024 * 1024
            )

        self.assertEqual(errors, [])
        self.assertEqual(len(selected), 1)
        self.assertEqual(Path(selected[0]["pdf_path"]).stem, selected[0]["sha256"])
        self.assertEqual(stats["funnel"]["requested"], 1)
        self.assertEqual(stats["funnel"]["merged_unique"], 1)
        self.assertEqual(stats["funnel"]["download_succeeded"], 1)
        self.assertTrue(stats["funnel"]["complete"])

    def test_download_tries_next_lawful_oa_url_after_primary_failure(self):
        module = load_fetch_module()
        candidate = {
            "title": "Reliable LLM Agent Tool Use Planning",
            "authors": ["Test Author"],
            "published": module.date.today().isoformat(),
            "venue": "Test Conference",
            "doi": "10.1000/oa-fallback",
            "arxiv_id": "2607.12345",
            "provider_id": "oa-fallback",
            "provider": "OpenAlex",
            "landing_url": "https://example.org/paper",
            "pdf_url": "https://publisher.example.org/blocked.pdf",
            "pdf_urls": ["https://publisher.example.org/blocked.pdf", "https://repository.example.edu/open.pdf"],
            "license": "cc-by",
            "abstract_original": "LLM agent planning memory evaluation reliability and tool use.",
            "citation_count": 1,
        }

        def download(_session, url, target, _max_bytes):
            if "blocked" in url:
                raise RuntimeError("HTTP 403")
            content = b"%PDF-open-fallback"
            target.write_bytes(content)
            return hashlib.sha256(content).hexdigest(), len(content)

        with tempfile.TemporaryDirectory() as tmp, patch.object(
            module, "search_openalex", return_value=[candidate]
        ), patch.object(module, "search_semantic_scholar", return_value=[]), patch.object(
            module, "search_arxiv", return_value=[]
        ), patch.object(module, "download_pdf", side_effect=download) as download_mock, patch.object(
            module.time, "sleep", return_value=None
        ):
            selected, errors, _counts, stats = module.fetch_track(
                MagicMock(), "ai-agent", Path(tmp), 1, "", "", "", 1024 * 1024
            )

        self.assertEqual(errors, [])
        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0]["pdf_url"], "https://repository.example.edu/open.pdf")
        self.assertEqual(download_mock.call_count, 2)
        self.assertEqual(stats["funnel"]["download_attempted"], 1)
        self.assertEqual(stats["funnel"]["download_url_attempted"], 2)

    def test_force_new_discovery_expands_to_older_lawful_candidate_after_recent_pool_is_exhausted(self):
        module = load_fetch_module()
        candidate = {
            "title": "Nonimaging Optical Concentrator with a Wide Acceptance Angle",
            "authors": ["Test Author"],
            "published": "2022-01-01",
            "venue": "Applied Optics",
            "doi": "10.1000/older-lawful-oa",
            "arxiv_id": "",
            "provider_id": "older-lawful-oa",
            "provider": "OpenAlex",
            "landing_url": "https://example.org/older-lawful-oa",
            "pdf_url": "https://repository.example.edu/older-lawful-oa.pdf",
            "license": "cc-by",
            "abstract_original": "A nonimaging optical concentrator designed for a wide acceptance angle and high concentration ratio.",
            "citation_count": 12,
        }

        def search(_session, _queries, from_date, _mailto, _api_key):
            age_days = (module.date.today() - from_date).days
            return [candidate] if age_days >= 1825 else []

        def download(_session, _url, target, _max_bytes):
            content = b"%PDF-older-lawful-oa"
            target.write_bytes(content)
            return hashlib.sha256(content).hexdigest(), len(content)

        with tempfile.TemporaryDirectory() as tmp, patch.object(
            module, "search_openalex", side_effect=search
        ) as openalex, patch.object(
            module, "search_semantic_scholar", return_value=[]
        ), patch.object(module, "search_arxiv", return_value=[]), patch.object(
            module, "download_pdf", side_effect=download
        ), patch.object(module.time, "sleep", return_value=None):
            selected, errors, _counts, stats = module.fetch_track(
                MagicMock(), "non-imaging-optics", Path(tmp), 1, "", "", "", 1024 * 1024
            )

        self.assertEqual(errors, [])
        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0]["doi"], candidate["doi"])
        self.assertGreaterEqual(openalex.call_count, 4)
        self.assertTrue(stats["funnel"]["complete"])

    def test_failed_source_is_circuit_broken_without_blocking_other_sources(self):
        module = load_fetch_module()
        today = module.date.today().isoformat()
        semantic = {
            "title": "Reliable LLM Agent Tool Use Planning",
            "authors": ["Test Author"],
            "published": today,
            "venue": "Peer Reviewed Conference",
            "doi": "10.1000/source-fallback",
            "arxiv_id": "",
            "provider_id": "source-fallback",
            "provider": "Semantic Scholar",
            "landing_url": "https://example.org/source-fallback",
            "pdf_url": "https://example.org/source-fallback.pdf",
            "license": "cc-by",
            "abstract_original": "LLM agent planning memory evaluation reliability and tool use.",
            "citation_count": 1,
        }

        def download(_session, _url, target, _max_bytes):
            content = b"%PDF-source-fallback"
            target.write_bytes(content)
            return hashlib.sha256(content).hexdigest(), len(content)

        with tempfile.TemporaryDirectory() as tmp, patch.object(
            module, "search_openalex", side_effect=RuntimeError("HTTP 429")
        ) as openalex, patch.object(
            module, "search_semantic_scholar", return_value=[semantic]
        ), patch.object(module, "search_arxiv", return_value=[]), patch.object(
            module, "download_pdf", side_effect=download
        ), patch.object(module.time, "sleep", return_value=None):
            selected, errors, counts, stats = module.fetch_track(
                MagicMock(), "ai-agent", Path(tmp), 1, "", "", "", 1024 * 1024
            )

        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0]["provider"], "Semantic Scholar")
        self.assertLessEqual(openalex.call_count, 2)
        status = module.build_source_status(counts, errors)
        self.assertEqual(status["OpenAlex"]["status"], "circuit_open")
        self.assertEqual(status["Semantic Scholar"]["status"], "connected")
        self.assertIn("OpenAlex", stats["funnel"]["circuits_open"])

    def test_download_failure_reason_is_stable_for_client_diagnostics(self):
        module = load_fetch_module()

        self.assertEqual(module.download_failure_reason(RuntimeError("HTTP 403")), "http_403")
        self.assertEqual(module.download_failure_reason(RuntimeError("read timed out")), "timeout")
        self.assertEqual(module.download_failure_reason(ValueError("downloaded content is not a valid PDF")), "not_pdf")

    def test_pdf_validation_rejects_truncation_and_records_page_count(self):
        module = load_fetch_module()
        buffer = BytesIO()
        writer = PdfWriter()
        writer.add_blank_page(width=300, height=400)
        writer.write(buffer)
        content = buffer.getvalue()

        validation = module.inspect_pdf_bytes(content)

        self.assertTrue(validation["valid"])
        self.assertEqual(validation["page_count"], 1)
        self.assertTrue(validation["has_eof"])
        with self.assertRaisesRegex(ValueError, "truncated"):
            module.inspect_pdf_bytes(content[: max(8, content.rfind(b"%%EOF"))])

    def test_selection_balances_latest_frontier_and_formal_publication_and_rejects_retracted(self):
        module = load_fetch_module()

        def candidate(title, published, venue, provider, suffix, **extra):
            return {
                "title": title,
                "authors": ["Test Author"],
                "published": published,
                "venue": venue,
                "doi": f"10.1000/{suffix}" if venue != "arXiv" else "",
                "arxiv_id": f"2607.{suffix}" if venue == "arXiv" else "",
                "provider_id": suffix,
                "provider": provider,
                "landing_url": f"https://example.org/{suffix}",
                "pdf_url": f"https://example.org/{suffix}.pdf",
                "license": "cc-by",
                "abstract_original": "LLM agent planning memory evaluation reliability and tool use.",
                "citation_count": 2,
                **extra,
            }

        latest = candidate("Latest LLM Agent Tool Use", "2026-07-14", "arXiv", "arXiv", "10001")
        ordinary = candidate("Another LLM Agent Planning Study", "2026-07-13", "arXiv", "arXiv", "10002")
        formal = candidate(
            "Verified LLM Agent Evaluation", "2026-06-01", "ACL", "OpenAlex", "formal",
            peer_reviewed=True, publication_type="proceedings-article", retracted=False,
        )
        retracted = candidate(
            "Retracted LLM Agent Reliability", "2026-07-14", "Nature", "OpenAlex", "retracted",
            peer_reviewed=True, publication_type="journal-article", retracted=True,
        )

        def download(_session, url, target, _max_bytes):
            content = f"%PDF-{url}".encode()
            target.write_bytes(content)
            return hashlib.sha256(content).hexdigest(), len(content)

        with tempfile.TemporaryDirectory() as tmp, patch.object(
            module, "search_openalex", return_value=[latest, ordinary, formal, retracted]
        ), patch.object(module, "search_semantic_scholar", return_value=[]), patch.object(
            module, "search_arxiv", return_value=[]
        ), patch.object(module, "download_pdf", side_effect=download), patch.object(
            module.time, "sleep", return_value=None
        ):
            selected, errors, _counts, _stats = module.fetch_track(
                MagicMock(), "ai-agent", Path(tmp), 2, "", "", "", 1024 * 1024
            )

        self.assertEqual(errors, [])
        self.assertEqual({item["provider_id"] for item in selected}, {"10001", "formal"})
        self.assertEqual(next(item for item in selected if item["provider_id"] == "formal")["venue_tier"], "A*")

    def test_complete_manifest_fast_path_does_not_create_network_session(self):
        module = load_fetch_module()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = root / "2026-07-14"
            papers = []
            for track in module.TRACKS:
                for index in (1, 2):
                    path = run_dir / track / f"{index:02d}.pdf"
                    write_pdf(path, f"-{track}-{index}".encode())
                    papers.append(paper(track, index, path))
            stale = run_dir / "non-imaging-optics" / "99-stale.pdf"
            write_pdf(stale, b"-stale")
            manifest_path = run_dir / "manifest.json"
            manifest_path.write_text(json.dumps({"complete": True, "papers": papers}), encoding="utf-8")

            argv = ["fetch_papers.py", "--output-root", str(root), "--date", "2026-07-14"]
            with patch.object(sys, "argv", argv), patch.object(
                module.requests, "Session", side_effect=AssertionError("network session must not be created")
            ):
                code = module.main()

            self.assertEqual(code, 0)
            self.assertFalse(stale.exists())
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["deduplication"]["network_downloads"], 0)
            self.assertEqual(manifest["deduplication"]["reused_current_run"], 4)

    def test_history_candidate_is_filtered_before_enrichment_or_download(self):
        module = load_fetch_module()
        previous = {
            "title": "Historical LLM Agent Tool Use Study",
            "doi": "10.1000/already-downloaded",
            "arxiv_id": "2607.12345v2",
            "landing_url": "https://example.org/historical",
            "pdf_url": "https://example.org/historical.pdf",
        }
        excluded = module.paper_identity_keys(previous)
        today = module.date.today().isoformat()

        def candidate(index: int) -> dict:
            return {
                "title": f"LLM Agent Tool Use Planning Study {index}",
                "authors": ["Test Author"],
                "published": today,
                "venue": "Test Conference",
                "doi": f"10.1000/fresh-{index}",
                "arxiv_id": "",
                "provider_id": f"fresh-{index}",
                "provider": "OpenAlex",
                "landing_url": f"https://example.org/fresh-{index}",
                "pdf_url": f"https://example.org/fresh-{index}.pdf",
                "license": "cc-by",
                "abstract_original": "LLM agent planning, memory, evaluation and reliable tool use.",
                "citation_count": index,
            }

        duplicate = {**previous, **candidate(0), "doi": previous["doi"], "arxiv_id": previous["arxiv_id"]}
        duplicate["title"] = previous["title"]
        duplicate["landing_url"] = previous["landing_url"]
        duplicate["pdf_url"] = previous["pdf_url"]
        fresh = [candidate(index) for index in range(1, 5)]

        def enrich(_session, item, _mailto):
            self.assertNotEqual(item["doi"], previous["doi"])
            return item

        def download(_session, url, target, _max_bytes):
            self.assertNotEqual(url, previous["pdf_url"])
            content = f"%PDF-{url}".encode()
            target.write_bytes(content)
            return hashlib.sha256(content).hexdigest(), len(content)

        with tempfile.TemporaryDirectory() as tmp, patch.object(
            module, "search_openalex", return_value=[duplicate, *fresh]
        ), patch.object(module, "search_semantic_scholar", return_value=[]), patch.object(
            module, "search_arxiv", return_value=[]
        ), patch.object(module, "enrich_unpaywall", side_effect=enrich), patch.object(
            module, "download_pdf", side_effect=download
        ) as download_mock, patch.object(module.time, "sleep", return_value=None):
            selected, errors, _counts, stats = module.fetch_track(
                MagicMock(),
                "ai-agent",
                Path(tmp),
                1,
                "",
                "",
                "",
                1024 * 1024,
                excluded_keys=excluded,
                known_hashes=set(),
            )

        self.assertEqual(errors, [])
        self.assertEqual(len(selected), 1)
        self.assertNotEqual(selected[0]["doi"], previous["doi"])
        self.assertGreaterEqual(stats["history_skipped"], 1)
        self.assertEqual(download_mock.call_count, 1)

    def test_lifecycle_smoke_uses_dry_run_language(self):
        source = (APP_ROOT / "scripts" / "skill_lifecycle_smoke.py").read_text(encoding="utf-8")
        self.assertIn("请预演论文日报", source)
        self.assertIn("不要联网或真正下载论文", source)
        self.assertNotIn("请运行论文日报，说明如何下载", source)


if __name__ == "__main__":
    unittest.main()
