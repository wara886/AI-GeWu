from __future__ import annotations

import io
import json
from pathlib import Path
from unittest.mock import MagicMock

import fitz
import pytest
from docx import Document
from openpyxl import Workbook
from pptx import Presentation

from internal.attachments import AttachmentParseError, StructuredAttachmentParser
from internal.multimodal import MultimodalService


def _docx() -> bytes:
    document = Document()
    document.add_heading("实验报告", level=1)
    document.add_paragraph("结论来自第一组实验。")
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "指标"
    table.cell(0, 1).text = "数值"
    table.cell(1, 0).text = "NDCG"
    table.cell(1, 1).text = "0.79"
    stream = io.BytesIO()
    document.save(stream)
    return stream.getvalue()


def _pptx() -> bytes:
    presentation = Presentation()
    slide = presentation.slides.add_slide(presentation.slide_layouts[1])
    slide.shapes.title.text = "阶段总结"
    slide.placeholders[1].text = "召回率提升"
    stream = io.BytesIO()
    presentation.save(stream)
    return stream.getvalue()


def _xlsx() -> bytes:
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Results"
    sheet.append(["method", "score"])
    sheet.append(["RRF", "=0.7+0.09"])
    stream = io.BytesIO()
    workbook.save(stream)
    return stream.getvalue()


def _pdf(text: str = "CPC concentration ratio result 0.79") -> bytes:
    document = fitz.open()
    page = document.new_page()
    if text:
        page.insert_text((72, 72), text)
    data = document.tobytes()
    document.close()
    return data


def _sparse_pdf(page_count: int = 4) -> bytes:
    document = fitz.open()
    for index in range(page_count):
        page = document.new_page()
        if index == 0:
            page.insert_text((72, 72), "only text page")
    data = document.tobytes()
    document.close()
    return data


def test_text_and_code_have_line_locators_and_hash():
    parsed = StructuredAttachmentParser().parse(
        "main.py", b"def add(a, b):\n    return a + b\n", "text/x-python",
    )

    assert parsed.kind == "code"
    assert parsed.parser.startswith("text:")
    assert parsed.elements[0].locator == {"file": "main.py", "line_start": 1, "line_end": 2}
    assert len(parsed.sha256) == 64
    assert "def add" in parsed.evidence_text()


@pytest.mark.parametrize(
    ("filename", "payload", "expected_kind", "locator_key", "expected_text"),
    [
        ("report.docx", _docx(), "docx", "paragraph", "实验报告"),
        ("slides.pptx", _pptx(), "pptx", "slide", "阶段总结"),
        ("results.xlsx", _xlsx(), "xlsx", "sheet", "RRF"),
        ("paper.pdf", _pdf(), "pdf", "page", "CPC concentration"),
    ],
)
def test_document_formats_preserve_structured_locators(filename, payload, expected_kind, locator_key, expected_text):
    parsed = StructuredAttachmentParser().parse(filename, payload)

    assert parsed.kind == expected_kind
    assert expected_text in parsed.text
    assert any(locator_key in item.locator for item in parsed.elements)


def test_pdf_with_no_extractable_text_returns_actionable_warning():
    parsed = StructuredAttachmentParser().parse("scan.pdf", _pdf(""), "application/pdf")

    assert not parsed.text.strip()
    assert not parsed.evidence_text().strip()
    assert any("扫描件" in warning for warning in parsed.warnings)


def test_short_text_pdf_does_not_report_false_scan_warning():
    parsed = StructuredAttachmentParser().parse(
        "short.pdf", _pdf("GEWU_PDF_MARKER_730"), "application/pdf",
    )

    assert "GEWU_PDF_MARKER_730" in parsed.text
    assert not any("扫描件" in warning for warning in parsed.warnings)


def test_pdf_with_overwhelmingly_empty_pages_keeps_extraction_warning():
    parsed = StructuredAttachmentParser().parse("sparse.pdf", _sparse_pdf(), "application/pdf")

    assert "only text page" in parsed.text
    assert any("扫描件" in warning for warning in parsed.warnings)


@pytest.mark.parametrize(
    ("filename", "payload", "mime"),
    [
        ("fake.pdf", b"not pdf", "application/pdf"),
        ("fake.docx", b"PK-not-an-office-file", "application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
        ("payload.py", b"\x00\x01binary", "text/x-python"),
        ("payload.py", b"print('ok')", "image/png"),
    ],
)
def test_spoofed_or_binary_documents_are_rejected(filename, payload, mime):
    with pytest.raises(AttachmentParseError):
        StructuredAttachmentParser().parse(filename, payload, mime)


def test_invalid_json_reports_source_line():
    with pytest.raises(AttachmentParseError, match="第 3 行"):
        StructuredAttachmentParser().parse("bad.json", b'{\n  "missing":\n}')


def test_document_multimodal_route_is_read_only_and_returns_structured_artifact(tmp_path: Path):
    llm = MagicMock()
    llm.chat.return_value = "入口位于 [file=main.py, line_start=1, line_end=2]。"
    service = MultimodalService(llm, output_root=tmp_path)

    result = service.process(
        user_id="alice",
        filename="main.py",
        content=b"def main():\n    return 1\n",
        content_type="text/x-python",
        prompt="入口在哪里？",
    )

    assert result["kind"] == "document"
    assert result["read_only"] is True
    assert result["structured_artifact"]["elements"][0]["locator"]["line_start"] == 1
    assert service.artifact_for_user("alice", result["artifact"]["artifact_id"]).is_file()
    assert service.artifact_for_user("bob", result["artifact"]["artifact_id"]) is None
    llm.chat.assert_called_once()


def test_json_is_validated_but_never_executed():
    parsed = StructuredAttachmentParser().parse("config.json", json.dumps({"enabled": True}).encode())
    assert '"enabled": true' in parsed.text
