"""Lightweight, read-only parsing for code, text, PDF and OOXML attachments.

This module deliberately does not execute uploaded code, expand arbitrary archives,
or invoke office applications.  It turns supported files into a common evidence
shape whose locators can be shown to users and retained by the RAG pipeline.
"""

from __future__ import annotations

import hashlib
import io
import json
import mimetypes
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Tuple


TEXT_SUFFIXES = {
    ".txt", ".md", ".markdown", ".rst", ".adoc",
    ".py", ".c", ".h", ".cpp", ".cc", ".hpp", ".m", ".mm",
    ".java", ".go", ".rs", ".js", ".jsx", ".ts", ".tsx", ".vue",
    ".sql", ".sh", ".json", ".yaml", ".yml", ".toml", ".ini", ".cfg",
}
OFFICE_SUFFIXES = {".docx", ".pptx", ".xlsx"}
DOCUMENT_SUFFIXES = TEXT_SUFFIXES | OFFICE_SUFFIXES | {".pdf"}

_OFFICE_MARKERS = {
    ".docx": "word/",
    ".pptx": "ppt/",
    ".xlsx": "xl/",
}
_EXPECTED_MIMES = {
    ".pdf": {"application/pdf"},
    ".docx": {"application/vnd.openxmlformats-officedocument.wordprocessingml.document"},
    ".pptx": {"application/vnd.openxmlformats-officedocument.presentationml.presentation"},
    ".xlsx": {"application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"},
}


class AttachmentParseError(ValueError):
    """A user-visible validation or extraction failure."""


@dataclass(frozen=True)
class ParsedElement:
    type: str
    text: str
    locator: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {"type": self.type, "text": self.text, "locator": dict(self.locator)}


@dataclass
class ParsedArtifact:
    filename: str
    kind: str
    mime_type: str
    parser: str
    sha256: str
    elements: List[ParsedElement] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n\n".join(item.text.strip() for item in self.elements if item.text.strip()).strip()

    def to_dict(self, *, include_text: bool = True) -> Dict[str, Any]:
        value = {
            "filename": self.filename,
            "kind": self.kind,
            "mime_type": self.mime_type,
            "parser": self.parser,
            "sha256": self.sha256,
            "elements": [item.to_dict() for item in self.elements],
            "warnings": list(self.warnings),
        }
        if include_text:
            value["text"] = self.text
        return value

    def evidence_text(self) -> str:
        """Text with stable human-readable source anchors for LLM/RAG use."""
        sections: List[str] = []
        for element in self.elements:
            body = element.text.strip()
            if not body:
                continue
            location = ", ".join(f"{key}={value}" for key, value in element.locator.items())
            sections.append(f"[{location or 'file'}]\n{body}")
        return "\n\n".join(section for section in sections if section.strip())


class StructuredAttachmentParser:
    """Parse supported files without executing their content."""

    def parse(self, filename: str, content: bytes, content_type: str = "") -> ParsedArtifact:
        safe_name = Path(str(filename or "attachment").replace("\\", "/")).name
        suffix = Path(safe_name).suffix.lower()
        if suffix not in DOCUMENT_SUFFIXES:
            raise AttachmentParseError(f"暂不支持 {suffix or '无扩展名'} 文件")
        data = bytes(content or b"")
        if not data:
            raise AttachmentParseError("附件内容为空")
        mime = self._validate_type(suffix, data, content_type)
        digest = hashlib.sha256(data).hexdigest()
        if suffix in TEXT_SUFFIXES:
            return self._parse_text(safe_name, suffix, data, mime, digest)
        if suffix == ".pdf":
            return self._parse_pdf(safe_name, data, mime, digest)
        if suffix == ".docx":
            return self._parse_docx(safe_name, data, mime, digest)
        if suffix == ".pptx":
            return self._parse_pptx(safe_name, data, mime, digest)
        return self._parse_xlsx(safe_name, data, mime, digest)

    @staticmethod
    def _validate_type(suffix: str, content: bytes, declared: str) -> str:
        declared_mime = str(declared or "").split(";", 1)[0].strip().lower()
        expected = _EXPECTED_MIMES.get(suffix, set())
        if expected and declared_mime and declared_mime != "application/octet-stream" and declared_mime not in expected:
            raise AttachmentParseError(f"附件 MIME 与 {suffix} 文件类型不一致")
        if suffix == ".pdf" and not content.lstrip().startswith(b"%PDF-"):
            raise AttachmentParseError("附件内容与 .pdf 文件类型不一致")
        if suffix in OFFICE_SUFFIXES:
            if not content.startswith(b"PK"):
                raise AttachmentParseError(f"附件内容与 {suffix} 文件类型不一致")
            try:
                with zipfile.ZipFile(io.BytesIO(content)) as archive:
                    names = archive.namelist()
            except (zipfile.BadZipFile, OSError) as exc:
                raise AttachmentParseError(f"{suffix} 文件已损坏") from exc
            if "[Content_Types].xml" not in names or not any(
                name.startswith(_OFFICE_MARKERS[suffix]) for name in names
            ):
                raise AttachmentParseError(f"附件内容与 {suffix} 文件类型不一致")
        if suffix in TEXT_SUFFIXES:
            if b"\x00" in content[:8192]:
                raise AttachmentParseError("文本或代码附件包含二进制内容")
            if declared_mime and declared_mime not in {
                "application/octet-stream", "text/plain", "text/markdown", "text/x-python",
                "application/json", "application/x-sh", "application/xml",
            } and not declared_mime.startswith("text/"):
                raise AttachmentParseError("附件 MIME 与文本或代码扩展名不一致")
        guessed = mimetypes.guess_type(f"file{suffix}")[0]
        return str(guessed or declared_mime or "application/octet-stream")

    def _parse_text(self, name: str, suffix: str, data: bytes, mime: str, digest: str) -> ParsedArtifact:
        text, encoding = self._decode(data)
        if suffix in {".json"}:
            try:
                json.loads(text)
            except json.JSONDecodeError as exc:
                raise AttachmentParseError(f"JSON 格式错误（第 {exc.lineno} 行）") from exc
        lines = text.splitlines()
        elements: List[ParsedElement] = []
        block_size = 120
        for start in range(0, max(1, len(lines)), block_size):
            block = lines[start:start + block_size]
            if not block and elements:
                continue
            elements.append(ParsedElement(
                "code" if suffix not in {".txt", ".md", ".markdown", ".rst", ".adoc"} else "text",
                "\n".join(block),
                {"file": name, "line_start": start + 1, "line_end": max(start + 1, start + len(block))},
            ))
        warnings = [] if text.strip() else ["文件没有可读取的文本内容"]
        warnings.append(f"文本编码：{encoding}")
        return ParsedArtifact(name, "code" if elements and elements[0].type == "code" else "text", mime,
                              f"text:{encoding}", digest, elements, warnings)

    @staticmethod
    def _decode(data: bytes) -> Tuple[str, str]:
        for encoding in ("utf-8-sig", "utf-8", "gb18030", "big5"):
            try:
                return data.decode(encoding), encoding
            except UnicodeDecodeError:
                continue
        raise AttachmentParseError("文本编码不受支持，请转换为 UTF-8 或 GB18030")

    def _parse_pdf(self, name: str, data: bytes, mime: str, digest: str) -> ParsedArtifact:
        candidates: List[Tuple[str, List[ParsedElement], List[str]]] = []
        errors: List[str] = []
        try:
            from pypdf import PdfReader
            reader = PdfReader(io.BytesIO(data))
            candidates.append(("pypdf", [
                ParsedElement("page", str(page.extract_text() or ""), {"page": index})
                for index, page in enumerate(reader.pages, 1)
            ], []))
        except Exception as exc:
            errors.append(f"pypdf: {type(exc).__name__}")
        best_chars = sum(len(item.text.strip()) for item in candidates[0][1]) if candidates else 0
        page_count = len(candidates[0][1]) if candidates else 0
        # A low-yield fast parse triggers layout-aware fallbacks.  We keep the
        # highest-yield result, rather than failing merely because one parser did.
        if best_chars < max(80, page_count * 24):
            try:
                import pdfplumber
                with pdfplumber.open(io.BytesIO(data)) as pdf:
                    elements: List[ParsedElement] = []
                    for index, page in enumerate(pdf.pages, 1):
                        text = str(page.extract_text(x_tolerance=2, y_tolerance=3) or "")
                        elements.append(ParsedElement("page", text, {"page": index}))
                        for table_index, table in enumerate(page.extract_tables() or [], 1):
                            rows = [" | ".join("" if cell is None else str(cell) for cell in row) for row in table]
                            elements.append(ParsedElement("table", "\n".join(rows), {
                                "page": index, "table": table_index,
                            }))
                candidates.append(("pdfplumber", elements, []))
            except Exception as exc:
                errors.append(f"pdfplumber: {type(exc).__name__}")
        if max((sum(len(item.text.strip()) for item in rows) for _, rows, _ in candidates), default=0) < max(80, page_count * 24):
            try:
                import fitz
                document = fitz.open(stream=data, filetype="pdf")
                elements = []
                for page_index, page in enumerate(document, 1):
                    blocks = page.get_text("blocks")
                    text = "\n".join(str(block[4]).strip() for block in blocks if len(block) > 4 and str(block[4]).strip())
                    elements.append(ParsedElement("page", text, {"page": page_index}))
                document.close()
                candidates.append(("pymupdf", elements, []))
            except Exception as exc:
                errors.append(f"pymupdf: {type(exc).__name__}")
        if not candidates:
            raise AttachmentParseError("PDF 解析失败：文件可能损坏或受密码保护")
        parser, elements, warnings = max(
            candidates, key=lambda candidate: sum(len(item.text.strip()) for item in candidate[1]),
        )
        page_elements = [item for item in elements if item.type == "page" and "page" in item.locator]
        real_pages = len(page_elements)
        usable_pages = sum(1 for item in page_elements if item.text.strip())
        empty_ratio = (real_pages - usable_pages) / real_pages if real_pages else 1.0
        # Short PDFs (receipts, one-page notes, marker fixtures) are valid even
        # when they contain only a few characters.  Warn only when extraction
        # produced no page text, or when a multi-page file is overwhelmingly
        # empty; character-count thresholds caused false scan warnings.
        if usable_pages == 0 or (real_pages >= 4 and empty_ratio >= 0.75):
            warnings.append("PDF 未提取到足够文本，可能是扫描件、受保护文件或复杂版式")
        if errors:
            warnings.append("解析器回退记录：" + "；".join(errors))
        return ParsedArtifact(name, "pdf", mime, parser, digest, elements, warnings)

    @staticmethod
    def _parse_docx(name: str, data: bytes, mime: str, digest: str) -> ParsedArtifact:
        try:
            from docx import Document
            document = Document(io.BytesIO(data))
        except Exception as exc:
            raise AttachmentParseError("DOCX 解析失败：文件可能损坏") from exc
        elements: List[ParsedElement] = []
        for index, paragraph in enumerate(document.paragraphs, 1):
            text = str(paragraph.text or "").strip()
            if text:
                elements.append(ParsedElement("paragraph", text, {"paragraph": index}))
        for table_index, table in enumerate(document.tables, 1):
            rows = [" | ".join(cell.text.strip() for cell in row.cells) for row in table.rows]
            elements.append(ParsedElement("table", "\n".join(rows), {"table": table_index}))
        return ParsedArtifact(name, "docx", mime, "python-docx", digest, elements,
                              [] if elements else ["DOCX 没有可读取的段落或表格"])

    @staticmethod
    def _parse_pptx(name: str, data: bytes, mime: str, digest: str) -> ParsedArtifact:
        try:
            from pptx import Presentation
            presentation = Presentation(io.BytesIO(data))
        except Exception as exc:
            raise AttachmentParseError("PPTX 解析失败：文件可能损坏") from exc
        elements: List[ParsedElement] = []
        for slide_number, slide in enumerate(presentation.slides, 1):
            texts = [str(shape.text).strip() for shape in slide.shapes if hasattr(shape, "text") and str(shape.text).strip()]
            if texts:
                elements.append(ParsedElement("slide", "\n".join(texts), {"slide": slide_number}))
            notes = getattr(slide, "notes_slide", None)
            if notes is not None:
                note_texts = [str(shape.text).strip() for shape in notes.shapes if hasattr(shape, "text") and str(shape.text).strip()]
                if note_texts:
                    elements.append(ParsedElement("notes", "\n".join(note_texts), {"slide": slide_number, "section": "notes"}))
        return ParsedArtifact(name, "pptx", mime, "python-pptx", digest, elements,
                              [] if elements else ["PPTX 没有可读取的文本或备注"])

    @staticmethod
    def _parse_xlsx(name: str, data: bytes, mime: str, digest: str) -> ParsedArtifact:
        try:
            from openpyxl import load_workbook
            workbook = load_workbook(io.BytesIO(data), data_only=False, read_only=True)
        except Exception as exc:
            raise AttachmentParseError("XLSX 解析失败：文件可能损坏") from exc
        elements: List[ParsedElement] = []
        try:
            for sheet in workbook.worksheets:
                for row in sheet.iter_rows():
                    values = [cell.value for cell in row]
                    if not any(value is not None and str(value).strip() for value in values):
                        continue
                    start = row[0].coordinate
                    end = row[-1].coordinate
                    text = " | ".join("" if value is None else str(value) for value in values)
                    elements.append(ParsedElement("sheet_row", text, {
                        "sheet": sheet.title, "cell_range": f"{start}:{end}",
                    }))
        finally:
            workbook.close()
        return ParsedArtifact(name, "xlsx", mime, "openpyxl", digest, elements,
                              [] if elements else ["XLSX 没有可读取的单元格"])
