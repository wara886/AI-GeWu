#!/usr/bin/env python3
"""Render a validated two- or four-paper Chinese Word digest from digest.json."""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.image.image import Image as DocxImage
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor


TRACKS = ("非成像光学", "Agent")
BODY_EAST_ASIA_FONT = "宋体"
HEADING_EAST_ASIA_FONT = "黑体"
LATIN_FONT = "Times New Roman"
BODY_SIZE_PT = 12.0  # 小四
HEADING_SIZE_PT = 14.0  # 四号
TITLE_SIZE_PT = 26.0  # 一号
CONTENT_WIDTH_CM = 16.6


def set_run_font(
    run,
    *,
    size: float | None = None,
    bold: bool | None = None,
    color: str | None = None,
    east_asia: str = BODY_EAST_ASIA_FONT,
) -> None:
    """Apply separate CJK and Latin fonts to a run.

    Word selects glyph fonts per Unicode range.  Setting only ``font.name``
    makes Chinese text silently fall back to a platform-dependent font, so all
    four OOXML font slots are written explicitly.
    """
    run.font.name = LATIN_FONT
    fonts = run._element.get_or_add_rPr().rFonts
    fonts.set(qn("w:ascii"), LATIN_FONT)
    fonts.set(qn("w:hAnsi"), LATIN_FONT)
    fonts.set(qn("w:cs"), LATIN_FONT)
    fonts.set(qn("w:eastAsia"), east_asia)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if color:
        run.font.color.rgb = RGBColor.from_string(color)


def _cm_to_dxa(value: float) -> int:
    return round(value / 2.54 * 1440)


def set_table_geometry(table, widths_cm: list[float]) -> None:
    if abs(sum(widths_cm) - CONTENT_WIDTH_CM) > 0.01:
        raise ValueError("table widths must sum to the A4 content width")
    table.autofit = False
    tbl_pr = table._tbl.tblPr
    layout = tbl_pr.find(qn("w:tblLayout"))
    if layout is None:
        layout = OxmlElement("w:tblLayout")
        tbl_pr.append(layout)
    layout.set(qn("w:type"), "fixed")
    width = tbl_pr.find(qn("w:tblW"))
    if width is None:
        width = OxmlElement("w:tblW")
        tbl_pr.append(width)
    width.set(qn("w:type"), "dxa")
    width.set(qn("w:w"), str(_cm_to_dxa(CONTENT_WIDTH_CM)))
    indent = tbl_pr.find(qn("w:tblInd"))
    if indent is None:
        indent = OxmlElement("w:tblInd")
        tbl_pr.append(indent)
    indent.set(qn("w:type"), "dxa")
    indent.set(qn("w:w"), "0")

    grid = table._tbl.tblGrid
    for child in list(grid):
        grid.remove(child)
    for width_cm in widths_cm:
        col = OxmlElement("w:gridCol")
        col.set(qn("w:w"), str(_cm_to_dxa(width_cm)))
        grid.append(col)
    for row in table.rows:
        cannot_split = OxmlElement("w:cantSplit")
        row._tr.get_or_add_trPr().append(cannot_split)
        for cell, width_cm in zip(row.cells, widths_cm):
            cell.width = Cm(width_cm)
            tc_pr = cell._tc.get_or_add_tcPr()
            tc_w = tc_pr.find(qn("w:tcW"))
            if tc_w is None:
                tc_w = OxmlElement("w:tcW")
                tc_pr.append(tc_w)
            tc_w.set(qn("w:type"), "dxa")
            tc_w.set(qn("w:w"), str(_cm_to_dxa(width_cm)))
            margins = tc_pr.find(qn("w:tcMar"))
            if margins is None:
                margins = OxmlElement("w:tcMar")
                tc_pr.append(margins)
            for side, value in (("top", 80), ("bottom", 80), ("start", 100), ("end", 100)):
                node = margins.find(qn(f"w:{side}"))
                if node is None:
                    node = OxmlElement(f"w:{side}")
                    margins.append(node)
                node.set(qn("w:w"), str(value))
                node.set(qn("w:type"), "dxa")


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def set_repeat_table_header(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    tr_pr.append(tbl_header)


def compact_table_text(table, size: float = 9.0) -> None:
    for row in table.rows:
        for cell in row.cells:
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            for paragraph in cell.paragraphs:
                paragraph.paragraph_format.space_before = Pt(0)
                paragraph.paragraph_format.space_after = Pt(0)
                paragraph.paragraph_format.line_spacing = 1.05
                for run in paragraph.runs:
                    set_run_font(run, size=size)


def readable_timestamp(value: Any) -> str:
    text = str(value or "未提供").strip()
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return text.replace("T", " ")
    offset = parsed.strftime("%z")
    zone = f"UTC{offset[:3]}:{offset[3:]}" if offset else "本地时间"
    return f"{parsed:%Y-%m-%d %H:%M}（{zone}）"


def key_results(paper: dict[str, Any], limit: int = 2) -> list[dict[str, Any]]:
    rows = list(paper.get("results") or [])

    def score(item: dict[str, Any]) -> tuple[int, int]:
        missing = {"", "未报告", "未报告基线", "n/a", "none"}
        baseline = str(item.get("baseline") or "").strip().lower()
        delta = str(item.get("delta") or "").strip().lower()
        value = str(item.get("value") or "")
        points = 100 if item.get("evidence_verified") else 0
        points += 45 if baseline not in missing else 0
        points += 25 if delta not in missing else 0
        points += 10 if re.search(r"\d", value) else 0
        return points, -rows.index(item)

    return sorted(rows, key=score, reverse=True)[: max(1, int(limit))]


def add_hyperlink(paragraph, text: str, url: str) -> None:
    if not url:
        paragraph.add_run(text)
        return
    part = paragraph.part
    relation_id = part.relate_to(url, "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink", is_external=True)
    hyperlink = OxmlElement("w:hyperlink")
    hyperlink.set(qn("r:id"), relation_id)
    run = OxmlElement("w:r")
    props = OxmlElement("w:rPr")
    fonts = OxmlElement("w:rFonts")
    fonts.set(qn("w:ascii"), LATIN_FONT)
    fonts.set(qn("w:hAnsi"), LATIN_FONT)
    fonts.set(qn("w:cs"), LATIN_FONT)
    fonts.set(qn("w:eastAsia"), BODY_EAST_ASIA_FONT)
    size = OxmlElement("w:sz")
    size.set(qn("w:val"), str(round(BODY_SIZE_PT * 2)))
    size_cs = OxmlElement("w:szCs")
    size_cs.set(qn("w:val"), str(round(BODY_SIZE_PT * 2)))
    color = OxmlElement("w:color")
    color.set(qn("w:val"), "2563EB")
    underline = OxmlElement("w:u")
    underline.set(qn("w:val"), "single")
    props.extend((fonts, size, size_cs, color, underline))
    run.append(props)
    text_node = OxmlElement("w:t")
    text_node.text = text
    run.append(text_node)
    hyperlink.append(run)
    paragraph._p.append(hyperlink)


def configure_document(doc: Document) -> None:
    section = doc.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.0)
    section.bottom_margin = Cm(2.0)
    section.left_margin = Cm(2.2)
    section.right_margin = Cm(2.2)
    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name = LATIN_FONT
    normal.font.size = Pt(BODY_SIZE_PT)
    normal._element.rPr.rFonts.set(qn("w:ascii"), LATIN_FONT)
    normal._element.rPr.rFonts.set(qn("w:hAnsi"), LATIN_FONT)
    normal._element.rPr.rFonts.set(qn("w:cs"), LATIN_FONT)
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), BODY_EAST_ASIA_FONT)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.15
    for name, size, color in (
        ("Title", TITLE_SIZE_PT, "0F172A"),
        ("Heading 1", HEADING_SIZE_PT, "0F3D5E"),
        ("Heading 2", HEADING_SIZE_PT, "155E75"),
        ("Heading 3", HEADING_SIZE_PT, "334155"),
    ):
        style = styles[name]
        style.font.name = LATIN_FONT
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = RGBColor.from_string(color)
        style._element.rPr.rFonts.set(qn("w:ascii"), LATIN_FONT)
        style._element.rPr.rFonts.set(qn("w:hAnsi"), LATIN_FONT)
        style._element.rPr.rFonts.set(qn("w:cs"), LATIN_FONT)
        style._element.rPr.rFonts.set(qn("w:eastAsia"), HEADING_EAST_ASIA_FONT)
        style.paragraph_format.keep_with_next = True
    caption = styles["Caption"]
    caption.font.name = LATIN_FONT
    caption.font.size = Pt(10.5)
    caption._element.rPr.rFonts.set(qn("w:ascii"), LATIN_FONT)
    caption._element.rPr.rFonts.set(qn("w:hAnsi"), LATIN_FONT)
    caption._element.rPr.rFonts.set(qn("w:eastAsia"), BODY_EAST_ASIA_FONT)
    styles["Heading 1"].paragraph_format.space_before = Pt(16)
    styles["Heading 1"].paragraph_format.space_after = Pt(8)
    styles["Heading 2"].paragraph_format.space_before = Pt(12)
    styles["Heading 2"].paragraph_format.space_after = Pt(6)
    styles["Heading 3"].paragraph_format.space_before = Pt(8)
    styles["Heading 3"].paragraph_format.space_after = Pt(4)
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run = footer.add_run("AGI-Saber · 论文前沿日报　")
    set_run_font(run, size=8, color="64748B")
    page_field = OxmlElement("w:fldSimple")
    page_field.set(qn("w:instr"), "PAGE")
    footer._p.append(page_field)


def validate(data: dict[str, Any]) -> list[dict[str, Any]]:
    papers = list(data.get("papers") or [])
    if len(papers) not in {2, 4}:
        raise ValueError("digest.json must contain two or four papers")
    per_track = len(papers) // len(TRACKS)
    for track in TRACKS:
        if sum(1 for paper in papers if paper.get("track") == track) != per_track:
            raise ValueError(f"digest.json must contain exactly {per_track} {track} papers")
    for index, paper in enumerate(papers, start=1):
        for field in ("title", "overview_zh", "abstract_zh", "why_read", "innovations", "results", "landing_url"):
            if not paper.get(field):
                raise ValueError(f"paper {index} is missing {field}")
    return papers


def add_title_page(doc: Document, data: dict[str, Any]) -> None:
    paper_count = len(data.get("papers") or [])
    kicker = doc.add_paragraph("RESEARCH FRONTIER DIGEST")
    kicker.alignment = WD_ALIGN_PARAGRAPH.CENTER
    kicker.paragraph_format.space_before = Pt(105)
    kicker.paragraph_format.space_after = Pt(18)
    set_run_font(kicker.runs[0], size=9.5, bold=True, color="0F766E")
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.space_after = Pt(10)
    run = paragraph.add_run(data.get("title") or "非成像光学与 Agent 论文前沿日报")
    set_run_font(run, size=TITLE_SIZE_PT, bold=True, color="0F3D5E", east_asia=HEADING_EAST_ASIA_FONT)
    subtitle = doc.add_paragraph(f"本期 {paper_count} 篇 · {data.get('date', '')}")
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle.paragraph_format.space_after = Pt(34)
    set_run_font(subtitle.runs[0], size=HEADING_SIZE_PT, color="334155", east_asia=HEADING_EAST_ASIA_FONT)
    note = doc.add_paragraph(data.get("selection_note") or "两篇非成像光学 + 两篇 AI Agent 前沿论文")
    note.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_run_font(note.runs[0], size=11, bold=True, color="0F766E")
    metadata = doc.add_paragraph(f"检索时间：{readable_timestamp(data.get('retrieved_at'))}")
    metadata.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_run_font(metadata.runs[0], size=9, color="64748B")
    doc.add_page_break()


def add_dashboard(doc: Document, papers: list[dict[str, Any]]) -> None:
    doc.add_heading("今日速览", level=1)
    caption = doc.add_paragraph(f"表 1　本期 {len(papers)} 篇论文概览")
    caption.style = doc.styles["Caption"]
    caption.paragraph_format.keep_with_next = True
    table = doc.add_table(rows=1, cols=6)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"
    dashboard_widths = [1.8, 3.7, 2.5, 4.1, 2.7, 1.8]
    set_table_geometry(table, dashboard_widths)
    headers = ("领域", "论文", "日期/期刊", "一句话结论", "核心指标", "链接")
    for cell, value in zip(table.rows[0].cells, headers):
        cell.text = value
        set_cell_shading(cell, "DCEAF2")
        cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
    set_repeat_table_header(table.rows[0])
    for paper in papers:
        row = table.add_row().cells
        first_result = (key_results(paper, limit=1) or [{}])[0]
        values = (
            paper.get("track", ""),
            paper.get("title", ""),
            f"{paper.get('published', '')}\n{paper.get('venue', '')}",
            paper.get("one_liner", ""),
            f"{first_result.get('metric', '')}: {first_result.get('value', '')}",
        )
        for cell, value in zip(row[:5], values):
            cell.text = str(value)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        add_hyperlink(row[5].paragraphs[0], "原文", str(paper.get("landing_url") or ""))
    set_table_geometry(table, dashboard_widths)
    compact_table_text(table, BODY_SIZE_PT)


def add_paper(doc: Document, paper: dict[str, Any], number: int) -> None:
    doc.add_heading(f"{number}. {paper.get('title', '')}", level=2)
    meta = doc.add_paragraph()
    meta.add_run("作者：").bold = True
    meta.add_run(", ".join(paper.get("authors") or ["未报告"]))
    meta.add_run("\n期刊/会议：").bold = True
    meta.add_run(str(paper.get("venue") or "未报告"))
    meta.add_run("　发表日期：").bold = True
    meta.add_run(str(paper.get("published") or "未报告"))
    meta.add_run("\n来源：").bold = True
    add_hyperlink(meta, paper.get("doi") or paper.get("arxiv_id") or "原文链接", str(paper.get("landing_url") or ""))
    meta.add_run(f"　发现源：{paper.get('provider') or '未报告'}")
    reasons = [str(item) for item in paper.get("selection_reasons") or [] if str(item).strip()]
    if reasons:
        selection = doc.add_paragraph()
        selection.add_run("入选依据：").bold = True
        selection.add_run("；".join(reasons))

    doc.add_heading("核心概括", level=3)
    doc.add_paragraph(str(paper.get("overview_zh") or "未报告"))
    doc.add_heading("摘要", level=3)
    doc.add_paragraph(str(paper.get("abstract_zh") or "未报告"))
    doc.add_heading("这篇论文值得看的地方", level=3)
    doc.add_paragraph(str(paper.get("why_read") or "未报告"))
    doc.add_heading("创新点", level=3)
    for innovation in paper.get("innovations") or ["未报告"]:
        doc.add_paragraph(str(innovation), style="List Bullet")

    doc.add_heading("方法、设置与复现", level=3)
    for label, value in (
        ("方法", paper.get("method")),
        ("数据/实验设置", paper.get("data_setup")),
        ("基线", ", ".join(paper.get("baselines") or [])),
        ("复现资源", paper.get("reproducibility")),
    ):
        paragraph = doc.add_paragraph()
        paragraph.add_run(f"{label}：").bold = True
        paragraph.add_run(str(value or "未报告"))

    figure_path = str(paper.get("figure_path") or "")
    if figure_path and Path(figure_path).exists():
        paragraph = doc.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        paragraph.paragraph_format.keep_with_next = True
        image = DocxImage.from_file(figure_path)
        # Inline images stay anchored to this paragraph: users can resize them
        # in Word without floating objects drifting across pages.
        max_width = int(Cm(14.0))
        max_height = int(Cm(13.0))
        scale = min(max_width / image.width, max_height / image.height, 1.0)
        inline_shape = paragraph.add_run().add_picture(
            figure_path,
            width=int(image.width * scale),
            height=int(image.height * scale),
        )
        caption_text = str(paper.get("figure_caption") or "关键结果图")
        inline_shape._inline.docPr.set("descr", caption_text)
        inline_shape._inline.docPr.set("title", "论文关键结果图")
        caption = doc.add_paragraph(caption_text)
        caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
        caption.style = doc.styles["Caption"]
        caption.paragraph_format.keep_together = True
        source = doc.add_paragraph(f"图表来源：{paper.get('figure_source') or '论文已核验实验结果'}")
        source.alignment = WD_ALIGN_PARAGRAPH.CENTER
        source.style = doc.styles["Caption"]
    else:
        notice = doc.add_paragraph()
        notice.add_run("未生成图表原因：").bold = True
        notice.add_run(str(paper.get("figure_unavailable_reason") or "论文没有可联合核验且适合重绘的本文值与基线值。"))

    doc.add_heading("最终实验结果", level=3)
    caption = doc.add_paragraph(f"表　{number}.1　实验结果与证据核验")
    caption.style = doc.styles["Caption"]
    caption.paragraph_format.keep_with_next = True
    table = doc.add_table(rows=1, cols=6)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    result_widths = [2.6, 2.0, 2.2, 2.0, 3.0, 4.8]
    set_table_geometry(table, result_widths)
    for cell, value in zip(table.rows[0].cells, ("指标", "本文", "基线", "变化", "方向", "证据位置")):
        cell.text = value
        set_cell_shading(cell, "E2E8F0")
    set_repeat_table_header(table.rows[0])
    for result in paper.get("results") or []:
        row = table.add_row().cells
        values = (
            result.get("metric", "未报告"),
            result.get("value", "未报告"),
            result.get("baseline", "未报告"),
            result.get("delta", "未报告"),
            "越高越好" if result.get("higher_is_better", True) else "越低越好",
            ("✓ 已核验\n" if result.get("evidence_verified") else "⚠ 待人工核验\n")
            + str(result.get("evidence_location", "未报告")),
        )
        for cell, value in zip(row, values):
            cell.text = str(value)
    set_table_geometry(table, result_widths)
    compact_table_text(table, BODY_SIZE_PT)

    doc.add_heading("局限性", level=3)
    for limitation in paper.get("limitations") or ["未报告"]:
        doc.add_paragraph(str(limitation), style="List Bullet")


def add_cross_results_table(doc: Document, papers: list[dict[str, Any]]) -> None:
    doc.add_heading(f"{len(papers)} 篇论文最终实验结果总表", level=1)
    note = doc.add_paragraph("表 2　跨论文结果仅做并列展示；指标定义、数据集或单位不同时不做数值横比。")
    note.style = doc.styles["Caption"]
    note.paragraph_format.keep_with_next = True
    table = doc.add_table(rows=1, cols=6)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    widths = [2.0, 4.0, 2.7, 2.0, 2.0, 3.9]
    set_table_geometry(table, widths)
    for cell, value in zip(table.rows[0].cells, ("领域", "论文", "指标", "本文", "基线", "证据")):
        cell.text = value
        set_cell_shading(cell, "DCEAF2")
    set_repeat_table_header(table.rows[0])
    for paper in papers:
        for result in key_results(paper, limit=2) or [{}]:
            row = table.add_row().cells
            values = (
                paper.get("track", ""),
                paper.get("title", ""),
                result.get("metric", "未报告"),
                result.get("value", "未报告"),
                result.get("baseline", "未报告"),
                ("已核验·" if result.get("evidence_verified") else "待核验·") + str(result.get("evidence_location") or "未报告"),
            )
            for cell, value in zip(row, values):
                cell.text = str(value)
    set_table_geometry(table, widths)
    compact_table_text(table, BODY_SIZE_PT)


def build(data: dict[str, Any], output: Path) -> None:
    papers = validate(data)
    doc = Document()
    configure_document(doc)
    add_title_page(doc, data)
    add_dashboard(doc, papers)
    for track in TRACKS:
        doc.add_section(WD_SECTION.NEW_PAGE)
        doc.add_heading(track, level=1)
        for index, paper in enumerate((item for item in papers if item.get("track") == track), start=1):
            add_paper(doc, paper, index)
    doc.add_section(WD_SECTION.NEW_PAGE)
    add_cross_results_table(doc, papers)
    doc.add_section(WD_SECTION.NEW_PAGE)
    doc.add_heading("交叉领域观察与使用边界", level=1)
    doc.add_paragraph(str(data.get("cross_domain_observations") or "本日报仅概括所列论文，不代表系统综述或完整领域共识。"))
    doc.add_heading("参考链接", level=1)
    for paper in papers:
        paragraph = doc.add_paragraph(style="List Number")
        add_hyperlink(paragraph, str(paper.get("title") or "原文"), str(paper.get("landing_url") or ""))
    output.parent.mkdir(parents=True, exist_ok=True)
    doc.save(output)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Path to digest.json")
    parser.add_argument("output", type=Path, help="Path to output .docx")
    args = parser.parse_args()
    data = json.loads(args.input.read_text(encoding="utf-8"))
    build(data, args.output)
    print(args.output.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
