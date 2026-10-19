"""Study notes as PDF: one tab, or every tab in one file. Built locally - no API request.

    build_notes_pdf("quiz", ...)   -> just the Quiz tab
    build_notes_pdf(None, ...)     -> full study notes (every tab that has content)

Every page carries a header with the source PDF's name and the date. Labels that matter for trust
are kept: analogies and examples are marked as not from the PDF, and Source Map items say whether
their quote was found in the PDF ("Supported") or not ("Inferred").
"""
from __future__ import annotations

import io
import os
import re
from datetime import date
from typing import Any, Callable, Dict, List, Optional, Sequence
from xml.sax.saxutils import escape

from reportlab.graphics.shapes import Drawing, Line, Polygon
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from source_map import SUPPORTED, match_concept

SECTIONS = ("summary", "learn", "source_map", "visualise", "quiz")
TITLES = {"summary": "Summary", "learn": "Learn", "source_map": "Source Map", "visualise": "Visualise", "quiz": "Quiz"}

# ---------------- fonts ----------------
# The built-in PDF fonts only cover Western European characters. A TrueType font covers far more
# (accents, Greek, Cyrillic...). Arial ships with Windows, DejaVu with most Linux systems.
_FONT_CANDIDATES = [
    (r"C:\Windows\Fonts\arial.ttf", r"C:\Windows\Fonts\arialbd.ttf", r"C:\Windows\Fonts\ariali.ttf"),
    ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
     "/usr/share/fonts/truetype/dejavu/DejaVuSans-Oblique.ttf"),
    ("/System/Library/Fonts/Supplemental/Arial.ttf", "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
     "/System/Library/Fonts/Supplemental/Arial Italic.ttf"),
]
_FONTS: Dict[str, str] = {}


def _fonts() -> Dict[str, str]:
    if _FONTS:
        return _FONTS
    for regular, bold, italic in _FONT_CANDIDATES:
        if all(os.path.exists(p) for p in (regular, bold, italic)):
            try:
                for name, path in (("Notes", regular), ("Notes-Bold", bold), ("Notes-Italic", italic)):
                    pdfmetrics.registerFont(TTFont(name, path))
                pdfmetrics.registerFontFamily("Notes", normal="Notes", bold="Notes-Bold",
                                              italic="Notes-Italic", boldItalic="Notes-Bold")
                _FONTS.update(regular="Notes", bold="Notes-Bold", italic="Notes-Italic")
                return _FONTS
            except Exception:  # a broken font file: try the next one
                continue
    _FONTS.update(regular="Helvetica", bold="Helvetica-Bold", italic="Helvetica-Oblique")
    return _FONTS


# Emoji and pictographs are not in these fonts; drop them rather than print empty boxes.
_NO_GLYPH = re.compile("[\U00010000-\U0010FFFF\u2600-\u27BF\uFE0F\u200D]")


def _clean(text: Any) -> str:
    return _NO_GLYPH.sub("", str(text or "")).strip()


def _p(text: Any) -> str:
    """Escape model/PDF text for reportlab's mini-markup."""
    return escape(_clean(text)).replace("\n", "<br/>")


# ---------------- styles ----------------
def _styles() -> Dict[str, ParagraphStyle]:
    f = _fonts()
    base = getSampleStyleSheet()
    body = ParagraphStyle("body", parent=base["BodyText"], fontName=f["regular"], fontSize=10.5, leading=14.5,
                          spaceAfter=5)
    return {
        "title": ParagraphStyle("title", parent=body, fontName=f["bold"], fontSize=20, leading=25, spaceAfter=6),
        "h1": ParagraphStyle("h1", parent=body, fontName=f["bold"], fontSize=16, leading=21, spaceBefore=4,
                             spaceAfter=8, textColor=colors.HexColor("#1f3a5f")),
        "h2": ParagraphStyle("h2", parent=body, fontName=f["bold"], fontSize=13, leading=17, spaceBefore=10,
                             spaceAfter=4, textColor=colors.HexColor("#1f3a5f")),
        "h3": ParagraphStyle("h3", parent=body, fontName=f["bold"], fontSize=11, leading=15, spaceBefore=7, spaceAfter=2),
        "body": body,
        "bullet": ParagraphStyle("bullet", parent=body, leftIndent=12, bulletIndent=2, spaceAfter=3,
                                 bulletFontName=f["regular"]),
        "note": ParagraphStyle("note", parent=body, fontName=f["italic"], fontSize=9.5, leading=13,
                               textColor=colors.HexColor("#555555")),
        "quote": ParagraphStyle("quote", parent=body, fontSize=9.5, leading=13, leftIndent=10,
                                textColor=colors.HexColor("#333333"), borderPadding=(2, 2, 2, 6),
                                borderColor=colors.HexColor("#c9d6e3"), borderWidth=0, backColor=colors.HexColor("#f3f6fa")),
        "center": ParagraphStyle("center", parent=body, alignment=TA_CENTER),
    }


def _bullets(items: Sequence[str], s) -> List[Any]:
    return [Paragraph(text, s["bullet"], bulletText="•") for text in items]


def _pages(pages: Sequence[int]) -> str:
    if not pages:
        return ""
    return ("p. " if len(pages) == 1 else "pp. ") + ", ".join(map(str, pages))


# ---------------- sections ----------------
def _summary(lesson, smap, s) -> List[Any]:
    out: List[Any] = [Paragraph(_p(lesson.title), s["h1"]),
                      Paragraph("The big picture", s["h2"]), Paragraph(_p(lesson.big_picture), s["body"])]
    if lesson.sections:
        out.append(Paragraph("Section by section", s["h2"]))
        for sec in lesson.sections:
            out += [Paragraph(_p(sec.title), s["h3"]), Paragraph(_p(sec.summary), s["body"])]
    out.append(Paragraph("Key points", s["h2"]))
    out += _bullets([f"<b>{_p(k.title)}</b> - {_p(k.detail)}" for k in lesson.key_points], s)
    out.append(Paragraph("Remember this", s["h2"]))
    out += _bullets([_p(r) for r in lesson.recap], s)
    return out


def _learn(lesson, smap, s) -> List[Any]:
    out: List[Any] = [Paragraph("Explained simply", s["h1"])]
    current = None
    for c in lesson.concepts:
        if c.section and c.section != current:
            current = c.section
            out.append(Paragraph(_p(c.section), s["h2"]))
        block = [Paragraph(_p(c.name), s["h3"]), Paragraph(_p(c.explanation), s["body"])]
        named = match_concept(smap, c.name)
        if named:
            block.append(Paragraph(f"The Source Map has a concept with this name ({_pages(named.pages)}). "
                                   "This explanation was not checked against it.", s["note"]))
        if c.analogy:
            block.append(Paragraph(f"Analogy (not from the PDF): {_p(c.analogy)}", s["note"]))
        out.append(KeepTogether(block))
    out.append(Paragraph("Real-world examples", s["h2"]))
    out.append(Paragraph("These are illustrations written to help you understand - they are not quoted from the PDF.",
                         s["note"]))
    for e in lesson.examples:
        title = _p(e.title) + (f" <i>({_p(e.section)})</i>" if e.section else "")
        out.append(KeepTogether([Paragraph(title, s["h3"]), Paragraph(_p(e.scenario), s["body"])]))
    return out


def _status(node) -> str:
    if node.status == SUPPORTED:
        return f"Supported: quote found in the PDF ({_pages(node.pages)})"
    if getattr(node, "grouping_only", False):
        return "Inferred: a grouping suggested by the AI; its concepts carry the evidence"
    return f"Inferred: not confirmed by the PDF text (cited {_pages(node.pages)})"


def _map_node(node, s, heading: str) -> List[Any]:
    colour = "#2d6a4f" if node.status == SUPPORTED else "#9a6700"
    block = [Paragraph(_p(node.title), s[heading]),
             Paragraph(f'<font color="{colour}">{_p(_status(node))}</font>', s["note"]),
             Paragraph(_p(node.explanation), s["body"])]
    if node.status == SUPPORTED and node.quote:
        block.append(Paragraph(f"From the PDF ({_pages(node.pages)}): \u201c{_p(node.quote)}\u201d", s["quote"]))
    return [KeepTogether(block)]


def _source_map(lesson, smap, s) -> List[Any]:
    nodes = smap.nodes()
    supported = sum(n.status == SUPPORTED for _, n in nodes)
    out: List[Any] = [
        Paragraph(f"Source Map: {_p(smap.title)}", s["h1"]),
        Paragraph(f"{len(smap.topics)} topics and {sum(1 for d, _ in nodes if d == 1)} concepts. Of these "
                  f"{len(nodes)} items, {supported} are supported and {len(nodes) - supported} inferred.", s["body"]),
        Paragraph("Supported means the quote was found word-for-word in the PDF on that page. Inferred means it "
                  "was not confirmed by the PDF text - check those yourself. Explanations are written by AI.", s["note"]),
    ]
    out += [Paragraph(_p(w), s["note"]) for w in smap.warnings]
    for topic in smap.topics:
        out += _map_node(topic, s, "h2")
        for c in topic.children:
            out += _map_node(c, s, "h3")
    return out


def _arrow() -> Drawing:
    d = Drawing(20, 16)
    d.add(Line(10, 16, 10, 5, strokeColor=colors.HexColor("#7a8ca3"), strokeWidth=1.5))
    d.add(Polygon([5, 6, 15, 6, 10, 0], fillColor=colors.HexColor("#7a8ca3"), strokeColor=None))
    return d


def _visualise(lesson, smap, s) -> List[Any]:
    d = lesson.diagram
    out: List[Any] = [Paragraph(_p(d.title), s["h1"])]
    for i, step in enumerate(d.steps):
        box = Table([[Paragraph(f"<b>{i + 1}. {_p(step.label)}</b>", s["body"])],
                     [Paragraph(_p(step.explanation), s["body"])]], colWidths=[150 * mm], hAlign="LEFT")
        box.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#ffe9a8") if i == 0 else colors.HexColor("#eef2f7")),
            ("BOX", (0, 0), (-1, -1), 0.8, colors.HexColor("#9fb3c8")),
            ("LEFTPADDING", (0, 0), (-1, -1), 8), ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]))
        out.append(KeepTogether([box] + ([Table([[_arrow()]], colWidths=[150 * mm], hAlign="LEFT",
                                                style=[("ALIGN", (0, 0), (-1, -1), "CENTER")])]
                                         if i + 1 < len(d.steps) else [])))
    return out


def _quiz(lesson, smap, s) -> List[Any]:
    out: List[Any] = [Paragraph("Quiz", s["h1"]),
                      Paragraph("Try the questions first - the answer key is on the next page.", s["note"])]
    letters = "ABCDEFGH"
    for i, q in enumerate(lesson.quiz, 1):
        block = [Paragraph(f"<b>{i}. {_p(q.question)}</b>", s["body"])]
        block += [Paragraph(f"{letters[j]}. {_p(o)}", s["bullet"]) for j, o in enumerate(q.options)]
        out.append(KeepTogether(block + [Spacer(1, 4)]))
    out += [PageBreak(), Paragraph("Answer key", s["h1"])]
    for i, q in enumerate(lesson.quiz, 1):
        out.append(KeepTogether([
            Paragraph(f"<b>{i}. {letters[q.correct_index]}</b> - {_p(q.options[q.correct_index])}", s["body"]),
            Paragraph(_p(q.explanation), s["note"]),
        ]))
    return out


_BUILDERS: Dict[str, Callable] = {
    "summary": _summary, "learn": _learn, "source_map": _source_map, "visualise": _visualise, "quiz": _quiz,
}


def available_sections(lesson, smap) -> List[str]:
    """The tabs that have something to export, in tab order."""
    has = {
        "summary": lesson is not None, "learn": lesson is not None, "source_map": smap is not None,
        "visualise": lesson is not None and lesson.diagram is not None,
        "quiz": lesson is not None and bool(lesson.quiz),
    }
    return [k for k in SECTIONS if has[k]]


# ---------------- document ----------------
def _fmt_date(d: date) -> str:
    return f"{d.day} {d.strftime('%B %Y')}"


def build_notes_pdf(
    section: Optional[str],
    *,
    source_name: str,
    lesson: Any = None,
    smap: Any = None,
    on: Optional[date] = None,
) -> bytes:
    """PDF bytes for one tab (`section` in SECTIONS) or, with section=None, the full study notes."""
    sections = available_sections(lesson, smap)
    if section is not None:
        if section not in SECTIONS:
            raise ValueError(f"Unknown section: {section}")
        if section not in sections:
            raise ValueError(f"There is nothing to export for {TITLES[section]} yet.")
        sections = [section]
    if not sections:
        raise ValueError("There is nothing to export yet.")

    s = _styles()
    f = _fonts()
    when = _fmt_date(on or date.today())
    source = _clean(source_name) or "your PDF"
    header_left = f"Simplifie study notes - {source}"
    if len(header_left) > 80:
        header_left = header_left[:77] + "..."

    def decorate(canvas, doc) -> None:
        canvas.saveState()
        width, height = A4
        canvas.setFont(f["regular"], 8.5)
        canvas.setFillColor(colors.HexColor("#555555"))
        canvas.drawString(doc.leftMargin, height - 12 * mm, header_left)
        canvas.drawRightString(width - doc.rightMargin, height - 12 * mm, when)
        canvas.setStrokeColor(colors.HexColor("#c9d6e3"))
        canvas.line(doc.leftMargin, height - 14 * mm, width - doc.rightMargin, height - 14 * mm)
        canvas.drawCentredString(width / 2, 10 * mm, f"Page {doc.page}")
        canvas.restoreState()

    story: List[Any] = []
    if section is None:  # cover block for the full notes
        title = lesson.title if lesson is not None else smap.title
        story += [Paragraph(_p(title), s["title"]),
                  Paragraph(f"Study notes from <b>{_p(source)}</b> - {when}", s["body"]),
                  Paragraph("Contents: " + ", ".join(TITLES[k] for k in sections), s["note"]),
                  Paragraph("Generated by AI from your PDF. Analogies and examples are illustrations, not quotes; "
                            "check important facts against the original.", s["note"]),
                  Spacer(1, 8)]
    for i, key in enumerate(sections):
        if i and section is None:
            story.append(PageBreak())
        story += _BUILDERS[key](lesson, smap, s)

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm, topMargin=22 * mm,
                            bottomMargin=18 * mm, title=f"Study notes - {source}", author="Simplifie")
    doc.build(story, onFirstPage=decorate, onLaterPages=decorate)
    return buf.getvalue()


def notes_filename(source_name: str, section: Optional[str]) -> str:
    stem = re.sub(r"[^\w\-]+", "-", os.path.splitext(os.path.basename(source_name or "notes"))[0]).strip("-") or "notes"
    suffix = "study-notes" if section is None else section.replace("_", "-")
    return f"{stem}-{suffix}.pdf"
