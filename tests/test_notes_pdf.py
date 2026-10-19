"""Study-notes PDF export: built locally, read back with PyMuPDF. No network."""
from datetime import date

import pymupdf
import pytest

from lesson import lesson_from_dict
from notes_pdf import SECTIONS, available_sections, build_notes_pdf, notes_filename
from source_map import source_map_from_dict
from test_source_map import GOOD, concept, passages, reply, topic

DAY = date(2026, 10, 19)


def pages_text(data):
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        return [p.get_text() for p in doc]


@pytest.fixture
def lesson(lesson_dict):
    return lesson_from_dict(lesson_dict)


@pytest.fixture
def smap():
    return source_map_from_dict(GOOD, passages())


def test_every_tab_exports_with_header_on_every_page(lesson, smap):
    for section in SECTIONS:
        pages = pages_text(build_notes_pdf(section, source_name="Networking basics.pdf", lesson=lesson, smap=smap, on=DAY))
        assert pages and all("Networking basics.pdf" in t and "19 October 2026" in t for t in pages), section


def test_full_notes_contain_every_tab_in_order(lesson, smap):
    text = "\n".join(pages_text(build_notes_pdf(None, source_name="n.pdf", lesson=lesson, smap=smap, on=DAY)))
    order = [text.index(marker) for marker in
             ("Contents: Summary, Learn, Source Map, Visualise, Quiz", "The big picture", "Explained simply",
              "Source Map: Networking", "1. Absorb", "Answer key")]
    assert order == sorted(order)


def test_quiz_answer_key_is_on_its_own_last_page(lesson, smap):
    pages = pages_text(build_notes_pdf("quiz", source_name="n.pdf", lesson=lesson, smap=smap, on=DAY))
    assert len(pages) >= 2 and "Answer key" in pages[-1]
    assert all("Answer key" not in p for p in pages[:-1])
    assert "Q0?" in pages[0] and "Because." not in pages[0]  # explanations only in the key


def test_trust_labels_are_kept(lesson, smap):
    learn = "\n".join(pages_text(build_notes_pdf("learn", source_name="n.pdf", lesson=lesson, smap=smap, on=DAY)))
    assert "Analogy (not from the PDF): A tiny kitchen." in learn
    assert "not quoted from the PDF" in learn
    mixed = source_map_from_dict(reply(topic("Routing", "A router forwards packets between different networks", ["p1-1"], [
        concept("Next hop", "routers pick the best path using magic", ["p1-1"]),
    ])), passages())
    text = " ".join(pages_text(build_notes_pdf("source_map", source_name="n.pdf", smap=mixed, on=DAY))).replace("\n", " ")
    assert "Supported: quote found in the PDF (p. 1)" in text
    assert "Inferred: not confirmed by the PDF text" in text
    assert "using magic" not in text  # an unverified quote is never printed as if it were from the PDF


def test_only_available_tabs_are_exported(lesson, smap):
    assert available_sections(None, smap) == ["source_map"]
    assert available_sections(lesson, None) == ["summary", "learn", "visualise", "quiz"]
    lesson.diagram = None
    assert "visualise" not in available_sections(lesson, smap)
    with pytest.raises(ValueError, match="nothing to export"):
        build_notes_pdf("visualise", source_name="n.pdf", lesson=lesson, smap=smap)
    with pytest.raises(ValueError):
        build_notes_pdf(None, source_name="n.pdf")
    with pytest.raises(ValueError, match="Unknown"):
        build_notes_pdf("everything", source_name="n.pdf", lesson=lesson)
    text = "\n".join(pages_text(build_notes_pdf(None, source_name="n.pdf", smap=smap, on=DAY)))
    assert "Contents: Source Map" in text and "Answer key" not in text


def test_markup_emoji_and_long_names_do_not_break_the_pdf(lesson, smap):
    lesson.concepts[0].explanation = "Use <b>tags</b> & 'quotes' 🌱 safely\nover two lines."
    long_name = "a" * 120 + ".pdf"
    pages = pages_text(build_notes_pdf("learn", source_name=long_name, lesson=lesson, smap=smap, on=DAY))
    assert "Use <b>tags</b> & 'quotes' safely\nover two lines." in pages[0]  # markup shown as text, emoji dropped
    assert pages[0].splitlines()[0].endswith("...")  # long name shortened in the header


def test_filenames_are_safe():
    assert notes_filename("My Notes (v2).pdf", None) == "My-Notes-v2-study-notes.pdf"
    assert notes_filename(r"C:\docs\net.pdf", "source_map") == "net-source-map.pdf"
    assert notes_filename("", "quiz") == "notes-quiz.pdf"
