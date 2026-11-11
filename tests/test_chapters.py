"""Chapter detection, hand-edited lists, cost estimates and chapter-only extraction. All local."""
import pymupdf
import pytest

from chapters import (
    BOOKMARKS, CONTENTS, HEADINGS, RANGES, Chapter, chapters_from_rows, detect_book, estimate_cost, extract_chapters, scan_book,
)
from config import Settings
from pdf_extractor import PDFExtractionError
from source_map import build_passages

S = Settings()
FILLER = "This sentence is filler text so the page has enough readable characters to count as text. " * 3


def make_pdf(n_pages, page_lines=None, toc=None) -> bytes:
    """A PDF whose page i has `page_lines[i]` at the top (if any) followed by filler text."""
    doc = pymupdf.open()
    for i in range(1, n_pages + 1):
        page = doc.new_page()
        head = (page_lines or {}).get(i, "")
        page.insert_textbox(pymupdf.Rect(50, 50, 550, 780), f"{head}\n{FILLER} page{i}", fontsize=10)
    if toc:
        doc.set_toc(toc)
    return doc.tobytes()


def test_bookmarks_give_chapters_and_lessons():
    toc = [[1, "Intro", 1], [1, "Basics", 10], [2, "Variables", 10], [2, "Loops", 14], [1, "Advanced", 20]]
    scan = scan_book(make_pdf(30, toc=toc), S)
    assert scan.method == BOOKMARKS
    assert [(c.title, c.start, c.end) for c in scan.chapters] == [("Intro", 1, 9), ("Basics", 10, 19), ("Advanced", 20, 30)]
    titles = [l.title for l in scan.lessons]
    assert titles == ["Intro", "Basics › Variables", "Basics › Loops", "Advanced"]
    assert (scan.lessons[1].start, scan.lessons[1].end) == (10, 13)


def test_single_top_bookmark_goes_one_level_down():
    toc = [[1, "The Whole Book", 1], [2, "One", 1], [2, "Two", 8], [2, "Three", 15]]
    scan = scan_book(make_pdf(20, toc=toc), S)
    assert [c.title for c in scan.chapters] == ["One", "Two", "Three"]


def test_invalid_bookmark_pages_are_ignored():
    toc = [[1, "A", 1], [1, "B", 7], [1, "Broken", -1]]  # -1: a bookmark with no destination page
    scan = scan_book(make_pdf(12, toc=toc), S)
    assert [c.title for c in scan.chapters] == ["A", "B"]


def test_headings_fallback_ignores_running_headers_and_sentences():
    lines = {1: "Chapter 1: Getting started", 5: "Chapter 2 - Data", 9: "Chapter 3",
             6: "Chapter 2 - Data", 7: "Chapter 3 explains how this works."}  # a repeat and a sentence
    scan = scan_book(make_pdf(12, lines), S)
    assert scan.method == HEADINGS
    assert [(c.title, c.start, c.end) for c in scan.chapters] == [
        ("Chapter 1: Getting started", 1, 4), ("Chapter 2: Data", 5, 8), ("Chapter 3", 9, 12)]


def test_contents_page_is_not_mistaken_for_headings():
    lines = {1: "Chapter 1 ... 3\nChapter 2 ... 6\nChapter 3 ... 9", 3: "Chapter 1", 6: "Chapter 2", 9: "Chapter 3"}
    scan = scan_book(make_pdf(12, lines), S)
    assert [c.start for c in scan.chapters] == [3, 6, 9]


def test_page_blocks_when_nothing_is_found():
    scan = scan_book(make_pdf(50), S)
    assert scan.method == RANGES
    assert scan.chapters[0].start == 1 and scan.chapters[-1].end == 50
    assert all(a.end + 1 == b.start for a, b in zip(scan.chapters, scan.chapters[1:]))


def test_detect_book_rules():
    assert detect_book(make_pdf(10, toc=[[1, "A", 1], [1, "B", 5], [1, "C", 8]]), S) is None   # short lesson
    assert detect_book(make_pdf(40), S) is None                                                  # no chapters, <= max_pages
    assert detect_book(make_pdf(40, toc=[[1, "A", 1], [1, "B", 15], [1, "C", 30]]), S) is not None
    assert detect_book(make_pdf(70), S).method == RANGES                                         # too long for one lesson
    assert detect_book(b"not a pdf", S) is None                                                  # normal flow reports it


def test_book_beyond_limit_is_refused():
    with pytest.raises(PDFExtractionError, match="limit for books"):
        scan_book(make_pdf(12), Settings(max_book_pages=10))


def test_rows_are_validated():
    rows = [{"title": "A", "start": 1, "end": 5}, {"title": "", "start": None, "end": float("nan")},
            {"title": "B", "start": 9, "end": 4}, {"title": "C", "start": 3, "end": 99}, {"title": "D", "start": "x", "end": 2},
            {"title": "", "start": 6, "end": 8}]
    chapters, problems = chapters_from_rows(rows, 20)
    assert chapters == [Chapter("A", 1, 5), Chapter("Pages 6–8", 6, 8)]
    assert len(problems) == 3 and problems[0].startswith("Row 3")


def test_estimate_cost_grows_with_size_and_matches_modes():
    assert estimate_cost(5_000, S)[0] == 1
    big_requests, big_cost = estimate_cost(60_000, S)
    assert big_requests == 5 and big_cost > estimate_cost(5_000, S)[1]


def test_extract_reads_only_chosen_pages_and_keeps_page_numbers():
    data = make_pdf(30, toc=[[1, "A", 1], [1, "B", 11], [1, "C", 21]])
    scan = scan_book(data, S)
    result = extract_chapters(data, [scan.chapters[1]], S)
    assert result.page_count == 10 and len(result.pages) == 30
    assert result.pages[0] is None and result.pages[10] is not None and result.pages[20] is None
    assert "page11" in result.text and "page10 " not in result.text and "page21" not in result.text
    assert result.text.startswith("B")
    # the Source Map keeps the book's real page numbers and does not report unselected pages as empty
    passages, notes = build_passages(result.pages, 150_000)
    assert {p.page for p in passages} == set(range(11, 21)) and notes == []


def test_extract_hash_depends_on_selection():
    data = make_pdf(30, toc=[[1, "A", 1], [1, "B", 11], [1, "C", 21]])
    a, b, c = scan_book(data, S).chapters
    assert extract_chapters(data, [a], S).file_hash != extract_chapters(data, [b], S).file_hash
    assert extract_chapters(data, [a, b], S).file_hash == extract_chapters(data, [b, a], S).file_hash


def test_extract_rejects_empty_selection_and_scans():
    data = make_pdf(12)
    with pytest.raises(PDFExtractionError):
        extract_chapters(data, [], S)
    blank = pymupdf.open()
    for _ in range(12):
        blank.new_page()
    with pytest.raises(PDFExtractionError, match="scanned"):
        extract_chapters(blank.tobytes(), [Chapter("x", 1, 12)], S)


# ---------------- a book with only a printed Table of Contents (no bookmarks, no "Chapter N") ----------------
def make_contents_book(offset=11, total=60, circle=True):
    """Front matter, a contents page at PDF page 6, then chapters whose printed page numbers are `offset` lower."""
    toc = [("INTRODUCTION", 1, ["Conceptualizing a learning system", "Studying a learning system"], [2, 3]),
           ("OUTCOMES OF LEARNING", 7, ["What kind of society?", "What kinds of people?"], [7, 9]),
           ("EQUITY AND INCLUSION", 14, ["Inclusive of all"], [14]),
           ("A QUALITY CURRICULUM", 20, ["Promoting deeper disciplinary learning"], [21])]
    doc = pymupdf.open()
    for i in range(1, total + 1):
        page = doc.new_page()
        if i == 6:
            page.insert_text((200, 60), "Table of Contents", fontsize=22)
            y = 120
            for k, (title, pg, subs, sub_pages) in enumerate(toc, 1):
                if circle:
                    page.insert_text((60, y), str(k), fontsize=14)
                page.insert_text((100, y), title, fontsize=13)
                page.insert_text((500, y), str(pg), fontsize=13)
                for t, sp in zip(subs, sub_pages):
                    y += 22
                    page.insert_text((100, y), t, fontsize=11)
                    page.insert_text((500, y), str(sp), fontsize=11)
                y += 36
        else:
            head = next((t for t, pg, *_ in toc if pg + offset == i), "")
            page.insert_textbox(pymupdf.Rect(50, 50, 550, 780), f"{head}\n{FILLER} page{i}", fontsize=10)
    return doc.tobytes()


def test_printed_contents_page_with_shifted_page_numbers():
    scan = scan_book(make_contents_book(), S)
    assert scan.method == CONTENTS
    assert [(c.title, c.start, c.end) for c in scan.chapters] == [
        ("INTRODUCTION", 12, 17), ("OUTCOMES OF LEARNING", 18, 24), ("EQUITY AND INCLUSION", 25, 30),
        ("A QUALITY CURRICULUM", 31, 60)]
    assert scan.chapters[0].start > 6  # the cover, preface and contents are not part of any chapter


def test_printed_contents_page_gives_lessons_too():
    scan = scan_book(make_contents_book(), S)
    titles = [l.title for l in scan.lessons]
    assert "OUTCOMES OF LEARNING \u203a What kinds of people?" in titles
    assert titles[0].startswith("INTRODUCTION")


def test_contents_without_chapter_circles_still_found():
    scan = scan_book(make_contents_book(offset=9, circle=False), S)
    assert scan.method == CONTENTS and scan.chapters[0].title == "INTRODUCTION" and scan.chapters[0].start == 10


def test_contents_pointing_nowhere_is_ignored():
    data = make_contents_book()
    doc = pymupdf.open(stream=data, filetype="pdf")
    for i in range(6, len(doc)):  # wipe the chapter titles from the body pages
        doc[i].add_redact_annot(pymupdf.Rect(0, 0, 600, 60))
        doc[i].apply_redactions()
    assert scan_book(doc.tobytes(), S).method != CONTENTS


def test_page_blocks_skip_blank_leading_pages():
    doc = pymupdf.open()
    for i in range(40):
        page = doc.new_page()
        if i >= 3:  # three cover/blank pages first
            page.insert_textbox(pymupdf.Rect(50, 50, 550, 780), "Readable body text sentence. " * 30, fontsize=10)
    scan = scan_book(doc.tobytes(), Settings())
    assert scan.method == RANGES and scan.chapters[0].start == 4 and scan.chapters[-1].end == 40
