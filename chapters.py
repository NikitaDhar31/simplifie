"""Books: find the chapters of a PDF locally, then read only the chapters the user picks.

    detect_book(data, settings)   -> BookScan | None   chapters + lessons, with page ranges (no API, no OCR)
    chapters_from_rows(rows, n)   -> the user's hand-edited list, validated
    estimate_cost(chars, settings)-> (requests, worst-case $) for one chapter
    extract_chapters(data, chs)   -> ExtractionResult with ONLY those pages read

Chapter detection, best source first:
    1. the PDF's bookmarks                               -> "bookmarks"
    2. the printed Table of Contents page (its page numbers are shifted by the front matter, so the
       offset is found by looking for each title on the page it points to)   -> "contents"
    3. lines such as "Chapter 3" / "Unit 2" / "Lesson 4" near the top of pages  -> "headings"
    4. equal blocks of pages (cover and blank pages skipped)  -> "page ranges"
Chapters are the top bookmark level; lessons are the sub-headings inside them.
Nothing here touches the network.
"""
from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import pymupdf

from config import Settings
from long_lesson import CHARS_PER_TOKEN, PROMPT_OVERHEAD_TOKENS
from pdf_extractor import MIN_CHARS_PER_PAGE, ExtractionResult, PDFExtractionError, _clean

BOOKMARKS, CONTENTS, HEADINGS, RANGES = "bookmarks", "contents", "headings", "page ranges"
BOOK_MIN_PAGES = 30      # a shorter PDF is only treated as a book if it has >= 3 detected chapters
BLOCK_PAGES = 20         # page-range fallback: pages per block
HEAD_LINES = 12          # how many lines at the top of a page are searched for "Chapter N"
CONTENTS_SEARCH = 40     # the printed contents page is looked for in the first pages only
MIN_BODY_CHARS = 300     # page-block fallback: leading pages with less text (cover, blank) are skipped


@dataclass(frozen=True)
class Chapter:
    title: str
    start: int   # 1-based, inclusive
    end: int     # 1-based, inclusive

    @property
    def pages(self) -> int:
        return self.end - self.start + 1


@dataclass
class BookScan:
    page_count: int
    method: str                                   # BOOKMARKS | HEADINGS | RANGES
    chapters: List[Chapter]
    lessons: List[Chapter] = field(default_factory=list)   # empty if the book has no sub-headings
    page_chars: List[int] = field(default_factory=list)    # characters of text on each page

    def chars(self, ch: Chapter) -> int:
        return sum(self.page_chars[ch.start - 1 : ch.end])


def _tidy(title: Any) -> str:
    return re.sub(r"\s+", " ", str(title or "")).strip()[:100]


def _to_chapters(entries: Sequence[Tuple[str, int]], page_count: int) -> List[Chapter]:
    """(title, start page) entries -> chapters that run until the next entry starts."""
    entries = sorted(entries, key=lambda e: e[1])  # stable: equal pages keep their order
    out = []
    for i, (title, start) in enumerate(entries):
        nxt = entries[i + 1][1] if i + 1 < len(entries) else page_count + 1
        out.append(Chapter(title, start, max(start, min(page_count, nxt - 1))))
    return out


# ---------------- 1. bookmarks ----------------
def _from_bookmarks(toc: Sequence[Sequence[Any]], page_count: int) -> Tuple[List[Chapter], List[Chapter]]:
    rows = [(int(l), _tidy(t), int(p)) for l, t, p, *_ in toc if _tidy(t) and 1 <= int(p) <= page_count]
    levels = sorted({l for l, _, _ in rows})
    # a book often has its own title as the single level-1 bookmark: go one level down in that case
    top = next((l for l in levels if sum(1 for r in rows if r[0] == l) >= 2), None)
    if top is None:
        return [], []
    chapters = _to_chapters([(t, p) for l, t, p in rows if l == top], page_count)

    sub = top + 1
    flat = sorted((r for r in rows if r[0] in (top, sub)), key=lambda r: r[2])  # stable by page
    entries: List[Tuple[str, int]] = []
    has_subs = False
    i = 0
    while i < len(flat):
        level, title, page = flat[i]
        if level != top:  # a sub-heading before any chapter bookmark: keep it as it is
            entries.append((title, page))
            i += 1
            continue
        j = i + 1
        while j < len(flat) and flat[j][0] == sub:
            j += 1
        subs = flat[i + 1 : j]
        if not subs:
            entries.append((title, page))
        else:
            has_subs = True
            if subs[0][2] > page:  # the chapter has text before its first sub-heading
                entries.append((f"{title} (introduction)", page))
            entries += [(f"{title} › {t}", p) for _, t, p in subs]
        i = j
    return chapters, (_to_chapters(entries, page_count) if has_subs else [])


# ---------------- 2. the printed Table of Contents ----------------
def _words_of(text: str) -> List[str]:
    return re.findall(r"\w+", text.casefold())


def _rows(page) -> List[Tuple[float, List[Tuple[float, float, str]]]]:
    """The page's words grouped into visual rows: [(y, [(x0, x1, word), ...] left to right), ...]."""
    rows: List[Tuple[float, List[Tuple[float, float, str]]]] = []
    for x0, y0, x1, y1, word, *_ in sorted(page.get_text("words"), key=lambda w: ((w[1] + w[3]) / 2, w[0])):
        yc, h = (y0 + y1) / 2, max(y1 - y0, 1)
        if rows and abs(rows[-1][0] - yc) < 0.6 * h:
            rows[-1][1].append((x0, x1, word))
        else:
            rows.append((yc, [(x0, x1, word)]))
    return [(y, sorted(r)) for y, r in rows]


def _toc_row(words: Sequence[Tuple[float, float, str]]) -> Optional[Tuple[bool, str, int]]:
    """(has_chapter_marker, title, printed page) for a row like '(1)  INTRODUCTION ........ 1', else None."""
    if len(words) < 2 or not (words[-1][2].isdigit() and len(words[-1][2]) <= 4):
        return None
    page = int(words[-1][2])
    body = [w for w in words[:-1] if set(w[2]) - set(".…· _-")]  # drop dot leaders
    marker = False
    # a small number set apart on the left is a chapter circle ("1  INTRODUCTION"), not part of the title
    if len(body) >= 2 and body[0][2].isdigit() and len(body[0][2]) <= 2 and body[1][0] - body[0][1] > 10:
        marker, body = True, body[1:]
    title = " ".join(w[2] for w in body).strip(" .…")
    return (marker, title, page) if len(_words_of(title)) >= 1 and len(title) <= 120 else None


def _from_contents(doc, texts: Sequence[str], page_count: int) -> List[Tuple[int, str, int]]:
    """Read a printed contents page into bookmark-style (level, title, PDF page) rows, or [] if none is found."""
    def titled_contents(i: int) -> bool:  # "Contents" among the top rows of the page (by position, not reading order)
        rows = _rows(doc[i])
        return any("contents" in w[2].casefold() for _, r in rows[:6] for w in r) and             sum(1 for _, r in rows if _toc_row(r)) >= 3

    start = next((i for i in range(min(CONTENTS_SEARCH, page_count)) if titled_contents(i)), None)
    if start is None:
        return []
    entries: List[Tuple[bool, str, int]] = []
    contents_pages = set()
    for i in range(start, min(start + 4, page_count)):  # a long contents list can run over a few pages
        parsed = [r for r in (_toc_row(w) for _, w in _rows(doc[i])) if r]
        if len(parsed) < 3 and i > start:
            break
        entries += parsed
        contents_pages.add(i + 1)
    if len(entries) < 3:
        return []
    shouts = lambda t: any(c.isalpha() for c in t) and t == t.upper()
    top = [e[0] or shouts(e[1]) for e in entries]
    if sum(top) < 2:
        top = [True] * len(entries)  # a flat list: every row is a chapter
    haystack = {p: " ".join(_words_of(texts[p - 1])) for p in range(1, page_count + 1) if p not in contents_pages}

    def hits(offset: int, only_top: bool) -> int:  # how many titles sit on the page the contents says
        return sum(1 for (m, t, pg), is_top in zip(entries, top)
                   if (is_top or not only_top) and pg + offset in haystack
                   and " ".join(_words_of(t)) in haystack[pg + offset])

    best = max(range(-3, page_count), key=lambda d: (hits(d, False), -abs(d)))
    if hits(best, False) < max(2, sum(top) // 4):  # the titles are found nowhere near where it says
        return []
    return [(1 if is_top else 2, t, pg + best) for (m, t, pg), is_top in zip(entries, top)
            if 1 <= pg + best <= page_count]


# ---------------- 3. headings such as "Chapter 3" ----------------
_NUMBER_WORDS = "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen " \
                "sixteen seventeen eighteen nineteen twenty".split()
_HEADING = re.compile(
    r"^\s*(chapter|unit|lesson|module|part)\s+(\d{1,3}|[ivxlc]{1,6}|" + "|".join(_NUMBER_WORDS) + r")\b"
    r"\s*([:.\-–—]?)\s*(.{0,70})$",
    re.IGNORECASE,
)


def _heading(line: str) -> Optional[Tuple[str, str, str]]:
    """(keyword, number, title) if the line looks like a chapter heading, else None."""
    if len(line) > 90:
        return None
    m = _HEADING.match(line)
    if not m:
        return None
    word, number, sep, rest = m.group(1).lower(), m.group(2).lower(), m.group(3), m.group(4).strip()
    if rest and not sep and rest.endswith("."):  # "Chapter 3 explains why..." is a sentence, not a heading
        return None
    shown = number.upper() if number.isalpha() and number not in _NUMBER_WORDS else number  # roman numerals
    title = f"{word.capitalize()} {shown}"
    return word, number, f"{title}: {rest}" if rest else title


def _from_headings(page_heads: Sequence[Sequence[str]], page_count: int) -> List[Chapter]:
    found: List[Tuple[str, str, str, int]] = []
    for page_no, lines in enumerate(page_heads, 1):
        hits = [h for h in (_heading(l) for l in lines) if h]
        if not hits or len(hits) >= 3:  # 3+ on one page is a contents list, not a heading
            continue
        found.append((*hits[0], page_no))
    # use the heading word that has the most distinct numbers ("Chapter" beats a stray "Part 2")
    counts = Counter(w for w, _, _, _ in found)
    distinct = {w: len({n for ww, n, _, _ in found if ww == w}) for w in counts}
    if not distinct:
        return []
    word = max(distinct, key=lambda w: (distinct[w], counts[w]))
    if distinct[word] < 2:
        return []
    seen, entries = set(), []
    for w, number, title, page in found:
        if w == word and number not in seen:  # a running header repeats "Chapter 3" on every page
            seen.add(number)
            entries.append((title, page))
    return _to_chapters(entries, page_count)


# ---------------- 4. page blocks ----------------
def _from_blocks(page_count: int, size: int = BLOCK_PAGES, first: int = 1) -> List[Chapter]:
    span = page_count - first + 1
    blocks = max(1, round(span / size))
    step = math.ceil(span / blocks)
    return [Chapter(f"Pages {a}–{min(a + step - 1, page_count)}", a, min(a + step - 1, page_count))
            for a in range(first, page_count + 1, step)]


# ---------------- scanning ----------------
def _open(data: bytes, settings: Settings):
    if not data:
        raise PDFExtractionError("The file is empty.")
    if len(data) > settings.max_file_mb * 1024 * 1024:
        raise PDFExtractionError(f"The file is larger than {settings.max_file_mb} MB. Please use a smaller PDF.")
    if not data.lstrip()[:5].startswith(b"%PDF"):
        raise PDFExtractionError("This does not look like a PDF file.")
    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception:
        raise PDFExtractionError("The PDF is corrupted or could not be opened.") from None
    if doc.needs_pass:
        doc.close()
        raise PDFExtractionError("The PDF is password-protected. Remove the password and try again.")
    if doc.page_count == 0:
        doc.close()
        raise PDFExtractionError("The PDF has no pages.")
    return doc


def scan_book(data: bytes, settings: Settings) -> BookScan:
    """Find chapters (and lessons). Reads every page's text once, locally, to count characters."""
    doc = _open(data, settings)
    with doc:
        n = doc.page_count
        if n > settings.max_book_pages:
            raise PDFExtractionError(f"The PDF has {n} pages; the limit for books is {settings.max_book_pages}.")
        try:
            texts = [page.get_text("text") for page in doc]
            toc = doc.get_toc(simple=True)
            contents = _from_contents(doc, texts, n) if len(_from_bookmarks(toc, n)[0]) < 2 else []
        except Exception:
            raise PDFExtractionError("Text could not be read from this PDF (it may be damaged).") from None
    page_chars = [len(t) for t in texts]
    chapters: List[Chapter] = []
    lessons: List[Chapter] = []
    method = BOOKMARKS
    if toc:
        chapters, lessons = _from_bookmarks(toc, n)
    if len(chapters) < 2 and contents:
        method = CONTENTS
        chapters, lessons = _from_bookmarks(contents, n)
    if len(chapters) < 2:
        method, lessons = HEADINGS, []
        heads = [[l.strip() for l in t.splitlines() if l.strip()][:HEAD_LINES] for t in texts]
        chapters = _from_headings(heads, n)
    if len(chapters) < 2:
        first = next((i for i, c in enumerate(page_chars, 1) if c >= MIN_BODY_CHARS), 1)  # skip cover / blank pages
        method, chapters, lessons = RANGES, _from_blocks(n, first=first), []
    return BookScan(n, method, chapters, lessons, page_chars)


def detect_book(data: bytes, settings: Settings) -> Optional[BookScan]:
    """A BookScan if this PDF should go through the chapter picker, else None (use the normal flow).

    Unreadable files return None too, so the normal extraction reports the problem in its usual words."""
    try:
        doc = _open(data, settings)
    except PDFExtractionError:
        return None
    pages = doc.page_count
    doc.close()
    if pages < BOOK_MIN_PAGES:
        return None
    scan = scan_book(data, settings)  # raises for a PDF beyond max_book_pages
    if pages > settings.max_pages or (scan.method != RANGES and len(scan.chapters) >= 3):
        return scan
    return None


# ---------------- hand-edited lists ----------------
def chapters_from_rows(rows: Iterable[Dict[str, Any]], page_count: int) -> Tuple[List[Chapter], List[str]]:
    """Rows with title / start / end -> (chapters, problems). Blank rows are ignored."""
    out: List[Chapter] = []
    problems: List[str] = []
    for i, row in enumerate(rows, 1):
        title, start, end = _tidy(row.get("title")), row.get("start"), row.get("end")
        if not title and _blank(start) and _blank(end):
            continue
        try:
            a, b = int(start), int(end)
        except (TypeError, ValueError):
            problems.append(f"Row {i}: fill in both page numbers.")
            continue
        if not 1 <= a <= b <= page_count:
            problems.append(f"Row {i}: pages must be between 1 and {page_count}, and 'from' cannot be after 'to'.")
            continue
        out.append(Chapter(title or f"Pages {a}–{b}", a, b))
    return out, problems


def _blank(v: Any) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v)) or v == ""


# ---------------- cost + extraction ----------------
def estimate_cost(chars: int, settings: Settings) -> Tuple[int, float]:
    """(requests, worst-case $) for one piece of `chars` characters; mirrors long_lesson.plan_generation."""
    chars = max(0, chars)
    if chars <= settings.max_input_chars:
        requests, tokens = 1, chars / CHARS_PER_TOKEN + PROMPT_OVERHEAD_TOKENS
    else:
        sections = math.ceil(chars / settings.section_chars)
        requests = sections + 1
        tokens = chars / CHARS_PER_TOKEN + sections * (PROMPT_OVERHEAD_TOKENS + 500) + PROMPT_OVERHEAD_TOKENS
    cost = tokens / 1e6 * settings.price_in_per_mtok + requests * settings.max_output_tokens / 1e6 * settings.price_out_per_mtok
    return requests, cost


def read_chapter(data: bytes, ch: Chapter, settings: Settings) -> Tuple[str, List[Optional[str]]]:
    """(text, pages) of ONE chapter. The text is only its pages - no title - so renaming a chapter never
    changes it (the cache is keyed by this text). `pages` is the whole book's list, only these pages filled."""
    doc = _open(data, settings)
    with doc:
        n = doc.page_count
        try:
            read = {p: _clean(doc[p - 1].get_text("text")) for p in range(max(1, ch.start), min(n, ch.end) + 1)}
        except Exception:
            raise PDFExtractionError("Text could not be read from this PDF (it may be damaged).") from None
    return _clean("\n\n".join(read[p] for p in sorted(read))), [read.get(p) for p in range(1, n + 1)]


def extract_chapters(data: bytes, chapters: Sequence[Chapter], settings: Settings) -> ExtractionResult:
    """Read ONLY the pages of the chosen chapters. `pages` keeps the book's own page numbering
    (index 0 = page 1); pages that were not chosen are None, so citations still match the book."""
    if not chapters:
        raise PDFExtractionError("No chapters selected.")
    doc = _open(data, settings)
    with doc:
        n = doc.page_count
        wanted = sorted({p for ch in chapters for p in range(ch.start, ch.end + 1) if 1 <= p <= n})
        try:
            read = {p: _clean(doc[p - 1].get_text("text")) for p in wanted}
        except Exception:
            raise PDFExtractionError("Text could not be read from this PDF (it may be damaged).") from None
    parts = [f"{ch.title}\n\n" + "\n\n".join(read[p] for p in range(ch.start, ch.end + 1) if p in read)
             for ch in sorted(chapters, key=lambda c: (c.start, c.end))]
    text = _clean("\n\n\n".join(parts))
    if sum(len(t) for t in read.values()) < MIN_CHARS_PER_PAGE * len(wanted):
        raise PDFExtractionError(
            "Very little text was found in the selected chapters. They are probably scanned images, and OCR "
            "(reading text from images) is not supported. Try other chapters or a PDF with selectable text."
        )
    signature = ",".join(f"{c.start}-{c.end}" for c in sorted(chapters, key=lambda c: (c.start, c.end)))
    return ExtractionResult(
        text=text,
        page_count=len(wanted),
        char_count=len(text),
        file_hash=hashlib.sha256(data + b"|" + signature.encode()).hexdigest(),
        pages=[read.get(p) for p in range(1, n + 1)],  # type: ignore[list-item]
    )
