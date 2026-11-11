"""Learn in Minutes - Streamlit UI.

Streamlit re-runs this whole script on every click. That is why the lesson, the
quiz and the extracted text live in `st.session_state`: clicking around (or
switching tabs) never triggers a new API request. Only the "Generate" button does.
"""
from __future__ import annotations

import html
import textwrap
import time
from concurrent.futures import ThreadPoolExecutor

import streamlit as st

import hashlib
from dataclasses import replace

from book_lesson import BookUnit, chapter_done, generate_book, lesson_done, map_done
from chapters import (BOOKMARKS, CONTENTS, HEADINGS, Chapter, chapters_from_rows, detect_book, estimate_cost, extract_chapters,
                      read_chapter)
from config import get_api_key, load_settings
from generator import MISSING_KEY_MESSAGE, GenerationError, limit_text
from long_lesson import generate, plan_generation, usage_cost_usd
from pdf_extractor import PDFExtractionError, extract_text
from notes_pdf import TITLES, available_sections, build_notes_pdf, notes_filename
from lesson import MAX_QUIZ
from more_quiz import estimate_more_quiz, generate_more_questions, how_many
from quiz import QuizSession
from source_map import (
    INFERRED,
    SUPPORTED,
    SourceMap,
    build_passages,
    estimate_source_map,
    generate_source_map,
    match_concept,
)

st.set_page_config(page_title="Learn in Minutes", page_icon="📘", layout="centered")
settings = load_settings()


def _secrets_dict():
    try:
        return dict(st.secrets)
    except Exception:  # no secrets.toml is fine
        return {}


api_key = get_api_key(secrets=_secrets_dict())
ss = st.session_state
for name, default in {"file_hash": None, "extraction": None, "result": None, "quiz": None, "attempt": 0, "error": None,
                      "source_map": None, "sm_error": None, "sm_cache_checked": False}.items():
    ss.setdefault(name, default)


def reset_lesson_state():
    ss.result, ss.quiz, ss.error, ss.attempt = None, None, None, 0
    for k in [k for k in ss if k.startswith(("q_", "step"))]:
        del ss[k]


def start_quiz(lesson, n=None):
    """A fresh quiz on the first n questions of the lesson (default: MAX_QUIZ). The questions are ordered so the
    first n cover the whole lesson."""
    ss.quiz = QuizSession(lesson.quiz[: min(len(lesson.quiz), MAX_QUIZ if n is None else n)])
    ss.attempt += 1
    for k in [k for k in ss if k.startswith("q_")]:
        del ss[k]


def reset_source_map_state():
    ss.source_map, ss.sm_error, ss.sm_cache_checked = None, None, False
    ss.pop("sm_node", None)


# ---------------- books: chapter-wise or lesson-wise ----------------
@st.cache_data(show_spinner=False, max_entries=256)
def _read_chapter(_data: bytes, h: str, start: int, end: int):
    """(text, pages) of one chapter, read once per session. `h` identifies the PDF for the cache."""
    return read_chapter(_data, Chapter("", start, end), settings)


@st.cache_data(show_spinner="Reading the book's chapters…", max_entries=4)
def _detect_book(_data: bytes, h: str):
    """Scanning a whole book takes seconds, and Streamlit re-runs this script on every click: do it once."""
    return detect_book(_data, settings)


@st.cache_data(show_spinner="Reading the chosen chapters…", max_entries=16)
def _extract_chapters(_data: bytes, h: str, ranges: tuple):
    return extract_chapters(_data, [Chapter("", a, b) for a, b in ranges], settings)


def _book_unit(data: bytes, h: str, ch: Chapter) -> BookUnit:
    text, pages = _read_chapter(data, h, ch.start, ch.end)
    return BookUnit(ch, text, pages)


def book_picker(data: bytes, book):
    """Ask 'chapter-wise or lesson-wise?'. Chapters that were already made are listed as locked (they cost
    nothing and are always part of the lesson); the rest get tick boxes. Returns
    (extraction, units, (new requests, worst-case $)); units is None for 'Whole document'.
    Stops the script until there is at least one chapter."""
    import pandas as pd

    h = hashlib.sha1(data).hexdigest()[:10]
    source = {BOOKMARKS: "bookmarks", CONTENTS: "printed Table of Contents", HEADINGS: "“Chapter N” headings"}.get(book.method)
    st.info(f"📖 This looks like a book ({book.page_count} pages). "
            + (f"Its chapters were found from the PDF's {source}." if source else
               "No bookmarks, contents page or chapter headings could be found, so it is split into blocks of pages "
               "(blank leading pages skipped) - rename or change them below, e.g. to start after the preface."))
    modes = ["Chapter-wise"] + (["Lesson-wise"] if book.lessons else [])
    if book.page_count <= settings.max_pages:
        modes.append("Whole document")
    mode = st.radio("How do you want your notes?", modes, horizontal=True, key=f"book_mode_{h}",
                    help="Chapters are the main parts of the book; lessons are the sub-headings inside each chapter.")
    if mode == "Whole document":
        return extract_text(data, settings.max_file_mb, settings.max_pages), None, (0, 0.0)

    detected = book.chapters if mode == "Chapter-wise" else book.lessons
    with st.spinner("Checking which chapters are already made…"):
        all_units = [_book_unit(data, h, c) for c in detected]
        made = [u for u in all_units if chapter_done(u, settings)]
    made_ids = {(u.chapter.start, u.chapter.end) for u in made}
    todo = [u.chapter for u in all_units if (u.chapter.start, u.chapter.end) not in made_ids]

    sig = "-".join(f"{s}.{e}" for s, e in sorted(made_ids))  # a new set of made chapters = a fresh table
    included = made
    if made:
        st.markdown("**Already made** - free. Untick *Show* to leave a chapter out of the lesson; it stays saved.")
        shown = st.data_editor(
            pd.DataFrame([{"Show": True, "Title": u.chapter.title, "Pages": f"{u.chapter.start}–{u.chapter.end}",
                           "Made": "✅"} for u in made]),
            key=f"book_show_{h}_{mode}_{sig}", hide_index=True, width="stretch", num_rows="fixed",
            disabled=["Title", "Pages", "Made"],  # only 'Show' can change: a made chapter can never be re-run here
            column_config={"Show": st.column_config.CheckboxColumn("Show", default=True)},
        )
        included = [u for u, row in zip(made, shown.to_dict("records")) if row["Show"] is True]

    base_key, edit_key = f"book_rows_{h}_{mode}_{sig}", f"book_edit_{h}_{mode}_{sig}"
    if base_key not in ss:
        ss[base_key] = pd.DataFrame([{"Notes": False, "Title": c.title, "From page": c.start, "To page": c.end}
                                     for c in todo], columns=["Notes", "Title", "From page", "To page"])
    left, right, _ = st.columns([1, 1, 4])
    for col, label, value in ((left, "Select all", True), (right, "Clear", False)):
        if col.button(label, key=f"{label}_{base_key}"):
            ss[base_key] = ss[base_key].assign(Notes=value)
            ss.pop(edit_key, None)
            st.rerun()
    edited = st.data_editor(
        ss[base_key], key=edit_key, num_rows="dynamic", hide_index=True, width="stretch",
        column_config={
            "Notes": st.column_config.CheckboxColumn("Make notes", default=False),
            "Title": st.column_config.TextColumn("Title", required=True),
            "From page": st.column_config.NumberColumn("From page", min_value=1, max_value=book.page_count, step=1),
            "To page": st.column_config.NumberColumn("To page", min_value=1, max_value=book.page_count, step=1),
        },
    )
    st.caption("Tick the chapters you want. You can fix a title or a page range, delete a row, or add one at the "
               "bottom - useful when the PDF has no bookmarks.")
    ticked = [{"title": r["Title"], "start": r["From page"], "end": r["To page"]}
              for r in edited.to_dict("records") if r.get("Notes") is True or str(r.get("Notes")) == "True"]
    new_chapters, problems = chapters_from_rows(ticked, book.page_count)
    for p in problems:
        st.error(p)
    if problems or not (new_chapters or included):
        if not problems:
            st.info("Show or tick at least one chapter to continue. Only the ticked chapters are read and sent to Claude.")
        st.stop()

    new_units = [_book_unit(data, h, c) for c in new_chapters if (c.start, c.end) not in made_ids]
    too_big = [u for u in new_units if len(u.text) > settings.max_total_chars]
    for u in too_big:
        st.error(f"“{u.chapter.title}” has {len(u.text):,} characters; the limit for one chapter is "
                 f"{settings.max_total_chars:,}. Split it into smaller parts in the list above.")
    if too_big:
        st.stop()

    rows, requests_total, cost_total = [], 0, 0.0
    for u in new_units:
        lesson_free = lesson_done(u.text, settings)
        passages = u.passages(settings)
        lesson_req, lesson_cost = (0, 0.0) if lesson_free else estimate_cost(len(u.text), settings)
        map_free = map_done(u, settings)
        map_cost = 0.0 if map_free or not passages else estimate_source_map(passages, settings)[1]
        requests = lesson_req + (0 if map_free or not passages else 1)
        requests_total, cost_total = requests_total + requests, cost_total + lesson_cost + map_cost
        rows.append({"New chapter": u.chapter.title, "Pages": f"{u.chapter.start}–{u.chapter.end}",
                     "Characters": f"{len(u.text):,}", "Requests": requests,
                     "Worst-case cost": f"${lesson_cost + map_cost:.3f}"})
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption(f"{len(included)} made + {len(new_units)} new = {len(included) + len(new_units)} chapter(s) in the lesson · "
               f"new work: {requests_total} request(s), worst case ≈ **\\${cost_total:.3f}** "
               "(a ceiling; real cost is usually lower).")
    chosen = included + new_units
    chosen.sort(key=lambda u: (u.chapter.start, u.chapter.end))
    extraction = _extract_chapters(data, h, tuple((u.chapter.start, u.chapter.end) for u in chosen))
    extraction.text = "\n\n\n".join(f"{u.chapter.title}\n\n{u.text}" for u in chosen)
    extraction.char_count = len(extraction.text)  # titles are for orientation only; the cached copy has none
    return extraction, chosen, (requests_total, cost_total)


# ---------------- sidebar ----------------
with st.sidebar:
    st.header("Settings")
    st.write(f"**Model:** `{settings.model}`")
    st.write(f"**One-request limit:** {settings.max_input_chars:,} characters")
    st.write(f"**Longest PDF text:** {settings.max_total_chars:,} characters")
    st.write(f"**Max output:** {settings.max_output_tokens:,} tokens")
    st.write("**API key:** " + ("✅ configured" if api_key else "❌ not set"))
    st.caption("Change these in your .env file (see README). Results are cached on disk by content.")

st.title("📘 Learn in Minutes")
st.write("Upload a PDF lesson and get a summary, simple explanations, a Source Map linked to the PDF's pages, a diagram, and a quiz. Long PDFs are split into sections automatically.")

if not api_key:
    st.warning(MISSING_KEY_MESSAGE)
    with st.expander("How to set up your API key"):
        st.markdown(
            "1. Copy `.env.example` to `.env`\n"
            "2. Put your key after `ANTHROPIC_API_KEY=` (get one at console.anthropic.com)\n"
            "3. Stop and restart the app\n\n"
            "Alternatively use `.streamlit/secrets.toml` with `ANTHROPIC_API_KEY = \"...\"`. "
            "You can still upload a PDF and preview its text without a key."
        )

# ---------------- upload + extraction ----------------
uploaded = st.file_uploader("Upload a PDF lesson", type=["pdf"])

if uploaded is None:
    if ss.file_hash is not None:
        ss.file_hash, ss.extraction = None, None
        reset_lesson_state()
        reset_source_map_state()
    st.stop()

data = uploaded.getvalue()
try:
    book = _detect_book(data, hashlib.sha1(data).hexdigest()[:10])
    book_units, book_est = None, (0, 0.0)  # book mode: one BookUnit per chapter, each generated and cached alone
    if book:
        extraction, book_units, book_est = book_picker(data, book)
    else:
        extraction = extract_text(data, settings.max_file_mb, settings.max_pages)
except PDFExtractionError as exc:
    ss.file_hash, ss.extraction = None, None
    reset_lesson_state()
    reset_source_map_state()
    st.error(str(exc))
    st.stop()

if ss.file_hash != extraction.file_hash:  # a different PDF: forget the previous lesson
    ss.file_hash, ss.extraction = extraction.file_hash, extraction
    reset_lesson_state()
    reset_source_map_state()

of_total = f" of {len(extraction.pages)}" if len(extraction.pages) != extraction.page_count else ""
st.success(f"Read {extraction.page_count}{of_total} page(s), {extraction.char_count:,} characters - extracted locally.")
for w in extraction.warnings:
    st.warning(w)
with st.expander("Check the extracted text (this is exactly what Claude will receive)"):
    st.caption(
        "PDFs store text without real paragraphs or headings, so line breaks can look odd. "
        "What matters: is the text readable? If it is empty or garbled, the lesson will be poor."
        + (" Chapter titles here are for orientation only: Claude receives each chapter's pages separately."
           if book_units else "")
    )
    st.text_area("Extracted text", extraction.text, height=300, disabled=True, label_visibility="collapsed")

# ---------------- Source Map view ----------------
def _pages_label(pages) -> str:
    if not pages:
        return "no page"
    return f"p. {pages[0]}" if len(pages) == 1 else "pp. " + ", ".join(map(str, pages))


def _source_map_dot(title: str, nodes, selected: int) -> str:
    esc = lambda s: textwrap.shorten(s.replace("\\", "").replace('"', "'"), 40, placeholder="…")
    lines = [
        'digraph { rankdir=LR; ordering=out; node [shape=box, style="rounded,filled", fontname=Helvetica, fontsize=11];',
        f'root [label="{esc(title)}", shape=note, fillcolor="#eef2f7", fontname="Helvetica-Bold"];',
    ]
    parent = "root"
    for i, (depth, n) in enumerate(nodes):
        fill = "#d8f3dc" if n.status == SUPPORTED else "#fff3bf"
        pen = 'penwidth=3, color="#e85d04"' if i == selected else "penwidth=1"
        bold = ', fontname="Helvetica-Bold"' if depth == 0 else ""
        lines.append(f'n{i} [label="{esc(n.title)}\\n{_pages_label(n.pages)}", fillcolor="{fill}", {pen}{bold}];')
        if depth == 0:
            lines.append(f"root -> n{i};")
            parent = f"n{i}"
        else:
            lines.append(f"{parent} -> n{i};")
    return "\n".join(lines) + "\n}"


def _passage_html(passage, highlights) -> str:
    """The extracted passage, HTML-escaped, with the verified quote marked."""
    text, out, pos = passage.text, [], 0
    for h in sorted((h for h in highlights if h.passage_id == passage.id), key=lambda h: h.start):
        out += [html.escape(text[pos:h.start]), f"<mark>{html.escape(text[h.start:h.end])}</mark>"]
        pos = h.end
    out.append(html.escape(text[pos:]))
    return f'<blockquote style="font-size:0.9rem">{"".join(out).replace(chr(10), "<br>")}</blockquote>'


def _node_details(node, pages_text) -> None:
    st.markdown(f"#### {'📂 ' if node.kind == 'topic' else ''}{node.title}")
    if node.status == SUPPORTED:
        st.success(f"✅ **Supported by the PDF**: the highlighted words were found word-for-word on {_pages_label(node.pages)}.")
    elif node.grouping_only:
        st.warning("⚠️ **Inferred grouping**: the AI grouped these concepts under this topic. The topic itself has "
                   "no verified quote; its concepts carry the evidence.")
    else:
        st.warning("⚠️ **Inferred, not verified**: the AI's quote could not be found in the PDF text, so this is "
                   f"not confirmed by the document. Read the cited passage ({_pages_label(node.pages)}) yourself.")
    if node.kind == "concept" and not node.name_in_source:
        st.caption("The name of this concept was chosen by the AI; these exact words do not appear in the PDF.")
    st.markdown("**Explanation**")
    st.write(node.explanation)
    with st.expander(f"From the PDF · {_pages_label(node.pages)}", expanded=False):
        st.caption("The extracted text, unchanged.")
        for p in node.refs:
            st.caption(f"Page {p.page} · passage {p.id}")
            st.markdown(_passage_html(p, node.highlights), unsafe_allow_html=True)
    if node.status == INFERRED and node.quote and not node.grouping_only:
        st.caption(f"Quote the AI gave (not found in the PDF): “{node.quote}”")
    for page in node.pages:
        with st.expander(f"Show all text of page {page}"):
            st.text(pages_text[page - 1])


@st.fragment
def _source_map_view(smap: SourceMap, pages_text) -> None:
    nodes = smap.nodes()
    ss.setdefault("sm_node", 0)
    ss.sm_node = min(ss.sm_node, len(nodes) - 1)
    supported = sum(n.status == SUPPORTED for _, n in nodes)
    concepts = sum(1 for depth, _ in nodes if depth == 1)
    st.markdown(f"**{smap.title}** · {len(smap.topics)} topics, {concepts} concepts · "
                f"✅ {supported} supported · ⚠️ {len(nodes) - supported} inferred")
    for w in smap.warnings:
        st.caption(f"ℹ️ {w}")
    with st.expander("Concept map", expanded=True):
        st.graphviz_chart(_source_map_dot(smap.title, nodes, ss.sm_node), width="stretch")
        st.caption("Green: supported by a quote found in the PDF · Yellow: inferred, not confirmed by the PDF text. "
                   "Pick a topic or concept below to see its source.")

    def label(i: int) -> str:
        depth, n = nodes[i]
        status = "✅" if n.status == SUPPORTED else "⚠️"
        if depth == 0:  # topics stay visually distinct; only an unverified one gets a mark
            return f"📂 {n.title} · {_pages_label(n.pages)}" + ("" if n.status == SUPPORTED else f" {status}")
        return f" {status} {n.title} · {_pages_label(n.pages)}"

    left, right = st.columns([2, 3])
    with left:
        st.radio("Topics and concepts", range(len(nodes)), format_func=label, key="sm_node")
    with right:
        _node_details(nodes[ss.sm_node][1], pages_text)



# ---------------- generate: lesson + Source Map, two requests at the same time ----------------
passages, sm_notes = build_passages(extraction.pages, settings.max_total_chars)
if ss.source_map is None and not ss.sm_cache_checked and book_units is None:  # a saved map loads for free, without an API key
    ss.sm_cache_checked = True
    try:
        ss.source_map = generate_source_map(passages, settings, cache_only=True)
    except GenerationError:
        pass

text_to_send = extraction.text
too_long = book_units is None and extraction.char_count > settings.max_total_chars
if too_long:
    st.warning(
        f"The text has {extraction.char_count:,} characters; the limit is {settings.max_total_chars:,} "
        "to protect your credits."
    )
    if st.checkbox(f"Use only the first {settings.max_total_chars:,} characters"):
        text_to_send, _ = limit_text(extraction.text, settings.max_total_chars)
        too_long = False

plan = None
map_requests = 1 if passages and book_units is None else 0
sm_tokens, sm_cost = estimate_source_map(passages, settings) if passages and book_units is None else (0, 0.0)
if not too_long and book_units is None:
    plan = plan_generation(text_to_send, settings)
    if plan.mode == "sections":
        st.info(
            f"📚 This is a longer lesson. It will be split into **{plan.sections} sections** "
            f"(one mini-lesson each) plus a final overview, and the Source Map is built at the same time: "
            f"**{plan.requests + map_requests} requests** in total. "
            f"Estimated input ≈ {plan.est_input_tokens + sm_tokens:,} tokens. Worst-case cost at your configured "
            f"prices ≈ **\\${plan.est_max_cost_usd + sm_cost:.3f}** (a ceiling - real cost is usually lower). "
            "Parts that were already generated are reused for free."
        )

if plan is not None and plan.mode == "single":
    st.caption(
        f"Estimated before sending: lesson ≈ {plan.est_input_tokens:,} + Source Map ≈ {sm_tokens:,} input tokens "
        f"→ at most about \\${plan.est_max_cost_usd + sm_cost:.3f} (usually less)."
    )
if book_units is None:
    force = st.checkbox(
        "Regenerate even if this PDF was already done (costs credits)",
        value=False,
        help="Normally, a PDF you already processed is loaded from a saved copy for free. Tick this only if you want a fresh result from Claude.",
    )
    total_requests = (plan.requests if plan else 1) + map_requests
    button_label = "Generate lesson & Source Map" + (f" ({total_requests} requests)" if total_requests > 1 else "")
else:  # chapters that were made stay saved: nothing in book mode re-runs them
    force, total_requests = False, book_est[0]
    button_label = ("Generate lesson & Source Map" + (f" ({total_requests} requests)" if total_requests > 1 else "")
                    if total_requests else "Show lesson & Source Map (all chapters already made, free)")
if st.button(button_label, type="primary", disabled=too_long):
    ss.error, ss.sm_error = None, None
    progress = st.progress(0, text="Sending the text to Claude…")
    lesson_state = {"done": 0, "total": plan.requests if plan else len(book_units or []), "message": "Starting…"}

    def on_progress(done: int, total: int, message: str) -> None:
        # runs in a worker thread: only record progress here, the main thread draws it
        lesson_state.update(done=done, total=total, message=message)

    if book_units is not None:
        with ThreadPoolExecutor(max_workers=1) as pool:
            job = pool.submit(generate_book, book_units, settings, api_key=api_key, progress=on_progress)
            while not job.done():
                progress.progress(min(100, int(100 * lesson_state["done"] / max(lesson_state["total"], 1))),
                                  text=lesson_state["message"])
                time.sleep(0.25)
        try:
            ss.result, ss.source_map, ss.sm_error = job.result()
            start_quiz(ss.result.lesson)
            ss.pop("sm_node", None)
        except GenerationError as exc:
            ss.result, ss.quiz, ss.error = None, None, str(exc)
    else:
        with ThreadPoolExecutor(max_workers=2) as pool:
            lesson_job = pool.submit(generate, text_to_send, settings, api_key=api_key, use_cache=not force,
                                     progress=on_progress)
            map_job = (pool.submit(generate_source_map, passages, settings, api_key=api_key, use_cache=not force)
                       if passages else None)
            while not lesson_job.done() or (map_job is not None and not map_job.done()):
                map_done = map_job is None or map_job.done()
                finished = min(lesson_state["done"], lesson_state["total"]) + (map_requests if map_done else 0)
                progress.progress(
                    min(100, int(100 * finished / max(total_requests, 1))),
                    text=f"Lesson: {lesson_state['message']} · Source Map: {'done' if map_done else 'working…'}",
                )
                time.sleep(0.25)

        try:
            ss.result = lesson_job.result()
            start_quiz(ss.result.lesson)
            ss.attempt = 0
        except GenerationError as exc:
            ss.result, ss.quiz, ss.error = None, None, str(exc)
        if map_job is not None:
            try:
                ss.source_map = map_job.result()
                ss.pop("sm_node", None)
            except GenerationError as exc:
                ss.sm_error = str(exc)
    progress.empty()

if ss.error:
    st.error(f"Lesson: {ss.error}")
if ss.sm_error and ss.sm_error != ss.error:  # e.g. a missing API key is reported once
    st.error(f"Source Map: {ss.sm_error}")

result, sm_result = ss.result, ss.source_map
if result is None and sm_result is None:
    st.stop()
lesson = result.lesson if result else None


def _usage_note(name: str, res) -> str:
    if res is None:
        return ""
    if res.from_cache:
        return f"{name}: loaded from your saved results (no API request)"
    if res.usage:
        return (f"{name}: {res.usage.get('input_tokens', 0):,} input + {res.usage.get('output_tokens', 0):,} output tokens "
                f"≈ \\${usage_cost_usd(res.usage, settings):.4f}")
    return ""


notes = [n for n in (_usage_note("Lesson", result), _usage_note("Source Map", sm_result)) if n]
if notes:
    st.caption(" · ".join(notes) + (f". Estimated at \\${settings.price_in_per_mtok:g} / \\${settings.price_out_per_mtok:g} "
                                     "per million tokens; your Anthropic Console shows the exact charge."
                                     if any("tokens" in n for n in notes) else "."))
for w in lesson.warnings if lesson else []:
    if w.startswith("Part of the PDF is missing"):  # content was skipped: make it hard to miss
        st.warning(w, icon="⚠️")
    else:
        st.caption(f"ℹ️ {w}")

NO_LESSON = "The lesson isn't ready yet. Click **Generate lesson & Source Map** above."

# ---------------- PDF export (built locally, only when a button is clicked - no API request) ----------------
smap_for_export = sm_result.source_map if sm_result else None
# the exported quiz has the same questions as the Quiz tab shows
export_lesson = replace(lesson, quiz=lesson.quiz[: ss.quiz.total]) if lesson is not None and ss.quiz else lesson
exportable = available_sections(export_lesson, smap_for_export)


def _export_button(section, label: str, **kwargs) -> None:
    st.download_button(
        label,
        data=lambda: build_notes_pdf(section, source_name=uploaded.name, lesson=export_lesson, smap=smap_for_export),
        file_name=notes_filename(uploaded.name, section),
        mime="application/pdf",
        on_click="ignore",  # downloading must not rerun the app or reset the quiz
        key=f"export_{section or 'all'}",
        icon=":material/download:",
        **kwargs,
    )


if exportable:
    _export_button(None, "Download full study notes (PDF)",
                   help="Every tab below in one PDF, with the PDF's name and today's date on each page.")


def _tab_export(section: str, help: str | None = None) -> None:
    if section in exportable:
        st.divider()
        _export_button(section, f"Download {TITLES[section]} as PDF", help=help)


# ---------------- tabs ----------------
tab_summary, tab_learn, tab_map, tab_visual, tab_quiz = st.tabs(["Summary", "Learn", "Source Map", "Visualise", "Quiz"])

with tab_summary:
    if lesson is None:
        st.info(NO_LESSON)
    else:
        st.subheader(lesson.title)
        st.markdown("### The big picture")
        st.write(lesson.big_picture)
        if lesson.sections:
            st.markdown("### Section by section")
            for sec in lesson.sections:
                with st.expander(sec.title):
                    st.write(sec.summary)
        st.markdown("### Key points")
        for kp in lesson.key_points:
            st.markdown(f"- **{kp.title}** - {kp.detail}")
        st.markdown("### Remember this")
        for r in lesson.recap:
            st.markdown(f"- {r}")
    _tab_export("summary")

with tab_learn:
    if lesson is None:
        st.info(NO_LESSON)
    else:
        st.markdown("### Explained simply")
        smap_now = sm_result.source_map if sm_result else None
        current_section = None
        for c in lesson.concepts:
            if c.section and c.section != current_section:
                current_section = c.section
                st.markdown(f"#### {c.section}")
            with st.expander(c.name, expanded=not lesson.sections):
                st.write(c.explanation)
                if named := match_concept(smap_now, c.name):
                    st.caption(f"🗺️ The Source Map has a concept with this name ({_pages_label(named.pages)}). "
                               "This explanation was not checked against it.")
                if c.analogy:
                    st.caption(f"💡 Analogy (not from the PDF): {c.analogy}")
        st.markdown("### Real-world examples")
        st.caption("These are illustrations written to help you understand - they are not quoted from the PDF.")
        for e in lesson.examples:
            st.markdown(f"**{e.title}**" + (f"  ·  _{e.section}_" if e.section else ""))
            st.write(e.scenario)
    _tab_export("learn")

with tab_map:
    st.caption("The main topics and key concepts of this PDF, each linked to the page and passage it comes from, "
               "so you can check every explanation against the original. Covers the PDF's text only: "
               "images, diagrams and tables are not analysed yet.")
    for note in sm_notes:
        st.caption(f"ℹ️ {note}")
    if sm_result is not None:
        _source_map_view(sm_result.source_map, extraction.pages)
    elif not passages:
        st.info("No readable text was found to build a Source Map from.")
    else:
        st.info("The Source Map isn't ready yet. Click **Generate lesson & Source Map** above.")
    _tab_export("source_map")


def _dot(diagram, selected: int) -> str:
    esc = lambda s: s.replace("\\", "").replace('"', "'")
    lines = ["digraph { rankdir=LR; node [shape=box, style=\"rounded,filled\", fillcolor=\"#eef2f7\", fontname=Helvetica];"]
    for i, s in enumerate(diagram.steps):
        fill, width = ("#ffd166", 3) if i == selected else ("#eef2f7", 1)
        lines.append(f'n{i} [label="{i + 1}. {esc(s.label)}", fillcolor="{fill}", penwidth={width}];')
    lines += [f"n{i} -> n{i + 1};" for i in range(len(diagram.steps) - 1)]
    return "\n".join(lines) + "\n}"


@st.fragment
def _visual_stepper(d) -> None:
    ss.setdefault("step", 0)
    ss.step = min(ss.step, len(d.steps) - 1)
    st.graphviz_chart(_dot(d, ss.step), width="stretch")
    st.radio(
        "Select a stage",
        range(len(d.steps)),
        format_func=lambda i: f"{i + 1}. {d.steps[i].label}",
        key="step",
        horizontal=True,
    )
    st.info(d.steps[ss.step].explanation)


with tab_visual:
    if lesson is None:
        st.info(NO_LESSON)
    elif lesson.diagram is None:
        st.info("No step-by-step diagram was produced for this lesson.")
    else:
        st.markdown(f"### {lesson.diagram.title}")
        _visual_stepper(lesson.diagram)
    _tab_export("visualise")

def _quiz_controls(quiz: QuizSession) -> None:
    """How many questions to use (free: they already exist) and, for short lessons, a button for more (one request)."""
    total = len(lesson.quiz)
    choices = sorted({n for n in (5, 10, 15, 20, 30, 40, 50, 60) if n < total} | {total, quiz.total})
    if len(choices) > 1:
        pick = st.selectbox("Questions in the quiz", choices, index=choices.index(quiz.total),
                            format_func=lambda n: f"All {n}" if n == total else str(n), key=f"quiz_n_{total}")
        if total > quiz.total:
            st.caption(f"{total - quiz.total} more questions are already made, so showing them is free. "
                       "Changing the number restarts the quiz.")
        if pick != quiz.total:
            start_quiz(lesson, pick)
            st.rerun()
    add = how_many(lesson.quiz)
    if book_units is None and plan is not None and plan.mode == "single" and add:
        _, est = estimate_more_quiz(text_to_send, lesson.quiz, settings, add)
        if st.button(f"Generate {add} more questions (about \\${est:.4f})",
                     help="Sends one request to Claude with the lesson text and the existing questions, so none is "
                          "repeated. Saved afterwards: asking again for the same questions is free."):
            with st.spinner("Writing more questions…"):
                try:
                    res = generate_more_questions(text_to_send, lesson.quiz, settings, api_key=api_key)
                except GenerationError as exc:
                    ss.quiz_message = ("error", str(exc))
                else:
                    lesson.quiz.extend(res.questions)
                    start_quiz(lesson, len(lesson.quiz))
                    ss.quiz_message = ("info", f"Added {len(res.questions)} questions. " + (
                        "Loaded from your saved results (no API request)." if res.from_cache else
                        f"Cost ≈ \\${usage_cost_usd(res.usage, settings):.4f} "
                        f"({res.usage.get('input_tokens', 0):,} input + {res.usage.get('output_tokens', 0):,} output tokens)."))
            st.rerun()
    if message := ss.pop("quiz_message", None):
        (st.error if message[0] == "error" else st.info)(message[1])


with tab_quiz:
    quiz: QuizSession = ss.quiz
    if lesson is None or quiz is None:
        st.info(NO_LESSON)
    else:
        _quiz_controls(quiz)
        quiz = ss.quiz  # the controls may have started a new quiz
        if quiz.finished:
            st.markdown(f"## Your score: {quiz.score} / {quiz.total}")
            st.write(quiz.verdict())
            if st.button("Try again"):
                quiz.reset()
                ss.attempt += 1
                st.rerun()
        else:
            q = quiz.current
            st.progress(quiz.index / quiz.total, text=f"Question {quiz.index + 1} of {quiz.total}  ·  Score: {quiz.score}")
            st.markdown(f"**{q.question}**")
            key = f"q_{ss.attempt}_{quiz.index}"
            choice = st.radio("Your answer", range(len(q.options)), format_func=lambda i: q.options[i],
                              index=None, key=key, disabled=quiz.submitted, label_visibility="collapsed")
            if not quiz.submitted:
                if st.button("Submit answer", disabled=choice is None):
                    quiz.submit(choice)
                    st.rerun()
            else:
                if quiz.answers[quiz.index] == q.correct_index:
                    st.success("Correct!")
                else:
                    st.error(f"Not quite. The correct answer is: {q.options[q.correct_index]}")
                st.write(q.explanation)
                if st.button("Next question" if quiz.index + 1 < quiz.total else "See my result"):
                    quiz.next()
                    st.rerun()
    _tab_export("quiz", help="Questions first; the answer key is on a separate last page.")
