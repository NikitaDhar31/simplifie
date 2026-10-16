"""Learn in Minutes - Streamlit UI.

Streamlit re-runs this whole script on every click. That is why the lesson, the
quiz and the extracted text live in `st.session_state`: clicking around (or
switching tabs) never triggers a new API request. Only the "Generate" button does.
"""
from __future__ import annotations

import streamlit as st

from config import get_api_key, load_settings
from generator import MISSING_KEY_MESSAGE, GenerationError, limit_text
from long_lesson import generate, plan_generation, usage_cost_usd
from pdf_extractor import PDFExtractionError, extract_text
from quiz import QuizSession

st.set_page_config(page_title="Learn in Minutes", page_icon="📘", layout="centered")
settings = load_settings()


def _secrets_dict():
    try:
        return dict(st.secrets)
    except Exception:  # no secrets.toml is fine
        return {}


api_key = get_api_key(secrets=_secrets_dict())
ss = st.session_state
for name, default in {"file_hash": None, "extraction": None, "result": None, "quiz": None, "attempt": 0, "error": None}.items():
    ss.setdefault(name, default)


def reset_lesson_state():
    ss.result, ss.quiz, ss.error, ss.attempt = None, None, None, 0
    for k in [k for k in ss if k.startswith(("q_", "step"))]:
        del ss[k]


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
st.write("Upload a PDF lesson and get a summary, simple explanations, a diagram, and a quiz. Long PDFs are split into sections automatically.")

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
    st.stop()

data = uploaded.getvalue()
try:
    extraction = extract_text(data, settings.max_file_mb, settings.max_pages)
except PDFExtractionError as exc:
    ss.file_hash, ss.extraction = None, None
    reset_lesson_state()
    st.error(str(exc))
    st.stop()

if ss.file_hash != extraction.file_hash:  # a different PDF: forget the previous lesson
    ss.file_hash, ss.extraction = extraction.file_hash, extraction
    reset_lesson_state()

st.success(f"Read {extraction.page_count} page(s), {extraction.char_count:,} characters - extracted locally.")
for w in extraction.warnings:
    st.warning(w)
with st.expander("Check the extracted text (this is exactly what Claude will receive)"):
    st.caption(
        "PDFs store text without real paragraphs or headings, so line breaks can look odd. "
        "What matters: is the text readable? If it is empty or garbled, the lesson will be poor."
    )
    st.text_area("Extracted text", extraction.text, height=300, disabled=True, label_visibility="collapsed")

# ---------------- generate ----------------
text_to_send = extraction.text
too_long = extraction.char_count > settings.max_total_chars
if too_long:
    st.warning(
        f"The text has {extraction.char_count:,} characters; the limit is {settings.max_total_chars:,} "
        "to protect your credits."
    )
    if st.checkbox(f"Use only the first {settings.max_total_chars:,} characters"):
        text_to_send, _ = limit_text(extraction.text, settings.max_total_chars)
        too_long = False

plan = None
if not too_long:
    plan = plan_generation(text_to_send, settings)
    if plan.mode == "sections":
        st.info(
            f"📚 This is a longer lesson. It will be split into **{plan.sections} sections** "
            f"(one mini-lesson each) plus a final overview: **{plan.requests} requests** in total. "
            f"Estimated input ≈ {plan.est_input_tokens:,} tokens. Worst-case cost at your configured "
            f"prices ≈ **${plan.est_max_cost_usd:.3f}** (a ceiling - real cost is usually lower). "
            "Sections that were already generated are reused for free."
        )

if plan is not None and plan.mode == "single":
    st.caption(
        f"Estimated before sending: ≈ {plan.est_input_tokens:,} input tokens, up to {plan.max_output_tokens:,} output tokens "
        f"→ at most about ${plan.est_max_cost_usd:.3f} (usually less)."
    )
force = st.checkbox(
    "Regenerate even if this PDF was already done (costs credits)",
    value=False,
    help="Normally, a PDF you already processed is loaded from a saved copy for free. Tick this only if you want a fresh result from Claude.",
)
button_label = "Generate lesson" if plan is None or plan.requests == 1 else f"Generate lesson ({plan.requests} requests)"
if st.button(button_label, type="primary", disabled=too_long):
    ss.error = None
    progress = st.progress(0, text="Preparing the text…")

    def on_progress(done: int, total: int, message: str) -> None:
        progress.progress(min(100, int(100 * done / max(total, 1))), text=message)

    try:
        ss.result = generate(text_to_send, settings, api_key=api_key, use_cache=not force, progress=on_progress)
        ss.quiz = QuizSession(ss.result.lesson.quiz)
        ss.attempt = 0
    except GenerationError as exc:
        ss.result, ss.quiz, ss.error = None, None, str(exc)
    finally:
        progress.empty()

if ss.error:
    st.error(ss.error)

result = ss.result
if result is None:
    st.stop()
lesson = result.lesson

if result.from_cache:
    st.info("Loaded from your saved results - no API request was made.")
elif result.usage:
    cost = usage_cost_usd(result.usage, settings)
    st.caption(
        f"API usage: {result.usage.get('input_tokens', 0):,} input + {result.usage.get('output_tokens', 0):,} output tokens "
        f"≈ **${cost:.4f}** (estimated at ${settings.price_in_per_mtok:g} / ${settings.price_out_per_mtok:g} per million tokens; "
        "your Anthropic Console shows the exact charge)."
    )
for w in lesson.warnings:
    st.caption(f"ℹ️ {w}")

# ---------------- tabs ----------------
tab_summary, tab_learn, tab_visual, tab_quiz = st.tabs(["Summary", "Learn", "Visualise", "Quiz"])

with tab_summary:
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

with tab_learn:
    st.markdown("### Explained simply")
    current_section = None
    for c in lesson.concepts:
        if c.section and c.section != current_section:
            current_section = c.section
            st.markdown(f"#### {c.section}")
        with st.expander(c.name, expanded=not lesson.sections):
            st.write(c.explanation)
            if c.analogy:
                st.caption(f"💡 Analogy (not from the PDF): {c.analogy}")
    st.markdown("### Real-world examples")
    st.caption("These are illustrations written to help you understand - they are not quoted from the PDF.")
    for e in lesson.examples:
        st.markdown(f"**{e.title}**" + (f"  ·  _{e.section}_" if e.section else ""))
        st.write(e.scenario)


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
    d = lesson.diagram
    if d is None:
        st.info("No step-by-step diagram was produced for this lesson.")
    else:
        st.markdown(f"### {d.title}")
        _visual_stepper(d)

with tab_quiz:
    quiz: QuizSession = ss.quiz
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
