"""Books: one lesson per chapter, shown together as ONE lesson.

Each chapter is generated on its own from its own pages, so it is cached on its own (the cache is keyed
by the exact text). A chapter that was already made is therefore free, in any later combination:

    chapters 1+2 today, then 2+3 tomorrow  ->  only chapter 3 is paid for.

    chapter_done(...)     the chapter's lesson (and Source Map) are already saved
    generate_book(...)    makes what is missing, loads the rest, returns ONE merged lesson + ONE merged map
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from cache import LessonCache, make_cache_key
from chapters import Chapter
from config import Settings
from generator import GenerationError, GenerationResult
from lesson import (QUIZ_POOL_MAX, Concept, Diagram, DiagramStep, Example, KeyPoint, Lesson, LessonParseError, SectionSummary,
                    lesson_from_dict)
from long_lesson import LONG_KIND, generate
from source_map import SourceMap, SourceMapResult, build_passages, generate_source_map

MAX_DIAGRAM_STEPS = 8
Progress = Callable[[int, int, str], None]


@dataclass
class BookUnit:
    chapter: Chapter
    text: str                    # this chapter's pages only: exactly what is sent to Claude (and cached on)
    pages: List[Optional[str]]   # the whole book's page list; only this chapter's pages are filled

    def passages(self, settings: Settings):
        return build_passages(self.pages, settings.max_total_chars)[0]


# ---------------- is it already made? ----------------
def lesson_done(text: str, settings: Settings, cache: Optional[LessonCache] = None) -> bool:
    """True if this exact text has a saved lesson (same cache keys as generator / long_lesson)."""
    text = text.strip()
    cache = cache if cache is not None else LessonCache(settings.cache_dir)
    kind = "lesson" if len(text) <= settings.max_input_chars else LONG_KIND
    entry = cache.get(make_cache_key(text, settings.model, settings.max_output_tokens, settings.effort, kind=kind))
    try:
        lesson_from_dict(entry["lesson"])  # type: ignore[index]
        return True
    except (LessonParseError, KeyError, TypeError):
        return False


def map_done(unit: BookUnit, settings: Settings, cache: Optional[LessonCache] = None) -> bool:
    passages = unit.passages(settings)
    if not passages:  # nothing to map: nothing to wait for
        return True
    try:
        return generate_source_map(passages, settings, cache=cache, cache_only=True) is not None
    except GenerationError:
        return False


def chapter_done(unit: BookUnit, settings: Settings, cache: Optional[LessonCache] = None) -> bool:
    return lesson_done(unit.text, settings, cache) and map_done(unit, settings, cache)


# ---------------- merging ----------------
def _short(title: str, words: int = 5) -> str:
    parts = title.split()
    return " ".join(parts[:words]) + ("…" if len(parts) > words else "")


def merge_lessons(chapters: Sequence[Chapter], lessons: Sequence[Lesson]) -> Lesson:
    """One lesson for several chapters. Everything keeps the chapter it came from; the diagram is
    one step per chapter, built from the chapters' own summaries (no extra request)."""
    if len(lessons) == 1:
        return lessons[0]
    titles = [c.title for c in chapters]
    concepts, examples, key_points, recap, warnings = [], [], [], [], []
    for ch, les in zip(chapters, lessons):
        tag = lambda inner: f"{ch.title} › {inner}" if inner else ch.title
        concepts += [Concept(c.name, c.explanation, c.analogy, tag(c.section)) for c in les.concepts]
        examples += [Example(e.title, e.scenario, tag(e.section)) for e in les.examples]
        key_points += les.key_points[:4]
        recap += les.recap[:3]
        warnings += [f"{w} (in {ch.title})" for w in les.warnings if not w.startswith("No step-by-step diagram")]
    quiz, i = [], 0
    while len(quiz) < QUIZ_POOL_MAX and any(i < len(l.quiz) for l in lessons):  # round-robin over the chapters
        quiz += [l.quiz[i] for l in lessons if i < len(l.quiz)][: QUIZ_POOL_MAX - len(quiz)]
        i += 1
    steps = [DiagramStep(_short(ch.title), les.big_picture) for ch, les in zip(chapters, lessons)]
    if len(steps) > MAX_DIAGRAM_STEPS:
        warnings.append(f"The diagram shows the first {MAX_DIAGRAM_STEPS} of {len(steps)} chapters.")
    return Lesson(
        title=f"{len(titles)} chapters: " + ", ".join(titles)[:150],
        big_picture="\n\n".join(f"**{ch.title}.** {les.big_picture}" for ch, les in zip(chapters, lessons)),
        key_points=key_points,
        concepts=concepts,
        examples=examples,
        recap=recap,
        quiz=quiz,
        diagram=Diagram("Chapter by chapter", steps[:MAX_DIAGRAM_STEPS]),
        warnings=warnings,
        sections=[SectionSummary(ch.title, les.big_picture) for ch, les in zip(chapters, lessons)],
    )


def merge_source_maps(title: str, maps: Sequence[SourceMap], warnings: Sequence[str] = ()) -> SourceMap:
    return SourceMap(title, [t for m in maps for t in m.topics], [*warnings, *(w for m in maps for w in m.warnings)],
                     sum(m.removed for m in maps))


def _add(total: Dict[str, int], usage: Dict[str, int]) -> None:
    for k in ("input_tokens", "output_tokens"):
        total[k] = total.get(k, 0) + int(usage.get(k, 0) or 0)


# ---------------- generation ----------------
def generate_book(
    units: Sequence[BookUnit],
    settings: Settings,
    api_key: Optional[str] = None,
    client: Optional[Any] = None,
    cache: Optional[LessonCache] = None,
    use_cache: bool = True,
    progress: Optional[Progress] = None,
) -> Tuple[GenerationResult, Optional[SourceMapResult], Optional[str]]:
    """(merged lesson, merged Source Map or None, Source Map problem or None).

    Lessons run one chapter after another while the chapters' Source Maps are built alongside.
    A chapter failing stops the lessons with a message; chapters finished before it stay saved."""
    report = progress or (lambda done, total, msg: None)
    cache = cache if cache is not None else LessonCache(settings.cache_dir)
    chapters = [u.chapter for u in units]

    def lessons() -> List[GenerationResult]:
        out = []
        for i, u in enumerate(units):
            report(i, len(units), f"{u.chapter.title}…")
            try:
                out.append(generate(u.text, settings, api_key=api_key, client=client, cache=cache, use_cache=use_cache,
                                    progress=lambda d, t, m, name=u.chapter.title: report(i, len(units), f"{name}: {m}")))
            except GenerationError as exc:
                saved = f" The {i} finished chapter(s) are saved - click Generate again to continue." if i else ""
                raise type(exc)(f"{u.chapter.title}: {exc}{saved}") from None
        report(len(units), len(units), "Done")
        return out

    def maps() -> Tuple[List[SourceMapResult], List[str]]:
        done, problems = [], []
        for u in units:
            passages = u.passages(settings)
            if not passages:
                continue
            try:
                done.append(generate_source_map(passages, settings, api_key=api_key, client=client, cache=cache,
                                                use_cache=use_cache))
            except GenerationError as exc:
                problems.append(f"{u.chapter.title}: {exc}")
        return done, problems

    with ThreadPoolExecutor(max_workers=2) as pool:
        lesson_job, map_job = pool.submit(lessons), pool.submit(maps)
        results = lesson_job.result()  # raises the chapter's GenerationError
        map_results, map_problems = map_job.result()

    usage: Dict[str, int] = {}
    for r in results:
        _add(usage, r.usage)
    lesson = merge_lessons(chapters, [r.lesson for r in results])
    book_result = GenerationResult(lesson, all(r.from_cache for r in results), usage)
    if not map_results:
        return book_result, None, "; ".join(map_problems) or None
    map_usage: Dict[str, int] = {}
    for r in map_results:
        _add(map_usage, r.usage)
    notes = [f"The Source Map is missing for: {p}" for p in map_problems]
    merged = merge_source_maps(lesson.title, [r.source_map for r in map_results], notes)
    return book_result, SourceMapResult(merged, all(r.from_cache for r in map_results), map_usage), None
