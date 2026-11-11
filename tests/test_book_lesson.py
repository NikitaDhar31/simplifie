"""Books: chapters are generated one by one, a made chapter is free in any later combination, and the
chapter lessons are shown together as one lesson."""
import pytest

import book_lesson
from book_lesson import BookUnit, chapter_done, generate_book, lesson_done, map_done, merge_lessons
from chapters import Chapter
from conftest import VALID_LESSON, FakeClient, fake_response
from generator import RefusalError
from lesson import MAX_QUIZ, lesson_from_dict
from source_map import SUPPORTED, MapNode, SourceMap, SourceMapResult


def unit(n: int, start: int, end: int) -> BookUnit:
    text = f"Chapter {n} teaches topic number {n}. " * 30
    pages = [None] * 10
    for p in range(start, end + 1):
        pages[p - 1] = text
    return BookUnit(Chapter(f"Chapter {n}", start, end), text, pages)


@pytest.fixture
def fake_map(monkeypatch):
    """A stand-in Source Map builder: one topic per chapter, remembers which chapters it was asked for."""
    calls = []

    def fake(passages, settings, api_key=None, client=None, cache=None, use_cache=True, cache_only=False):
        if cache_only:
            return None
        calls.append(passages[0].page)
        node = MapNode("topic", f"Topic p{passages[0].page}", "e", "q", SUPPORTED, list(passages[:1]))
        return SourceMapResult(SourceMap("m", [node]), False, {"input_tokens": 5, "output_tokens": 5})

    monkeypatch.setattr(book_lesson, "generate_source_map", fake)
    return calls


def test_made_chapter_is_free_in_a_later_combination(settings, fake_map):
    client = FakeClient(fake_response(VALID_LESSON))
    c1, c2, c3 = unit(1, 1, 2), unit(2, 3, 4), unit(3, 5, 6)
    assert not lesson_done(c1.text, settings)

    generate_book([c1, c2], settings, client=client)
    assert client.calls == 2 and lesson_done(c1.text, settings) and lesson_done(c2.text, settings)

    result, smap, problem = generate_book([c2, c3], settings, client=client)  # chapter 2 again + new chapter 3
    assert client.calls == 3  # only chapter 3 was paid for
    assert not lesson_done(unit(9, 7, 8).text, settings) and lesson_done(c3.text, settings)
    assert problem is None and len(smap.source_map.topics) == 2


def test_chapters_are_merged_into_one_lesson(settings, fake_map):
    client = FakeClient(fake_response(VALID_LESSON))
    result, smap, _ = generate_book([unit(1, 1, 2), unit(2, 3, 4)], settings, client=client)
    lesson = result.lesson
    assert [s.title for s in lesson.sections] == ["Chapter 1", "Chapter 2"]
    assert {c.section for c in lesson.concepts} == {"Chapter 1", "Chapter 2"}
    assert [s.label for s in lesson.diagram.steps] == ["Chapter 1", "Chapter 2"]
    assert len(lesson.quiz) <= MAX_QUIZ and lesson.title.startswith("2 chapters")
    assert result.from_cache is False


def test_single_chapter_keeps_its_own_lesson(settings, fake_map):
    client = FakeClient(fake_response(VALID_LESSON))
    result, _, _ = generate_book([unit(1, 1, 2)], settings, client=client)
    assert result.lesson.title == "Photosynthesis" and result.lesson.sections == []


def test_quiz_is_spread_over_chapters():
    lesson = lesson_from_dict(VALID_LESSON)
    chapters = [Chapter(f"C{i}", i, i) for i in range(4)]
    merged = merge_lessons(chapters, [lesson] * 4)
    assert len(merged.quiz) == 20  # 4 chapters x 5 questions, all kept, taken round-robin


def test_diagram_is_capped_and_says_so():
    lesson = lesson_from_dict(VALID_LESSON)
    chapters = [Chapter(f"C{i}", i, i) for i in range(1, 11)]
    merged = merge_lessons(chapters, [lesson] * 10)
    assert len(merged.diagram.steps) == 8 and any("first 8 of 10" in w for w in merged.warnings)


def test_a_failing_chapter_keeps_the_finished_ones(settings, fake_map):
    ok = FakeClient(fake_response(VALID_LESSON))
    c1, c2 = unit(1, 1, 2), unit(2, 3, 4)
    generate_book([c1], settings, client=ok)
    bad = FakeClient(error=RefusalError("declined"))
    with pytest.raises(RefusalError, match="Chapter 2"):
        generate_book([c1, c2], settings, client=bad)
    assert lesson_done(c1.text, settings) and not lesson_done(c2.text, settings)


def test_chapter_with_no_text_needs_no_map(settings):
    empty = BookUnit(Chapter("Blank", 1, 1), "x", [""] * 3)
    assert map_done(empty, settings)
    assert not chapter_done(empty, settings)  # but its lesson is not made
