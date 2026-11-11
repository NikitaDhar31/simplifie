"""Long-PDF mode with a fake client: sectioning, request counts, caching, partial failure."""
import anthropic
import httpx2 as httpx
import pytest

from config import Settings
from conftest import FakeClient, fake_response
from generator import InputTooLongError, LessonGenerationError, MissingAPIKeyError
from long_lesson import SECTION_SYSTEM, generate, plan_generation, split_into_sections


def long_text(n_paras=40, para_chars=1000):
    return "\n\n".join(f"Paragraph {i}. " + ("word " * (para_chars // 5)) for i in range(n_paras))


def section_payload(title="Sec"):
    q = lambda i: {"question": f"{title} Q{i}?", "options": ["a", "b", "c", "d"], "correct_index": i, "explanation": "Because."}
    return {
        "section_title": title,
        "summary": f"{title} summary.",
        "key_points": [{"title": "KP", "detail": "detail"}],
        "concepts": [{"name": f"{title} concept", "explanation": "expl", "analogy": ""}],
        "examples": [{"title": "Ex", "scenario": "scenario"}],
        "quiz": [q(0), q(1), q(2)],
    }


OVERVIEW = {
    "title": "Big lesson",
    "big_picture": "All of it.",
    "key_points": [{"title": "Overall", "detail": "d"}],
    "recap": ["one", "two"],
    "diagram": {"title": "Path", "steps": [{"label": "A", "explanation": "a"}, {"label": "B", "explanation": "b"}]},
}


def router(kwargs):
    """Reply with a section or overview depending on which system prompt was used."""
    if kwargs["system"] == SECTION_SYSTEM:
        return fake_response(section_payload(f"S{router.n}"))
    return fake_response(OVERVIEW)


@pytest.fixture
def small(tmp_path):
    return Settings(max_input_chars=2_000, section_chars=10_000, max_total_chars=100_000, cache_dir=tmp_path / "c")


def test_split_respects_size_and_keeps_all_text():
    text = long_text()
    chunks = split_into_sections(text, 10_000)
    assert len(chunks) > 1 and all(len(c) <= 12_600 for c in chunks)
    assert "Paragraph 0." in chunks[0] and "Paragraph 39." in chunks[-1]
    joined = " ".join(chunks)
    assert all(f"Paragraph {i}." in joined for i in range(40))  # nothing dropped


def test_split_hard_cuts_one_giant_paragraph():
    chunks = split_into_sections("sentence one. " * 3000, 5_000)
    assert len(chunks) > 1 and all(len(c) <= 5_000 for c in chunks)


def test_plan_single_vs_sections_vs_too_long(small):
    assert plan_generation("x" * 500, small).mode == "single"
    p = plan_generation(long_text(), small)
    assert p.mode == "sections" and p.requests == p.sections + 1 and p.est_max_cost_usd > 0
    assert plan_generation("x" * 200_000, small).too_long


def test_short_text_uses_single_request(small, lesson_dict):
    client = FakeClient(fake_response(lesson_dict))
    result = generate("Short text. " * 20, small, client=client)
    assert client.calls == 1 and not result.lesson.sections


def test_long_text_makes_n_plus_one_requests_and_merges(small):
    router.n = 0
    text = long_text()
    n = len(split_into_sections(text, small.section_chars))
    client = FakeClient(lambda kw: router(kw))
    result = generate(text, small, client=client)
    assert client.calls == n + 1
    lesson = result.lesson
    assert len(lesson.sections) == n and lesson.title == "Big lesson"
    assert len(lesson.concepts) == n and all(c.section for c in lesson.concepts)
    assert len(lesson.quiz) == 3 * n  # every section question is kept (3 per section), none thrown away
    assert all(q.question.endswith("Q0?") for q in lesson.quiz[:n])  # round 1 first (order: see test_more_quiz)
    assert lesson.diagram and result.usage["input_tokens"] == 1200 * (n + 1)


def test_second_run_is_free(small):
    text = long_text()
    client = FakeClient(lambda kw: router(kw))
    generate(text, small, client=client)
    calls = client.calls
    again = generate(text, small, client=client)
    assert again.from_cache and client.calls == calls


def test_failure_midway_keeps_finished_sections(small):
    text = long_text()
    state = {"calls": 0}

    def flaky(kw):
        state["calls"] += 1
        if state["calls"] == 3:
            request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
            raise anthropic.RateLimitError("slow down", response=httpx.Response(429, request=request), body=None)
        return router(kw)

    client = FakeClient(flaky)
    with pytest.raises(LessonGenerationError, match="Section 3 .*saved"):
        generate(text, small, client=client)
    failed_calls = client.calls

    state["calls"] = 100  # no more failures
    client2 = FakeClient(lambda kw: router(kw))
    result = generate(text, small, client=client2)
    n = len(split_into_sections(text, small.section_chars))
    assert client2.calls == (n - 2) + 1  # only the unfinished sections + overview
    assert failed_calls == 3 and len(result.lesson.sections) == n


def test_too_long_blocked_before_any_request(small):
    client = FakeClient(lambda kw: router(kw))
    with pytest.raises(InputTooLongError):
        generate("x" * 100_001, small, client=client)
    assert client.calls == 0


def test_missing_key_in_long_mode(small):
    with pytest.raises(MissingAPIKeyError, match="ANTHROPIC_API_KEY"):
        generate(long_text(), small, api_key=None)


def test_progress_callback_reports_steps(small):
    seen = []
    generate(long_text(), small, client=FakeClient(lambda kw: router(kw)), progress=lambda d, t, m: seen.append((d, t)))
    assert seen[0][0] == 0 and seen[-1][0] == seen[-1][1]


def test_usage_cost_uses_configured_prices(small):
    from long_lesson import usage_cost_usd

    cost = usage_cost_usd({"input_tokens": 5857, "output_tokens": 2767}, small)
    assert abs(cost - (5857 * 0.10 + 2767 * 0.50) / 1e6) < 1e-12
