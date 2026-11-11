"""'Generate more questions': one extra request, no repeats, saved so asking again is free."""
import copy

import pytest

from conftest import VALID_LESSON, FakeClient, fake_response
from generator import LessonGenerationError
from lesson import QUIZ_POOL_MAX, lesson_from_dict
from long_lesson import _pick_quiz
from more_quiz import MORE_COUNT, estimate_more_quiz, generate_more_questions, how_many

TEXT = "Plants make food from light, water and carbon dioxide. " * 20


def q(i, tag="N"):
    return {"question": f"{tag}{i}?", "options": ["a", "b", "c", "d"], "correct_index": i % 4, "explanation": "Because."}


@pytest.fixture
def existing():
    return lesson_from_dict(copy.deepcopy(VALID_LESSON)).quiz  # 5 questions: "Q0?" .. "Q4?"


def reply(questions):
    return FakeClient(fake_response({"quiz": questions}))


def test_adds_new_questions_with_one_request(settings, existing):
    client = reply([q(i) for i in range(5)])
    res = generate_more_questions(TEXT, existing, settings, client=client)
    assert client.calls == 1 and len(res.questions) == 5 and not res.from_cache
    prompt = client.kwargs["messages"][0]["content"]
    assert "Q0?" in prompt and "Write 5 NEW questions" in prompt  # the existing ones are sent so none is repeated
    assert res.usage["input_tokens"] > 0


def test_asking_again_for_the_same_questions_is_free(settings, existing):
    client = reply([q(i) for i in range(5)])
    first = generate_more_questions(TEXT, existing, settings, client=client)
    again = generate_more_questions(TEXT, existing, settings, client=client)
    assert client.calls == 1 and again.from_cache
    assert [x.question for x in again.questions] == [x.question for x in first.questions]


def test_a_different_set_of_existing_questions_is_a_new_request(settings, existing):
    client = reply([q(i) for i in range(5)])
    generate_more_questions(TEXT, existing, settings, client=client)
    generate_more_questions(TEXT, existing + [lesson_from_dict(copy.deepcopy(VALID_LESSON)).quiz[0].__class__(
        "Extra?", ["a", "b"], 0, "x")], settings, client=client)
    assert client.calls == 2


def test_repeats_are_dropped(settings, existing):
    client = reply([q(0, "Q"), q(1, "Q"), q(7)])  # "Q0?" and "Q1?" already exist
    res = generate_more_questions(TEXT, existing, settings, client=client)
    assert [x.question for x in res.questions] == ["N7?"]


def test_only_repeats_is_an_error_and_nothing_is_saved(settings, existing):
    client = reply([q(0, "Q")])
    with pytest.raises(LessonGenerationError, match="already exist"):
        generate_more_questions(TEXT, existing, settings, client=client)
    with pytest.raises(LessonGenerationError):
        generate_more_questions(TEXT, existing, settings, client=client)
    assert client.calls == 2  # the failed answer was not cached


def test_bad_reply_is_a_friendly_error(settings, existing):
    with pytest.raises(LessonGenerationError):
        generate_more_questions(TEXT, existing, settings, client=reply([{"question": "x?"}]))


def test_limit_and_count():
    full = [lesson_from_dict(copy.deepcopy(VALID_LESSON)).quiz[0]] * QUIZ_POOL_MAX
    assert how_many(full) == 0 and how_many(full[:-2]) == 2 and how_many(full[:5]) == MORE_COUNT


def test_no_text_or_nothing_to_add_is_refused(settings, existing):
    with pytest.raises(LessonGenerationError):
        generate_more_questions("  ", existing, settings, client=reply([q(1)]))
    with pytest.raises(LessonGenerationError, match="most questions"):
        generate_more_questions(TEXT, existing * 20, settings, client=reply([q(1)]))


def test_estimate_is_small_and_grows_with_text(settings, existing):
    tokens, cost = estimate_more_quiz(TEXT, existing, settings)
    big_tokens, big_cost = estimate_more_quiz(TEXT * 20, existing, settings)
    assert 0 < cost < 0.01 and big_tokens > tokens and big_cost > cost


def test_section_questions_are_pooled_round_robin():
    sections = [{"quiz": [{"id": f"s{s}q{i}"} for i in range(3)]} for s in range(4)]
    pool = [x["id"] for x in _pick_quiz(sections)]
    assert len(pool) == 12
    assert pool[:4] == ["s0q0", "s1q0", "s2q0", "s3q0"]  # the first 4 cover every section
    assert pool[4:8] == ["s0q1", "s1q1", "s2q1", "s3q1"]
