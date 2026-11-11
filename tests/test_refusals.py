"""Sections that Claude's safety filter declines (stop_reason "refusal"). Fake client only."""
import pytest

from conftest import LESSON_TEXT, FakeClient, fake_response
from generator import RefusalError, generate_lesson
from lesson import lesson_from_dict
from long_lesson import SECTION_SYSTEM, generate, split_into_sections
from test_long_lesson import OVERVIEW, section_payload, small  # noqa: F401  (small is a fixture)


def text_with(markers_for_para):
    """30 paragraphs of ~1000 chars; markers_for_para(i) adds trigger words to paragraph i."""
    return "\n\n".join(f"Paragraph {i}. {markers_for_para(i)} " + "word " * 196 for i in range(30))


def client_refusing(trigger):
    """Refuses any section request whose text makes trigger(text) true."""
    def reply(kw):
        content = kw["messages"][0]["content"]
        if kw["system"] == SECTION_SYSTEM:
            return fake_response(section_payload("S"), "refusal" if trigger(content) else "end_turn")
        return fake_response(OVERVIEW)
    return FakeClient(reply)


def test_declined_section_is_retried_in_halves_and_kept_when_halves_pass(small):
    text = text_with(lambda i: "ALPHA" if i == 10 else "OMEGA" if i == 19 else "")
    n = len(split_into_sections(text, small.section_chars))
    client = client_refusing(lambda t: "ALPHA" in t and "OMEGA" in t)  # only the whole section trips it
    result = generate(text, small, client=client)
    assert client.calls == n + 1 + 2  # every section + overview + the two halves of the declined one
    assert len(result.lesson.sections) == n + 1 and not result.lesson.warnings
    assert generate(text, small, api_key=None).from_cache  # complete lesson is saved as usual


def test_still_declined_part_is_skipped_with_a_clear_warning_and_retried_later(small):
    text = text_with(lambda i: "BLOCKED" if 10 <= i < 19 else "")  # exactly section 2
    n = len(split_into_sections(text, small.section_chars))
    client = client_refusing(lambda t: "BLOCKED" in t)
    result = generate(text, small, client=client)
    warning = result.lesson.warnings[0]
    assert warning.startswith("Part of the PDF is missing") and "safety filter declined" in warning
    assert "part 1 of 2" in warning and "part 2 of 2" in warning
    assert len(result.lesson.sections) == n - 1

    again = client_refusing(lambda t: "BLOCKED" in t)
    generate(text, small, client=again)  # the incomplete lesson was not saved as finished...
    assert again.calls == 1 + 2  # ...so only the declined section (and its halves) is asked again


def test_every_section_declined_raises_friendly_error(small):
    client = client_refusing(lambda t: True)
    with pytest.raises(RefusalError, match="Every section was declined.*safety filter"):
        generate(text_with(lambda i: ""), small, client=client)


def test_short_lesson_refusal_explains_the_likely_cause(settings, lesson_dict):
    with pytest.raises(RefusalError, match="security material that quotes attack examples"):
        generate_lesson(LESSON_TEXT, settings, client=FakeClient(fake_response(lesson_dict, "refusal")))


def test_lesson_warnings_from_saved_data_are_kept_and_sanitised(lesson_dict):
    lesson_dict["warnings"] = ["  Part of the PDF is missing: x  ", 5, ""]
    assert lesson_from_dict(lesson_dict).warnings[0] == "Part of the PDF is missing: x"
    lesson_dict["warnings"] = "not a list"
    assert lesson_from_dict(lesson_dict).warnings == []


def test_split_keeps_every_paragraph_exactly_once_when_the_last_chunk_is_small():
    """Regression: merging a small last chunk used to overwrite the second-to-last section."""
    import re

    text = text_with(lambda i: "BLOCKED" if 10 <= i < 20 else "")
    chunks = split_into_sections(text, 10_000)
    numbers = [n for c in chunks for n in re.findall(r"Paragraph (\d+)\.", c)]
    assert numbers == [str(i) for i in range(30)]
