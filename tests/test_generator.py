"""All API behaviour is tested with a fake client - no network, no credits."""
import anthropic
import httpx2 as httpx
import pytest

from cache import LessonCache, make_cache_key
from config import get_api_key, load_settings
from conftest import LESSON_TEXT, FakeClient, fake_response
from generator import (
    GenerationError,
    InputTooLongError,
    LessonGenerationError,
    MissingAPIKeyError,
    generate_lesson,
    limit_text,
)


def _api_error(cls, status):
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    response = httpx.Response(status, request=request, json={"error": {"message": "boom"}})
    return cls("boom", response=response, body=None)


def test_successful_generation_and_request_shape(settings, lesson_dict):
    client = FakeClient(fake_response(lesson_dict))
    result = generate_lesson(LESSON_TEXT, settings, client=client)
    assert not result.from_cache and result.usage["input_tokens"] == 1200
    assert client.calls == 1
    assert client.kwargs["model"] == "claude-haiku-5-5"
    assert client.kwargs["max_tokens"] == settings.max_output_tokens
    assert "temperature" not in client.kwargs


def test_second_call_uses_cache_and_makes_no_request(settings, lesson_dict):
    client = FakeClient(fake_response(lesson_dict))
    generate_lesson(LESSON_TEXT, settings, client=client)
    again = generate_lesson(LESSON_TEXT, settings, client=client)
    assert again.from_cache and client.calls == 1


def test_cache_works_without_api_key(settings, lesson_dict):
    generate_lesson(LESSON_TEXT, settings, client=FakeClient(fake_response(lesson_dict)))
    assert generate_lesson(LESSON_TEXT, settings, api_key=None).from_cache


def test_force_bypasses_cache(settings, lesson_dict):
    client = FakeClient(fake_response(lesson_dict))
    generate_lesson(LESSON_TEXT, settings, client=client)
    generate_lesson(LESSON_TEXT, settings, client=client, use_cache=False)
    assert client.calls == 2


def test_cache_key_changes_with_text_model_and_settings():
    base = make_cache_key("a", "m", 100, "low")
    assert base == make_cache_key("a", "m", 100, "low")
    assert len({base, make_cache_key("b", "m", 100, "low"), make_cache_key("a", "m2", 100, "low"),
                make_cache_key("a", "m", 200, "low"), make_cache_key("a", "m", 100, "high")}) == 5


def test_corrupted_cache_entry_is_ignored(settings, lesson_dict):
    key = make_cache_key(LESSON_TEXT.strip(), settings.model, settings.max_output_tokens, settings.effort)
    settings.cache_dir.mkdir(parents=True)
    (settings.cache_dir / f"{key}.json").write_text("{broken", encoding="utf-8")
    client = FakeClient(fake_response(lesson_dict))
    assert not generate_lesson(LESSON_TEXT, settings, client=client).from_cache
    assert client.calls == 1


def test_missing_api_key_raises_clear_error(settings):
    with pytest.raises(MissingAPIKeyError, match="ANTHROPIC_API_KEY"):
        generate_lesson(LESSON_TEXT, settings, api_key=None)


def test_get_api_key_sources_and_placeholder():
    assert get_api_key(env={}, secrets={}) is None
    assert get_api_key(env={"ANTHROPIC_API_KEY": "your-api-key-here"}, secrets={}) is None
    assert get_api_key(env={}, secrets={"ANTHROPIC_API_KEY": "sk-test"}) == "sk-test"
    assert get_api_key(env={"ANTHROPIC_API_KEY": "sk-env"}, secrets={"ANTHROPIC_API_KEY": "x"}) == "sk-env"


def test_input_too_long_is_blocked_before_any_request(settings):
    client = FakeClient(fake_response({}))
    with pytest.raises(InputTooLongError):
        generate_lesson("x" * (settings.max_input_chars + 1), settings, client=client)
    assert client.calls == 0


def test_limit_text_truncates_and_flags():
    out, cut = limit_text("word " * 100, 50)
    assert cut and len(out) <= 50
    assert limit_text("short", 50) == ("short", False)


@pytest.mark.parametrize(
    "cls,status,expected",
    [
        (anthropic.AuthenticationError, 401, "Authentication failed"),
        (anthropic.RateLimitError, 429, "Rate limit"),
        (anthropic.InternalServerError, 500, "server"),
    ],
)
def test_api_errors_become_friendly_messages(settings, cls, status, expected):
    client = FakeClient(error=_api_error(cls, status))
    with pytest.raises(LessonGenerationError, match=expected):
        generate_lesson(LESSON_TEXT, settings, client=client)
    assert client.calls == 1  # no retry loop of our own


def test_low_credit_message(settings):
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    response = httpx.Response(400, request=request)
    err = anthropic.BadRequestError("Your credit balance is too low", response=response, body=None)
    with pytest.raises(LessonGenerationError, match="credit balance"):
        generate_lesson(LESSON_TEXT, settings, client=FakeClient(error=err))


def test_malformed_reply_gives_error_and_is_not_cached(settings):
    client = FakeClient(fake_response("this is not json"))
    with pytest.raises(LessonGenerationError, match="could not be turned"):
        generate_lesson(LESSON_TEXT, settings, client=client)
    assert LessonCache(settings.cache_dir).get(
        make_cache_key(LESSON_TEXT.strip(), settings.model, settings.max_output_tokens, settings.effort)
    ) is None


def test_truncated_and_refused_replies(settings, lesson_dict):
    with pytest.raises(LessonGenerationError, match="cut off"):
        generate_lesson(LESSON_TEXT, settings, client=FakeClient(fake_response("{", "max_tokens")))
    with pytest.raises(LessonGenerationError, match="declined"):
        generate_lesson(LESSON_TEXT, settings, client=FakeClient(fake_response(lesson_dict, "refusal")))


def test_error_messages_never_contain_the_key(settings):
    err = _api_error(anthropic.AuthenticationError, 401)
    with pytest.raises(GenerationError) as info:
        generate_lesson(LESSON_TEXT, settings, api_key="sk-ant-SECRET", client=FakeClient(error=err))
    assert "SECRET" not in str(info.value)


def test_settings_from_env_override_and_bad_values():
    s = load_settings({"LEARN_MODEL": "other", "LEARN_MAX_INPUT_CHARS": "abc", "LEARN_EFFORT": "bogus"})
    assert s.model == "other" and s.max_input_chars == 24_000 and s.effort == "low"
