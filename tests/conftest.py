import copy
import sys
from pathlib import Path
from types import SimpleNamespace

import pymupdf
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import Settings  # noqa: E402

LESSON_TEXT = (
    "Photosynthesis is how plants make food. Plants take in carbon dioxide and water. "
    "Using sunlight, chloroplasts turn them into glucose and oxygen. "
) * 6

VALID_LESSON = {
    "title": "Photosynthesis",
    "big_picture": "How plants turn light into food.",
    "key_points": [{"title": "Inputs", "detail": "CO2, water, light."}],
    "concepts": [{"name": "Chloroplast", "explanation": "Where it happens.", "analogy": "A tiny kitchen."}],
    "examples": [{"title": "Houseplant", "scenario": "A plant on a windowsill."}],
    "recap": ["Plants make glucose.", "Oxygen is released."],
    "quiz": [
        {"question": f"Q{i}?", "options": ["a", "b", "c", "d"], "correct_index": i % 4, "explanation": "Because."}
        for i in range(5)
    ],
    "diagram": {
        "title": "Process",
        "steps": [{"label": "Absorb", "explanation": "Take in light."}, {"label": "Convert", "explanation": "Make glucose."}],
    },
}


@pytest.fixture
def lesson_dict():
    return copy.deepcopy(VALID_LESSON)


@pytest.fixture
def settings(tmp_path):
    return Settings(cache_dir=tmp_path / "cache")


def make_pdf(pages_text):
    doc = pymupdf.open()
    for t in pages_text:
        page = doc.new_page()
        if t:
            page.insert_textbox(pymupdf.Rect(40, 40, 550, 800), t, fontsize=11)
    data = doc.tobytes()
    doc.close()
    return data


@pytest.fixture
def good_pdf():
    return make_pdf([LESSON_TEXT] * 4)


def fake_response(payload, stop_reason="end_turn"):
    import json

    text = payload if isinstance(payload, str) else json.dumps(payload)
    return SimpleNamespace(
        content=[SimpleNamespace(type="text", text=text)],
        stop_reason=stop_reason,
        usage=SimpleNamespace(input_tokens=1200, output_tokens=900),
    )


class FakeClient:
    """Stands in for anthropic.Anthropic. Counts calls; never touches the network."""

    def __init__(self, response=None, error=None):
        self.calls = 0
        self._response, self._error = response, error
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kwargs):
        self.calls += 1
        self.kwargs = kwargs
        if self._error:
            raise self._error
        return self._response(kwargs) if callable(self._response) else self._response
