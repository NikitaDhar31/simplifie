"""The Lesson data model: the JSON schema we ask Claude for, plus strict validation.

Claude's reply is untrusted input. `lesson_from_dict` checks every field so the UI
can rely on the shape, and raises LessonParseError with a clear reason otherwise.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

QUIZ_LENGTH = 5      # minimum / size of a single-request quiz
MAX_QUIZ = 10        # how many questions a quiz shows by default
QUIZ_POOL_MAX = 60   # most questions a lesson keeps; the user picks how many to use


class LessonParseError(ValueError):
    """The model reply was not a valid lesson."""


@dataclass
class KeyPoint:
    title: str
    detail: str


@dataclass
class Concept:
    name: str
    explanation: str
    analogy: str  # empty string when none
    section: str = ""  # section title for long lessons


@dataclass
class Example:
    title: str
    scenario: str
    section: str = ""


@dataclass
class QuizQuestion:
    question: str
    options: List[str]
    correct_index: int
    explanation: str


@dataclass
class DiagramStep:
    label: str
    explanation: str


@dataclass
class Diagram:
    title: str
    steps: List[DiagramStep]


@dataclass
class SectionSummary:
    title: str
    summary: str


@dataclass
class Lesson:
    title: str
    big_picture: str
    key_points: List[KeyPoint]
    concepts: List[Concept]
    examples: List[Example]
    recap: List[str]
    quiz: List[QuizQuestion]
    diagram: Optional[Diagram] = None
    warnings: List[str] = field(default_factory=list)
    sections: List[SectionSummary] = field(default_factory=list)


def _s(schema_type="string"):
    return {"type": schema_type}


def _obj(**props):
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


LESSON_SCHEMA: Dict[str, Any] = _obj(
    title=_s(),
    big_picture=_s(),
    key_points=dict(type="array", items=_obj(title=_s(), detail=_s())),
    concepts=dict(type="array", items=_obj(name=_s(), explanation=_s(), analogy=_s())),
    examples=dict(type="array", items=_obj(title=_s(), scenario=_s())),
    recap=dict(type="array", items=_s()),
    quiz=dict(
        type="array",
        items=_obj(
            question=_s(),
            options=dict(type="array", items=_s()),
            correct_index=_s("integer"),
            explanation=_s(),
        ),
    ),
    diagram=_obj(title=_s(), steps=dict(type="array", items=_obj(label=_s(), explanation=_s()))),
)

_KEY_POINT = _obj(title=_s(), detail=_s())
_CONCEPT = _obj(name=_s(), explanation=_s(), analogy=_s())
_EXAMPLE = _obj(title=_s(), scenario=_s())
_QUIZ_Q = _obj(
    question=_s(),
    options=dict(type="array", items=_s()),
    correct_index=_s("integer"),
    explanation=_s(),
)

# Long PDFs: one SECTION_SCHEMA reply per section, then one OVERVIEW_SCHEMA reply.
SECTION_SCHEMA: Dict[str, Any] = _obj(
    section_title=_s(),
    summary=_s(),
    key_points=dict(type="array", items=_KEY_POINT),
    concepts=dict(type="array", items=_CONCEPT),
    examples=dict(type="array", items=_EXAMPLE),
    quiz=dict(type="array", items=_QUIZ_Q),
)
OVERVIEW_SCHEMA: Dict[str, Any] = _obj(
    title=_s(),
    big_picture=_s(),
    key_points=dict(type="array", items=_KEY_POINT),
    recap=dict(type="array", items=_s()),
    diagram=_obj(title=_s(), steps=dict(type="array", items=_obj(label=_s(), explanation=_s()))),
)


# ---------- validation helpers ----------
def _text(d: Any, key: str, where: str, allow_empty: bool = False) -> str:
    if not isinstance(d, dict) or not isinstance(d.get(key), str):
        raise LessonParseError(f"'{where}.{key}' is missing or not text.")
    value = d[key].strip()
    if not value and not allow_empty:
        raise LessonParseError(f"'{where}.{key}' is empty.")
    return value


def _opt(d: Any, key: str) -> str:
    value = d.get(key) if isinstance(d, dict) else None
    return value.strip() if isinstance(value, str) else ""


def _list(d: Any, key: str, where: str, minimum: int = 1) -> list:
    value = d.get(key) if isinstance(d, dict) else None
    if not isinstance(value, list) or len(value) < minimum:
        raise LessonParseError(f"'{where}.{key}' must be a list with at least {minimum} item(s).")
    return value


def _quiz_question(q: Any, i: int) -> QuizQuestion:
    where = f"quiz[{i}]"
    options = [str(o).strip() for o in _list(q, "options", where, 2)]
    idx = q.get("correct_index")
    if isinstance(idx, bool) or not isinstance(idx, int) or not 0 <= idx < len(options):
        raise LessonParseError(f"'{where}.correct_index' does not point to one of the options.")
    return QuizQuestion(_text(q, "question", where), options, idx, _text(q, "explanation", where))


def _diagram(raw: Any) -> Optional[Diagram]:
    """The diagram is a bonus: if it is malformed we drop it instead of failing the lesson."""
    try:
        steps = [
            DiagramStep(_text(s, "label", "diagram.steps"), _text(s, "explanation", "diagram.steps"))
            for s in _list(raw, "steps", "diagram", 2)
        ]
        return Diagram(_text(raw, "title", "diagram"), steps[:8])
    except LessonParseError:
        return None


def lesson_from_dict(data: Any) -> Lesson:
    if not isinstance(data, dict):
        raise LessonParseError("The reply was not a JSON object.")
    quiz = [_quiz_question(q, i) for i, q in enumerate(_list(data, "quiz", "lesson", QUIZ_LENGTH))]
    raw_warnings = data.get("warnings") if isinstance(data.get("warnings"), list) else []
    warnings = [w.strip() for w in raw_warnings if isinstance(w, str) and w.strip()]  # e.g. skipped sections
    quiz = quiz[:QUIZ_POOL_MAX]
    diagram = _diagram(data.get("diagram"))
    if diagram is None:
        warnings.append("No step-by-step diagram could be built for this lesson.")
    return Lesson(
        title=_text(data, "title", "lesson", allow_empty=True) or "Your lesson",
        big_picture=_text(data, "big_picture", "lesson"),
        key_points=[
            KeyPoint(_text(k, "title", "key_points"), _text(k, "detail", "key_points"))
            for k in _list(data, "key_points", "lesson")
        ],
        concepts=[
            Concept(_text(c, "name", "concepts"), _text(c, "explanation", "concepts"),
                    _text(c, "analogy", "concepts", allow_empty=True), _opt(c, "section"))
            for c in _list(data, "concepts", "lesson")
        ],
        examples=[
            Example(_text(e, "title", "examples"), _text(e, "scenario", "examples"), _opt(e, "section"))
            for e in _list(data, "examples", "lesson")
        ],
        recap=[str(r).strip() for r in _list(data, "recap", "lesson") if str(r).strip()],
        quiz=quiz,
        diagram=diagram,
        warnings=warnings,
        sections=_sections(data.get("sections")),
    )


def _sections(raw: Any) -> List[SectionSummary]:
    """Optional list of {title, summary}; anything malformed is ignored, not fatal."""
    out = []
    for item in raw if isinstance(raw, list) else []:
        title, summary = _opt(item, "title"), _opt(item, "summary")
        if title and summary:
            out.append(SectionSummary(title, summary))
    return out


def validate_section(data: Any) -> Dict[str, Any]:
    """Check one section reply (long-PDF mode) and return it unchanged if valid."""
    where = "section"
    _text(data, "section_title", where)
    _text(data, "summary", where)
    for k in _list(data, "key_points", where):
        _text(k, "title", "key_points"), _text(k, "detail", "key_points")
    for c in _list(data, "concepts", where):
        _text(c, "name", "concepts"), _text(c, "explanation", "concepts"), _text(c, "analogy", "concepts", allow_empty=True)
    for e in _list(data, "examples", where):
        _text(e, "title", "examples"), _text(e, "scenario", "examples")
    for i, q in enumerate(_list(data, "quiz", where, 2)):
        _quiz_question(q, i)
    return data


def validate_overview(data: Any) -> Dict[str, Any]:
    """Check the final overview reply (long-PDF mode). The diagram stays optional."""
    _text(data, "title", "overview", allow_empty=True)
    _text(data, "big_picture", "overview")
    for k in _list(data, "key_points", "overview"):
        _text(k, "title", "key_points"), _text(k, "detail", "key_points")
    _list(data, "recap", "overview")
    return data


def parse_lesson_json(raw: str) -> Dict[str, Any]:
    """Turn the model's text into a dict, tolerating ```json fences or stray text around it."""
    if not isinstance(raw, str) or not raw.strip():
        raise LessonParseError("The model returned an empty reply.")
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip())
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                pass
    raise LessonParseError("The model reply was not valid JSON.")


def parse_lesson(raw: str) -> Lesson:
    return lesson_from_dict(parse_lesson_json(raw))
