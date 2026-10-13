"""The Lesson data model: the JSON schema we ask Claude for, plus strict validation.

Claude's reply is untrusted input. `lesson_from_dict` checks every field so the UI
can rely on the shape, and raises LessonParseError with a clear reason otherwise.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

QUIZ_LENGTH = 5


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


@dataclass
class Example:
    title: str
    scenario: str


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


# ---------- validation helpers ----------
def _text(d: Any, key: str, where: str, allow_empty: bool = False) -> str:
    if not isinstance(d, dict) or not isinstance(d.get(key), str):
        raise LessonParseError(f"'{where}.{key}' is missing or not text.")
    value = d[key].strip()
    if not value and not allow_empty:
        raise LessonParseError(f"'{where}.{key}' is empty.")
    return value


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
    warnings = []
    if len(quiz) > QUIZ_LENGTH:
        quiz = quiz[:QUIZ_LENGTH]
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
                    _text(c, "analogy", "concepts", allow_empty=True))
            for c in _list(data, "concepts", "lesson")
        ],
        examples=[
            Example(_text(e, "title", "examples"), _text(e, "scenario", "examples"))
            for e in _list(data, "examples", "lesson")
        ],
        recap=[str(r).strip() for r in _list(data, "recap", "lesson") if str(r).strip()],
        quiz=quiz,
        diagram=diagram,
        warnings=warnings,
    )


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
