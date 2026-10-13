import json

import pytest

from lesson import LessonParseError, parse_lesson
from quiz import QuizSession


def test_valid_lesson_parses(lesson_dict):
    lesson = parse_lesson(json.dumps(lesson_dict))
    assert lesson.title == "Photosynthesis"
    assert len(lesson.quiz) == 5
    assert lesson.diagram and len(lesson.diagram.steps) == 2


def test_json_in_code_fence_is_accepted(lesson_dict):
    assert parse_lesson("```json\n" + json.dumps(lesson_dict) + "\n```").title == "Photosynthesis"


def test_garbage_and_empty_rejected():
    for bad in ["", "   ", "not json at all", "[1, 2]"]:
        with pytest.raises(LessonParseError):
            parse_lesson(bad)


def test_missing_section_rejected(lesson_dict):
    del lesson_dict["recap"]
    with pytest.raises(LessonParseError):
        parse_lesson(json.dumps(lesson_dict))


def test_too_few_quiz_questions_rejected(lesson_dict):
    lesson_dict["quiz"] = lesson_dict["quiz"][:3]
    with pytest.raises(LessonParseError):
        parse_lesson(json.dumps(lesson_dict))


def test_bad_correct_index_rejected(lesson_dict):
    lesson_dict["quiz"][0]["correct_index"] = 9
    with pytest.raises(LessonParseError, match="correct_index"):
        parse_lesson(json.dumps(lesson_dict))


def test_bad_diagram_is_dropped_not_fatal(lesson_dict):
    lesson_dict["diagram"] = {"title": "x", "steps": []}
    lesson = parse_lesson(json.dumps(lesson_dict))
    assert lesson.diagram is None and lesson.warnings


# ---- quiz scoring ----
def make_quiz(lesson_dict):
    return QuizSession(parse_lesson(json.dumps(lesson_dict)).quiz)


def test_perfect_score(lesson_dict):
    quiz = make_quiz(lesson_dict)
    for i in range(5):
        assert quiz.submit(i % 4) is True
        quiz.next()
    assert quiz.finished and quiz.score == 5


def test_wrong_answers_and_resubmit_cannot_inflate(lesson_dict):
    quiz = make_quiz(lesson_dict)
    assert quiz.submit(1) is False  # correct is 0
    assert quiz.submit(0) is False  # second submit ignored
    assert quiz.score == 0
    quiz.next()
    assert quiz.index == 1


def test_cannot_skip_unanswered(lesson_dict):
    with pytest.raises(RuntimeError):
        make_quiz(lesson_dict).next()


def test_retry_resets(lesson_dict):
    quiz = make_quiz(lesson_dict)
    quiz.submit(0)
    quiz.next()
    quiz.reset()
    assert quiz.index == 0 and quiz.score == 0 and not quiz.submitted
