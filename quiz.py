"""Quiz state and scoring - pure Python, no Streamlit, so it is easy to test."""
from __future__ import annotations

from typing import List, Optional

from lesson import QuizQuestion


class QuizSession:
    def __init__(self, questions: List[QuizQuestion]):
        if not questions:
            raise ValueError("A quiz needs at least one question.")
        self.questions = questions
        self.reset()

    def reset(self) -> None:
        self.index = 0
        self.score = 0
        self.answers: List[Optional[int]] = [None] * len(self.questions)

    @property
    def total(self) -> int:
        return len(self.questions)

    @property
    def finished(self) -> bool:
        return self.index >= self.total

    @property
    def current(self) -> QuizQuestion:
        return self.questions[self.index]

    @property
    def submitted(self) -> bool:
        return not self.finished and self.answers[self.index] is not None

    def submit(self, choice: int) -> bool:
        """Record an answer for the current question. Returns True if correct.
        A second submit for the same question is ignored so the score can't be inflated."""
        if self.finished:
            raise RuntimeError("The quiz is already finished.")
        q = self.current
        if not 0 <= choice < len(q.options):
            raise ValueError("That option does not exist.")
        if self.submitted:
            return self.answers[self.index] == q.correct_index
        self.answers[self.index] = choice
        correct = choice == q.correct_index
        if correct:
            self.score += 1
        return correct

    def next(self) -> None:
        if not self.submitted:
            raise RuntimeError("Answer the question before moving on.")
        self.index += 1

    def verdict(self) -> str:
        pct = self.score / self.total
        if pct == 1:
            return "Perfect - you've got this lesson!"
        if pct >= 0.6:
            return "Good job - review the explanations for the ones you missed."
        return "Worth another look at the Learn tab, then try again."
