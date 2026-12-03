"""Typed questions and answers for `QSIVClient.ask`: yes/no (noul), choice and score.

Stdlib only. Limits mirror `qsiv.constants` (MAX_OPTIONS, MAX_LEVELS), which the client cannot
import: the qsiv package lives only in the GPU virtualenv."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, TypeAlias

MAX_OPTIONS: Final = 255  # qsiv.constants.MAX_OPTIONS: Choice options per question
MAX_LEVELS: Final = 26  # qsiv.constants.MAX_LEVELS: Score levels per question


def _alternatives(kind: str, values: Sequence[str], limit: int) -> tuple[str, ...]:
    if isinstance(values, str):  # a str is a Sequence[str]: never split it into characters
        raise TypeError(f"{kind} must be a sequence of strings, not one string")
    result = tuple(values)
    if not all(isinstance(value, str) for value in result):
        raise TypeError(f"{kind} must all be strings")
    if not 2 <= len(result) <= limit:
        raise ValueError(f"QSIV takes 2 to {limit} {kind} per question, got {len(result)}")
    return result


def _text(text: str) -> str:
    if not isinstance(text, str):
        raise TypeError("the question text must be a string")
    return text


@dataclass(frozen=True)
class Noul:
    """A yes/no question; answered with the probability of yes."""

    text: str

    def __post_init__(self) -> None:
        _text(self.text)


@dataclass(frozen=True)
class Choice:
    """Pick one of 2 to 255 options; answered with a probability per option."""

    text: str
    options: Sequence[str]

    def __post_init__(self) -> None:
        _text(self.text)
        object.__setattr__(self, "options", _alternatives("options", self.options, MAX_OPTIONS))


@dataclass(frozen=True)
class Score:
    """Grade on 2 to 26 ordered levels, lowest first; answered with a probability per level."""

    text: str
    levels: Sequence[str]

    def __post_init__(self) -> None:
        _text(self.text)
        object.__setattr__(self, "levels", _alternatives("levels", self.levels, MAX_LEVELS))


@dataclass(frozen=True)
class NoulAnswer:
    p_true: float  # probability of yes, in [0, 1]
    decision: bool  # p_true >= 0.5
    confidence: float  # |2 * p_true - 1|, in [0, 1]


@dataclass(frozen=True)
class ChoiceAnswer:
    index: int  # the most probable option
    option: str  # options[index], from the question that was asked
    probabilities: tuple[float, ...]  # one per option, same order
    confidence: float  # (p[index] - 1/n) / (1 - 1/n), in [0, 1]


@dataclass(frozen=True)
class ScoreAnswer:
    level: int  # the most probable level, 0 = lowest
    label: str  # levels[level], from the question that was asked
    expected: float  # probability-weighted mean level, in [0, n - 1]
    uncertainty: float  # standard deviation of the level
    probabilities: tuple[float, ...]  # one per level, lowest first
    confidence: float  # 1 - E|level - most probable| / (n - 1), in [0, 1]


Question: TypeAlias = Noul | Choice | Score
Answer: TypeAlias = NoulAnswer | ChoiceAnswer | ScoreAnswer


class InvalidAnswer(ValueError):
    """An answer that does not fit the question it answers (mapped to `invalid_answer`)."""


def _probability(value: object) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or not 0 <= value <= 1
    ):
        raise InvalidAnswer("a probability outside [0, 1]")
    return float(value)


def _distribution(answer: dict[str, object], size: int) -> tuple[float, ...]:
    probs = answer.get("probs")
    if not isinstance(probs, list) or len(probs) != size:
        raise InvalidAnswer(f"no {size} probabilities")
    result = tuple(_probability(p) for p in probs)
    if not math.isclose(sum(result), 1.0, abs_tol=1e-3):  # a float32 softmax
        raise InvalidAnswer("probabilities that do not sum to 1")
    return result


def parse_answer(question: Question, answer: object) -> Answer:
    """One service answer, checked against the question it answers. Everything but the
    probabilities is derived here (the same formulas as qsiv's QSIVService), so the reply's other
    fields are never trusted; option and level names come from the question itself."""
    if not isinstance(answer, dict):
        raise InvalidAnswer("an answer that is not an object")
    expected = (
        "noul"
        if isinstance(question, Noul)
        else "choice"
        if isinstance(question, Choice)
        else "score"
    )
    if answer.get("type") != expected:
        raise InvalidAnswer(f"an answer that is not a {expected} answer")
    if isinstance(question, Noul):
        p = _probability(answer.get("p_true"))
        return NoulAnswer(p, p >= 0.5, abs(2 * p - 1))
    names = question.options if isinstance(question, Choice) else question.levels
    probs = _distribution(answer, len(names))
    n = len(probs)
    top = max(range(n), key=probs.__getitem__)
    if isinstance(question, Choice):
        confidence = (probs[top] - 1 / n) / (1 - 1 / n)
        return ChoiceAnswer(top, names[top], probs, _clamp(confidence))
    mean = sum(p * level for level, p in enumerate(probs))
    variance = sum(p * (level - mean) ** 2 for level, p in enumerate(probs))
    spread = sum(p * abs(level - top) for level, p in enumerate(probs))
    return ScoreAnswer(
        top,
        names[top],
        min(max(mean, 0.0), n - 1.0),
        math.sqrt(max(variance, 0.0)),
        probs,
        _clamp(1 - spread / (n - 1)),
    )


def _clamp(value: float) -> float:
    return min(max(value, 0.0), 1.0)
