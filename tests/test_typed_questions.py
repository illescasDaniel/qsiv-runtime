"""Typed questions through QSIVClient.ask: noul, choice and score (not in the aiscript SDD page)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from qsiv_runtime import (
    Answer,
    Cause,
    Choice,
    ChoiceAnswer,
    Noul,
    NoulAnswer,
    QSIVUnavailable,
    Question,
    Score,
    ScoreAnswer,
)
from tests.conftest import Install
from tests.fakes.fake_service import (
    Generation,
    ScriptedLauncher,
    ThreadServiceLauncher,
    TypedFakeEngine,
)
from tests.helpers import make_client

# Recorded from qsiv's QSIVService on an RTX 4070 Laptop GPU (fp8), 2026-12-03: the fields the
# engine derives from "probs" must equal the ones ask() derives.
REAL_CHOICE = {
    "type": "choice",
    "choice": 1,
    "option": "db",
    "probs": [0.4824308970857017, 0.5171797491053053, 0.0003893538089929638],
    "confidence": 0.27576962365795793,
}
REAL_SCORE = {
    "type": "score",
    "level": 2,
    "level_label": "major",
    "score": 2.180212295437535,
    "uncertainty": 0.5800284720435748,
    "probs": [0.018937557554442548, 0.03753592952193972, 0.6879031728552585, 0.25562334006835935],
    "confidence": 0.889655205100272,
}
REAL_NOUL = {"type": "noul", "p_true": 0.947968691240048, "decision": True, "confidence": 0.9}
MIXED: list[Question] = [
    Noul("Did the deploy at 14:02 fail?"),
    Choice("Which service failed first?", ["api", "db", "cache"]),
    Score("How severe is the incident?", ["none", "minor", "major", "critical"]),
]


def _ask_scripted(
    install: Install, sock_dir: Path, questions: list[Question], answers: object
) -> QSIVUnavailable:
    launcher = ScriptedLauncher([Generation(replies=[{"answers": answers}])])
    client = make_client(install, sock_dir, launcher)
    try:
        with pytest.raises(QSIVUnavailable) as caught:
            client.ask("x", questions)
        return caught.value
    finally:
        client.close()
        launcher.stop()


def test_given_mixed_questions_when_asking_then_one_typed_answer_each_in_order(
    install: Install, sock_dir: Path
) -> None:
    """Noul, choice and score in one call: the engine gets qsiv's wire format, the caller typed
    answers whose derived fields match the real engine's."""
    # given
    engine = TypedFakeEngine([REAL_NOUL, REAL_CHOICE, REAL_SCORE])
    launcher = ThreadServiceLauncher(engine)
    client = make_client(install, sock_dir, launcher)
    # when
    answers: list[Answer] = client.ask("deploy log", MIXED)
    # then
    assert engine.requests == [
        {
            "state": "deploy log",
            "questions": [
                {"type": "noul", "text": "Did the deploy at 14:02 fail?"},
                {
                    "type": "choice",
                    "text": "Which service failed first?",
                    "options": ["api", "db", "cache"],
                },
                {
                    "type": "score",
                    "text": "How severe is the incident?",
                    "levels": ["none", "minor", "major", "critical"],
                },
            ],
        }
    ]
    noul, choice, score = answers
    assert isinstance(noul, NoulAnswer)
    assert noul.p_true == pytest.approx(0.947968691240048)
    assert noul.decision is True
    assert noul.confidence == pytest.approx(2 * 0.947968691240048 - 1)
    assert isinstance(choice, ChoiceAnswer)
    assert (choice.index, choice.option) == (1, "db")
    assert choice.probabilities == tuple(REAL_CHOICE["probs"])  # type: ignore[arg-type]
    assert choice.confidence == pytest.approx(REAL_CHOICE["confidence"])
    assert isinstance(score, ScoreAnswer)
    assert (score.level, score.label) == (2, "major")
    assert score.expected == pytest.approx(REAL_SCORE["score"])
    assert score.uncertainty == pytest.approx(REAL_SCORE["uncertainty"])
    assert score.confidence == pytest.approx(REAL_SCORE["confidence"])
    client.close()
    launcher.stop()


def test_given_only_choice_questions_when_asking_then_names_come_from_the_question(
    install: Install, sock_dir: Path
) -> None:
    """The reply's echoed option is never trusted: the name is options[index]."""
    # given
    echoed = {**REAL_CHOICE, "option": "something else"}
    launcher = ThreadServiceLauncher(TypedFakeEngine([echoed]))
    client = make_client(install, sock_dir, launcher)
    # when
    answers: list[ChoiceAnswer] = client.ask("x", [Choice("first?", ["api", "db", "cache"])])
    # then
    assert answers[0].option == "db"
    client.close()
    launcher.stop()


def test_given_noul_questions_when_asking_and_deciding_then_both_report_the_same_probability(
    install: Install, sock_dir: Path
) -> None:
    """ask() and the unchanged decide() share one service."""
    # given
    launcher = ThreadServiceLauncher(TypedFakeEngine([REAL_NOUL]))
    client = make_client(install, sock_dir, launcher)
    # when
    typed: list[NoulAnswer] = client.ask("x", [Noul("fail?")])
    plain = client.decide("x", ["fail?"])
    # then
    assert [a.p_true for a in typed] == plain == [pytest.approx(0.947968691240048)]
    client.close()
    launcher.stop()


@pytest.mark.parametrize(
    ("answers", "reason"),
    [
        ("not a list", "expected 3 answers, got no list"),
        ([REAL_NOUL, REAL_CHOICE], "expected 3 answers, got 2"),
        ([REAL_NOUL, REAL_SCORE, REAL_SCORE], "question 2: an answer that is not a choice answer"),
        ([REAL_NOUL, "x", REAL_SCORE], "question 2: an answer that is not an object"),
        ([{"type": "noul", "p_true": True}, REAL_CHOICE, REAL_SCORE], "question 1: a probability"),
        ([{"type": "noul", "p_true": 1.5}, REAL_CHOICE, REAL_SCORE], "question 1: a probability"),
        (
            [REAL_NOUL, {**REAL_CHOICE, "probs": [0.5, 0.5]}, REAL_SCORE],
            "question 2: no 3 probabilities",
        ),
        (
            [REAL_NOUL, {**REAL_CHOICE, "probs": [0.5, math.nan, 0.5]}, REAL_SCORE],
            "question 2: a probability",
        ),
        (
            [REAL_NOUL, {**REAL_CHOICE, "probs": [0.5, 0.4, 0.4]}, REAL_SCORE],
            "question 2: probabilities that do not sum to 1",
        ),
        (
            [REAL_NOUL, REAL_CHOICE, {**REAL_SCORE, "probs": None}],
            "question 3: no 4 probabilities",
        ),
    ],
)
def test_given_an_answer_that_does_not_fit_when_asking_then_invalid_answer(
    install: Install, sock_dir: Path, answers: object, reason: str
) -> None:
    """One bad answer rejects the whole reply (as S12 does for decide)."""
    # given / when
    exc = _ask_scripted(install, sock_dir, MIXED, answers)
    # then
    assert exc.diagnostic.cause is Cause.INVALID_ANSWER
    assert exc.message.startswith(f"QSIV returned an invalid answer ({reason}")


def test_given_a_too_large_refusal_when_asking_then_too_large(
    install: Install, sock_dir: Path
) -> None:
    """Service errors map exactly as for decide()."""
    # given
    refusal: dict[str, object] = {"error": "input too long", "diagnostic": {"cause": "too_large"}}
    launcher = ScriptedLauncher([Generation(replies=[refusal])])
    client = make_client(install, sock_dir, launcher)
    # when
    with pytest.raises(QSIVUnavailable) as caught:
        client.ask("x", MIXED)
    # then
    assert caught.value.diagnostic.cause is Cause.TOO_LARGE
    client.close()
    launcher.stop()


@pytest.mark.parametrize("count", [0, 9])
def test_given_no_or_too_many_questions_when_asking_then_value_error_before_any_start(
    install: Install, sock_dir: Path, count: int
) -> None:
    # given
    launcher = ScriptedLauncher([])
    client = make_client(install, sock_dir, launcher)
    # when / then
    with pytest.raises(ValueError, match=f"1 to 8 questions per call, got {count}"):
        client.ask("x", [Noul("q")] * count)
    assert launcher.starts == 0


@pytest.mark.parametrize(
    ("build", "message"),
    [
        (lambda: Choice("q", ["only"]), "2 to 255 options per question, got 1"),
        (
            lambda: Choice("q", [str(i) for i in range(256)]),
            "2 to 255 options per question, got 256",
        ),
        (lambda: Score("q", ["low"]), "2 to 26 levels per question, got 1"),
        (lambda: Score("q", [str(i) for i in range(27)]), "2 to 26 levels per question, got 27"),
    ],
)
def test_given_too_few_or_too_many_alternatives_when_building_then_value_error(
    build: object, message: str
) -> None:
    # given / when / then
    with pytest.raises(ValueError, match=message):
        build()  # type: ignore[operator]


def test_given_a_single_string_as_options_when_building_then_type_error() -> None:
    """A str is a Sequence[str]: it must not become one option per character."""
    # given / when / then
    with pytest.raises(TypeError, match="not one string"):
        Choice("q", "abc")
    with pytest.raises(TypeError, match="must all be strings"):
        Score("q", ["low", 2])  # type: ignore[list-item]


def test_given_a_plain_string_question_when_asking_then_type_error(
    install: Install, sock_dir: Path
) -> None:
    # given
    launcher = ScriptedLauncher([])
    client = make_client(install, sock_dir, launcher)
    # when / then
    with pytest.raises(TypeError, match="Noul, Choice or Score"):
        client.ask("x", ["did it fail?"])  # type: ignore[list-item]
    assert launcher.starts == 0


def test_given_options_when_building_then_they_are_stored_as_a_tuple() -> None:
    """Questions are frozen and hashable: a caller's list mutated later changes nothing."""
    # given
    options = ["api", "db"]
    # when
    question = Choice("q", options)
    options.append("cache")
    # then
    assert question.options == ("api", "db")
    assert hash(question) == hash(Choice("q", ("api", "db")))


def test_given_a_subclassed_question_when_asking_then_it_is_answered_like_its_base(
    install: Install, sock_dir: Path
) -> None:
    """Never a raw traceback: a subclass of Noul is asked and validated as a Noul."""

    # given
    class Review(Noul):
        pass

    launcher = ThreadServiceLauncher(TypedFakeEngine([REAL_NOUL]))
    client = make_client(install, sock_dir, launcher)
    # when
    answers: list[NoulAnswer] = client.ask("x", [Review("fail?")])
    # then
    assert answers[0].decision is True
    client.close()
    launcher.stop()
