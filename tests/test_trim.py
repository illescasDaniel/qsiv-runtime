"""GPU memory trim: large cached plans are dropped after a quiet period (no SDD scenario; see
docs/manual-gpu-check.md for the measurements behind it)."""

from __future__ import annotations

import time
from collections import OrderedDict
from collections.abc import Callable, Sequence
from pathlib import Path
from types import SimpleNamespace

from qsiv_runtime.service import TRIM_MIN_ROWS, native_engine
from tests.fakes.fake_service import FakeEngine
from tests.test_hardening import QSIV_RENDER, FakeQSIVService
from tests.test_service import RunningService, hello

SMALL = (64, 4, 32)
AT_LIMIT = (TRIM_MIN_ROWS - 4 * 32, 4, 32)  # exactly TRIM_MIN_ROWS rows: kept
LARGE = (32768, 4, 32)
LONG_QUESTIONS = (64, 8, 1024)  # a short state with long questions: 8,256 rows
REQUEST = {"request": {"state": "s", "questions": []}}


class PlannedService(FakeQSIVService):
    """`QSIVService` with its plan cache: (state rows, question slots, slot rows) -> plan."""

    def __init__(self, shapes: Sequence[object]) -> None:
        super().__init__()
        self.plans: OrderedDict[object, str] = OrderedDict((shape, "plan") for shape in shapes)


class Counter:
    def __init__(self) -> None:
        self.calls = 0

    def __call__(self) -> None:
        self.calls += 1


class TrimmingEngine(FakeEngine):
    def __init__(self, trim: Callable[[], object] | None = None) -> None:
        super().__init__()
        self.trims = 0
        self._trim = trim

    def trim(self) -> None:
        self.trims += 1
        if self._trim is not None:
            self._trim()


def wait_for(condition: Callable[[], bool], seconds: float = 5.0) -> bool:
    deadline = time.monotonic() + seconds
    while not condition() and time.monotonic() < deadline:
        time.sleep(0.02)
    return condition()


def test_given_large_and_small_plans_when_trimming_then_only_large_ones_go_and_the_cache_is_released() -> (  # noqa: E501
    None
):
    # given
    service = PlannedService([SMALL, LARGE, AT_LIMIT, LONG_QUESTIONS, "unknown"])
    release = Counter()
    engine = native_engine(service, SimpleNamespace(MAX_CONTEXT=12), QSIV_RENDER, release)
    # when
    dropped = engine.trim()
    # then
    assert dropped is True
    assert list(service.plans) == [SMALL, AT_LIMIT, "unknown"]
    assert release.calls == 1


def test_given_only_small_plans_when_trimming_then_they_stay_and_the_cache_is_still_released() -> (
    None
):
    """qsiv may already have evicted a large plan itself (over its memory budget); its memory is
    only reserved by PyTorch, so the cache is released even when nothing is dropped here."""
    # given
    service = PlannedService([SMALL, AT_LIMIT])
    release = Counter()
    engine = native_engine(service, SimpleNamespace(), QSIV_RENDER, release)
    # when
    dropped = engine.trim()
    # then
    assert dropped is False
    assert list(service.plans) == [SMALL, AT_LIMIT]
    assert release.calls == 1


def test_given_a_service_without_a_plan_cache_when_trimming_then_it_is_left_alone() -> None:
    """The reference runtime has no plans: trim is a no-op."""
    # given
    release = Counter()
    engine = native_engine(FakeQSIVService(), SimpleNamespace(), QSIV_RENDER, release)
    # when
    dropped = engine.trim()
    # then
    assert dropped is False
    assert release.calls == 0


def test_given_a_request_when_the_quiet_period_passes_then_trim_runs_once_per_period(
    sock_dir: Path,
) -> None:
    # given
    engine = TrimmingEngine()
    running = RunningService(sock_dir, engine, idle_seconds=30.0, trim_seconds=0.2)
    sock, stream = running.connect()
    running.exchange(stream, hello())
    running.exchange(stream, REQUEST)
    # when
    first = wait_for(lambda: engine.trims >= 1)
    time.sleep(0.5)  # still quiet: no second trim
    after_quiet = engine.trims
    running.exchange(stream, REQUEST)
    second = wait_for(lambda: engine.trims >= 2)
    # then
    assert first and after_quiet == 1
    assert second
    stream.close()
    sock.close()
    running.stop.set()
    running.thread.join(timeout=5)


def test_given_a_trim_that_fails_when_the_quiet_period_passes_then_the_service_keeps_answering(
    sock_dir: Path,
) -> None:
    # given
    def broken() -> None:
        raise RuntimeError("cuda broke")

    engine = TrimmingEngine(broken)
    running = RunningService(sock_dir, engine, idle_seconds=30.0, trim_seconds=0.1)
    sock, stream = running.connect()
    running.exchange(stream, hello())
    running.exchange(stream, REQUEST)
    # when
    tried = wait_for(lambda: engine.trims >= 1)
    reply = running.exchange(stream, REQUEST)
    # then
    assert tried
    assert running.thread.is_alive()
    assert reply == {"answers": [{"p_true": p} for p in FakeEngine().probabilities]}
    stream.close()
    sock.close()
    running.stop.set()
    running.thread.join(timeout=5)


def test_given_an_engine_without_trim_when_the_quiet_period_passes_then_the_service_runs_on(
    sock_dir: Path,
) -> None:
    # given
    engine = FakeEngine()
    running = RunningService(sock_dir, engine, idle_seconds=30.0, trim_seconds=0.05)
    sock, stream = running.connect()
    running.exchange(stream, hello())
    running.exchange(stream, REQUEST)
    # when
    time.sleep(0.3)
    reply = running.exchange(stream, REQUEST)
    # then
    assert running.thread.is_alive()
    assert "answers" in reply
    stream.close()
    sock.close()
    running.stop.set()
    running.thread.join(timeout=5)
