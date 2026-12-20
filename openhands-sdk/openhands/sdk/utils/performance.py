"""Process-local timing for the Agent Server performance dashboard."""

from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from enum import StrEnum
from threading import Lock
from time import monotonic_ns


class PerformancePhase(StrEnum):
    PROMPT = "prompt"
    MODEL = "model"
    TOOL = "tool"


@dataclass(frozen=True, slots=True)
class PhaseTiming:
    seconds: float
    completed: int
    active: int


@dataclass(frozen=True, slots=True)
class ModelStreamTiming:
    before_output_seconds: float
    after_output_seconds: float
    unclassified_seconds: float


@dataclass(frozen=True, slots=True)
class PerformanceSample:
    phases: dict[PerformancePhase, PhaseTiming]
    model_stream: ModelStreamTiming


@dataclass(slots=True)
class _Timing:
    elapsed_ns: int = 0
    started_ns: int = 0
    completed: int = 0
    active: int = 0

    def start(self, now: int) -> None:
        self.started_ns += now
        self.active += 1

    def finish(self, start: int, now: int) -> None:
        self.elapsed_ns += now - start
        self.started_ns -= start
        self.active -= 1
        self.completed += 1

    def total_ns(self, now: int) -> int:
        return self.elapsed_ns + now * self.active - self.started_ns


_MODEL_OUTPUT: ContextVar[Callable[[], None] | None] = ContextVar(
    "performance_model_output", default=None
)
_NS_PER_SECOND = 1_000_000_000


def record_model_output() -> None:
    if mark_output := _MODEL_OUTPUT.get():
        mark_output()


class PerformanceTimings:
    def __init__(self) -> None:
        self._lock = Lock()
        self._timings = {phase: _Timing() for phase in PerformancePhase}
        self._before_output = _Timing()
        self._after_output = _Timing()

    @contextmanager
    def measure(self, phase: PerformancePhase) -> Iterator[None]:
        timing = self._timings[phase]
        with self._lock:
            started = monotonic_ns()
            timing.start(started)
        try:
            yield
        finally:
            with self._lock:
                timing.finish(started, monotonic_ns())

    @contextmanager
    def model_stream_attempt(self, enabled: bool) -> Iterator[None]:
        if not enabled:
            yield
            return

        with self._lock:
            started = monotonic_ns()
            self._before_output.start(started)
        output_started: int | None = None

        def mark_output() -> None:
            nonlocal output_started
            if output_started is not None:
                return
            with self._lock:
                if output_started is None:
                    output_started = monotonic_ns()
                    self._before_output.finish(started, output_started)
                    self._after_output.start(output_started)

        token = _MODEL_OUTPUT.set(mark_output)
        try:
            yield
        finally:
            _MODEL_OUTPUT.reset(token)
            with self._lock:
                now = monotonic_ns()
                if output_started is None:
                    self._before_output.finish(started, now)
                else:
                    self._after_output.finish(output_started, now)

    @asynccontextmanager
    async def async_model_stream_attempt(self, enabled: bool) -> AsyncIterator[None]:
        with self.model_stream_attempt(enabled):
            yield

    def snapshot(self) -> PerformanceSample:
        with self._lock:
            now = monotonic_ns()
            model = self._timings[PerformancePhase.MODEL].total_ns(now)
            before = self._before_output.total_ns(now)
            after = self._after_output.total_ns(now)
            return PerformanceSample(
                phases={
                    phase: PhaseTiming(
                        seconds=timing.total_ns(now) / _NS_PER_SECOND,
                        completed=timing.completed,
                        active=timing.active,
                    )
                    for phase, timing in self._timings.items()
                },
                model_stream=ModelStreamTiming(
                    before / _NS_PER_SECOND,
                    after / _NS_PER_SECOND,
                    (model - before - after) / _NS_PER_SECOND,
                ),
            )


performance_timings = PerformanceTimings()
