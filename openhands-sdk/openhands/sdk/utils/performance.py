"""Process-local timing for the Agent Server performance dashboard."""

from collections.abc import Iterator
from contextlib import contextmanager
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


@dataclass(slots=True)
class _Timing:
    elapsed_ns: int = 0
    started_ns: int = 0
    completed: int = 0
    active: int = 0


class PerformanceTimings:
    def __init__(self) -> None:
        self._lock = Lock()
        self._timings = {phase: _Timing() for phase in PerformancePhase}

    @contextmanager
    def measure(self, phase: PerformancePhase) -> Iterator[None]:
        timing = self._timings[phase]
        with self._lock:
            started = monotonic_ns()
            timing.started_ns += started
            timing.active += 1
        try:
            yield
        finally:
            with self._lock:
                timing.elapsed_ns += monotonic_ns() - started
                timing.started_ns -= started
                timing.completed += 1
                timing.active -= 1

    def snapshot(self) -> dict[PerformancePhase, PhaseTiming]:
        with self._lock:
            now = monotonic_ns()
            return {
                phase: PhaseTiming(
                    seconds=(
                        timing.elapsed_ns + now * timing.active - timing.started_ns
                    )
                    / 1_000_000_000,
                    completed=timing.completed,
                    active=timing.active,
                )
                for phase, timing in self._timings.items()
            }


performance_timings = PerformanceTimings()
