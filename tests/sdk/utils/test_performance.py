import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from openhands.sdk.utils import performance
from openhands.sdk.utils.performance import (
    PerformancePhase,
    PerformanceTimings,
    PhaseTiming,
)


def test_parallel_work_counts_each_operation_and_clears_failed_work(monkeypatch):
    clock = 0
    monkeypatch.setattr(performance, "monotonic_ns", lambda: clock)
    timing = PerformanceTimings()
    started = threading.Barrier(3, timeout=5)
    finish = threading.Event()

    def work():
        with timing.measure(PerformancePhase.TOOL):
            started.wait()
            assert finish.wait(timeout=5)
            raise ValueError("tool failed")

    with ThreadPoolExecutor(max_workers=2) as executor:
        workers = [executor.submit(work) for _ in range(2)]
        try:
            started.wait()
            clock = 3_000_000_000
            with timing.measure(PerformancePhase.MODEL):
                clock = 5_000_000_000
                snapshot = timing.snapshot()
                assert snapshot[PerformancePhase.MODEL] == PhaseTiming(2, 0, 1)
                assert snapshot[PerformancePhase.TOOL] == PhaseTiming(10, 0, 2)
        finally:
            finish.set()
        for worker in workers:
            with pytest.raises(ValueError, match="tool failed"):
                worker.result(timeout=5)

    assert timing.snapshot()[PerformancePhase.TOOL] == PhaseTiming(10, 2, 0)
