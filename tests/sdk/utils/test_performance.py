import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from openhands.sdk.utils import performance
from openhands.sdk.utils.performance import (
    ModelStreamTiming,
    PerformancePhase,
    PerformanceTimings,
    PhaseTiming,
    record_model_output,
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
                snapshot = timing.snapshot().phases
                assert snapshot[PerformancePhase.MODEL] == PhaseTiming(2, 0, 1)
                assert snapshot[PerformancePhase.TOOL] == PhaseTiming(10, 0, 2)
        finally:
            finish.set()
        for worker in workers:
            with pytest.raises(ValueError, match="tool failed"):
                worker.result(timeout=5)

    assert timing.snapshot().phases[PerformancePhase.TOOL] == PhaseTiming(10, 2, 0)


@pytest.mark.asyncio
async def test_concurrent_model_streams_count_wait_and_output_independently(
    monkeypatch,
):
    clock = 0
    monkeypatch.setattr(performance, "monotonic_ns", lambda: clock * 1_000_000_000)
    timing = PerformanceTimings()
    waiting = asyncio.Event()
    finish = asyncio.Event()

    async def waiting_stream():
        with timing.measure(PerformancePhase.MODEL):
            async with timing.async_model_stream_attempt(True):
                waiting.set()
                await finish.wait()

    second = asyncio.create_task(waiting_stream())
    await waiting.wait()
    with timing.measure(PerformancePhase.MODEL):
        with timing.model_stream_attempt(True):
            clock = 2
            assert timing.snapshot().model_stream == ModelStreamTiming(4, 0, 0)
            record_model_output()
            clock = 5
            record_model_output()
            assert timing.snapshot().model_stream == ModelStreamTiming(7, 3, 0)

        # Time between retry attempts still belongs to the original model call.
        clock = 6
        with timing.model_stream_attempt(True):
            clock = 8
            assert timing.snapshot().model_stream == ModelStreamTiming(12, 3, 1)

    second.cancel()
    with pytest.raises(asyncio.CancelledError):
        await second
    clock = 10
    assert timing.snapshot().model_stream == ModelStreamTiming(12, 3, 1)
    assert timing.snapshot().phases[PerformancePhase.MODEL] == PhaseTiming(16, 2, 0)
