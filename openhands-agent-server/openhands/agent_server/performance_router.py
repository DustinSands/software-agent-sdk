"""Live OpenHands timings and configured NInfer-all inference metrics."""

import asyncio
from collections.abc import Iterable
from dataclasses import dataclass
from math import isfinite
from typing import Annotated

import httpx
import psutil
from fastapi import APIRouter, Depends, Response
from prometheus_client.parser import text_string_to_metric_families
from pydantic import BaseModel

from openhands.agent_server.config import Config, NInferMetricsSource
from openhands.agent_server.dependencies import get_config
from openhands.sdk.utils.performance import PerformancePhase, performance_timings


performance_router = APIRouter(tags=["Performance"])
_MAX_METRICS_BYTES = 1024 * 1024
_SCRAPE_TIMEOUT = 2.0

Series = dict[frozenset[tuple[str, str]], float]


class PerformanceTiming(BaseModel):
    phase: PerformancePhase
    seconds: float
    completed: int
    active: int


class ModelStreamBreakdown(BaseModel):
    before_output_seconds: float
    after_output_seconds: float
    unclassified_seconds: float


class GPUDeviceMemory(BaseModel):
    device: str
    used_bytes: int
    total_bytes: int | None


class InferenceMetrics(BaseModel):
    prefill_tokens_per_second: float | None
    decode_tokens_per_second: float | None
    running_requests: int | None
    queued_requests: int | None
    prefill_seconds: float | None = None
    decode_seconds: float | None = None


class InferenceWorkerMetrics(BaseModel):
    name: str
    metrics: InferenceMetrics | None
    gpu_memory: list[GPUDeviceMemory]


class PerformanceSnapshot(BaseModel):
    timings: list[PerformanceTiming]
    agent_server_rss_bytes: int | None
    inference: InferenceMetrics
    workers: list[InferenceWorkerMetrics]
    model_stream: ModelStreamBreakdown | None = None


@dataclass(slots=True)
class _InferenceCounters:
    prefill_tokens: float = 0
    prefill_seconds: float | None = None
    decode_tokens: float = 0
    decode_seconds: float | None = None
    running: int | None = None
    queued: int | None = None

    def metrics(self) -> InferenceMetrics:
        return InferenceMetrics(
            prefill_tokens_per_second=_rate(self.prefill_tokens, self.prefill_seconds),
            decode_tokens_per_second=_rate(self.decode_tokens, self.decode_seconds),
            running_requests=self.running,
            queued_requests=self.queued,
            prefill_seconds=self.prefill_seconds,
            decode_seconds=self.decode_seconds,
        )


def _rate(tokens: float, seconds: float | None) -> float | None:
    if seconds is None or seconds <= 0:
        return None
    rate = tokens / seconds
    return rate if isfinite(rate) else None


def _phase_counters(tokens: Series, seconds: Series) -> tuple[float, float | None]:
    labels = tokens.keys() & seconds.keys()
    return (
        sum(tokens[key] for key in labels if seconds[key] > 0),
        _sum_known(seconds[key] for key in labels),
    )


def _sum_requests(values: Series) -> int | None:
    return sum(int(value) for value in values.values()) if values else None


def _parse_metrics(body: str) -> tuple[_InferenceCounters, list[GPUDeviceMemory]]:
    series: dict[str, Series] = {}
    for family in text_string_to_metric_families(body):
        for sample in family.samples:
            if isfinite(sample.value) and sample.value >= 0:
                series.setdefault(sample.name, {})[frozenset(sample.labels.items())] = (
                    sample.value
                )

    if not any(name.startswith("ninfer:") for name in series):
        raise ValueError("NInfer metrics are missing")

    prefill = _phase_counters(
        series.get("llamacpp:prompt_tokens_total", {}),
        series.get("llamacpp:prompt_seconds_total", {}),
    )
    decode = _phase_counters(
        series.get("llamacpp:tokens_predicted_total", {}),
        series.get("llamacpp:tokens_predicted_seconds_total", {}),
    )
    memory_total = series.get("ninfer:gpu_memory_total_bytes", {})
    gpu_memory = [
        GPUDeviceMemory(
            device=dict(labels)["device"],
            used_bytes=int(used),
            total_bytes=int(memory_total[labels]) if labels in memory_total else None,
        )
        for labels, used in series.get("ninfer:gpu_memory_used_bytes", {}).items()
        if "device" in dict(labels)
    ]
    return (
        _InferenceCounters(
            prefill_tokens=prefill[0],
            prefill_seconds=prefill[1],
            decode_tokens=decode[0],
            decode_seconds=decode[1],
            running=_sum_requests(series.get("llamacpp:requests_processing", {})),
            queued=_sum_requests(series.get("llamacpp:requests_deferred", {})),
        ),
        gpu_memory,
    )


async def _read_worker(
    client: httpx.AsyncClient, source: NInferMetricsSource
) -> tuple[InferenceWorkerMetrics, _InferenceCounters | None]:
    headers = (
        {"Authorization": f"Bearer {source.api_key.get_secret_value()}"}
        if source.api_key is not None
        else {}
    )
    try:
        async with asyncio.timeout(_SCRAPE_TIMEOUT):
            async with client.stream("GET", source.url, headers=headers) as response:
                response.raise_for_status()
                body = bytearray()
                async for chunk in response.aiter_bytes(chunk_size=64 * 1024):
                    body.extend(chunk)
                    if len(body) > _MAX_METRICS_BYTES:
                        raise ValueError("Metrics response exceeds the size limit")
        counters, devices = _parse_metrics(body.decode())
    except (httpx.HTTPError, TimeoutError, ValueError):
        return InferenceWorkerMetrics(
            name=source.name, metrics=None, gpu_memory=[]
        ), None
    return (
        InferenceWorkerMetrics(
            name=source.name, metrics=counters.metrics(), gpu_memory=devices
        ),
        counters,
    )


def _sum_known[T: (int, float)](values: Iterable[T | None]) -> T | None:
    known = [value for value in values if value is not None]
    return sum(known[1:], start=known[0]) if known else None


@performance_router.get("/performance")
async def get_performance_snapshot(
    response: Response, config: Annotated[Config, Depends(get_config)]
) -> PerformanceSnapshot:
    """Report process-local timings and live metrics from configured NInfer workers."""
    response.headers["Cache-Control"] = "no-store"
    async with httpx.AsyncClient(trust_env=False) as client:
        results = await asyncio.gather(
            *(_read_worker(client, source) for source in config.ninfer_metrics_sources)
        )
    counters = [sample for _, sample in results if sample is not None]
    aggregate = _InferenceCounters(
        prefill_tokens=sum(sample.prefill_tokens for sample in counters),
        prefill_seconds=_sum_known(sample.prefill_seconds for sample in counters),
        decode_tokens=sum(sample.decode_tokens for sample in counters),
        decode_seconds=_sum_known(sample.decode_seconds for sample in counters),
        running=_sum_known(sample.running for sample in counters),
        queued=_sum_known(sample.queued for sample in counters),
    )
    try:
        rss = psutil.Process().memory_info().rss
    except psutil.Error:
        rss = None
    sample = performance_timings.snapshot()
    return PerformanceSnapshot(
        timings=[
            PerformanceTiming(
                phase=phase,
                seconds=timing.seconds,
                completed=timing.completed,
                active=timing.active,
            )
            for phase, timing in sample.phases.items()
        ],
        agent_server_rss_bytes=rss,
        inference=aggregate.metrics(),
        workers=[worker for worker, _ in results],
        model_stream=ModelStreamBreakdown(
            before_output_seconds=sample.model_stream.before_output_seconds,
            after_output_seconds=sample.model_stream.after_output_seconds,
            unclassified_seconds=sample.model_stream.unclassified_seconds,
        ),
    )
