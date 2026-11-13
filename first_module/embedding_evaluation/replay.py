"""Deterministic WAV replay through independent evaluation consumers."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from .audio_buffer import AudioChunk, IndependentAudioBuffer
from .model import TARGET_SAMPLE_RATE, read_audio


class RecordedAudioReplay:
    def __init__(
        self,
        sample_rate: int = TARGET_SAMPLE_RATE,
        chunk_samples: int = 1024,
        queue_capacity: int = 256,
        overflow_policy: str = "drop_oldest",
    ):
        if chunk_samples <= 0:
            raise ValueError("chunk_samples must be positive.")
        self.sample_rate = sample_rate
        self.chunk_samples = chunk_samples
        self.buffer = IndependentAudioBuffer(
            sample_rate,
            queue_capacity=queue_capacity,
            overflow_policy=overflow_policy,
        )

    def run(
        self,
        audio_path: Path,
        consumers: dict[str, Callable[[AudioChunk], None]],
        paced: bool = True,
    ) -> dict[str, Any]:
        if not consumers:
            raise ValueError("At least one independent consumer is required.")
        cursors = {
            name: self.buffer.register_consumer(name) for name in consumers
        }
        source = read_audio(audio_path, self.sample_rate)
        pcm16 = np.rint(np.clip(source, -1.0, 1.0) * 32767).astype(np.int16)
        producer_done = threading.Event()
        failures: list[tuple[str, BaseException]] = []
        failure_lock = threading.Lock()
        worker_reports: dict[str, dict[str, Any]] = {}

        def consume(name: str, callback: Callable[[AudioChunk], None]) -> None:
            latencies_ms = []
            observed = []
            try:
                cursor = cursors[name]
                while True:
                    chunk = cursor.read(timeout=0.05)
                    if chunk is None:
                        if producer_done.is_set() and cursor.metrics()["queue_depth"] == 0:
                            break
                        continue
                    started = time.perf_counter()
                    callback(chunk)
                    latencies_ms.append((time.perf_counter() - started) * 1000.0)
                    observed.append((chunk.sequence, chunk.start_time, chunk.end_time))
            except Exception as exc:
                with failure_lock:
                    failures.append((name, exc))
                producer_done.set()
            metrics = cursors[name].metrics()
            metrics["callback_count"] = len(latencies_ms)
            metrics["callback_latency_ms"] = self._distribution(latencies_ms)
            metrics["first_sequence"] = observed[0][0] if observed else None
            metrics["last_sequence"] = observed[-1][0] if observed else None
            metrics["timestamp_alignment_error_count"] = sum(
                1
                for previous, current in zip(observed, observed[1:])
                if previous[0] + 1 == current[0]
                and not np.isclose(previous[2], current[1], atol=1e-6)
            )
            worker_reports[name] = metrics

        workers = [
            threading.Thread(
                target=consume,
                args=(name, callback),
                name=f"EvaluationConsumer-{name}",
                daemon=True,
            )
            for name, callback in consumers.items()
        ]
        for worker in workers:
            worker.start()

        producer_latencies = []
        produced_chunks = 0
        start_time = time.monotonic()
        producer_started = time.perf_counter()
        try:
            for offset in range(0, len(pcm16), self.chunk_samples):
                samples = pcm16[offset : offset + self.chunk_samples]
                capture_start = time.perf_counter()
                self.buffer.publish(
                    samples,
                    start_time=start_time + offset / self.sample_rate,
                )
                producer_latencies.append(
                    (time.perf_counter() - capture_start) * 1000.0
                )
                produced_chunks += 1
                if paced:
                    time.sleep(len(samples) / self.sample_rate)
                with failure_lock:
                    if failures:
                        break
        finally:
            producer_done.set()
            for worker in workers:
                worker.join()
        if failures:
            name, error = failures[0]
            raise RuntimeError(f"Replay consumer {name!r} failed: {error}") from error
        return {
            "audio_path": str(audio_path.resolve()),
            "sample_rate": self.sample_rate,
            "sample_count": len(pcm16),
            "duration_seconds": len(pcm16) / self.sample_rate,
            "chunks_produced": produced_chunks,
            "paced_replay": paced,
            "producer_wall_time_seconds": time.perf_counter() - producer_started,
            "producer_publish_latency_ms": self._distribution(producer_latencies),
            "consumers": worker_reports,
            "buffer": self.buffer.metrics(),
        }

    @staticmethod
    def _distribution(values: list[float]) -> dict[str, float | int | None]:
        if not values:
            return {
                "count": 0,
                "mean": None,
                "median": None,
                "p95": None,
                "max": None,
            }
        arr = np.asarray(values, dtype=np.float64)
        return {
            "count": len(values),
            "mean": float(arr.mean()),
            "median": float(np.median(arr)),
            "p95": float(np.percentile(arr, 95)),
            "max": float(arr.max()),
        }
