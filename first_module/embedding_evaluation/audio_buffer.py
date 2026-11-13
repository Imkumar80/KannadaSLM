"""Bounded fan-out audio timeline with independent consumer cursors."""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

OverflowPolicy = Literal["drop_oldest", "drop_newest", "raise"]


@dataclass(frozen=True)
class AudioChunk:
    sequence: int
    start_time: float
    end_time: float
    sample_rate: int
    sample_count: int
    samples: np.ndarray = field(compare=False, repr=False)


@dataclass(frozen=True)
class SequenceGap:
    first_sequence: int
    last_sequence: int
    reason: str
    recorded_at: float


@dataclass
class _ConsumerState:
    queue: queue.Queue[AudioChunk]
    processed_chunks: int = 0
    processed_samples: int = 0
    last_sequence: int | None = None
    gaps: list[SequenceGap] = field(default_factory=list)


class ConsumerCursor:
    def __init__(self, owner: "IndependentAudioBuffer", name: str):
        self._owner = owner
        self.name = name

    def read(self, timeout: float | None = None) -> AudioChunk | None:
        return self._owner._read(self.name, timeout)

    def metrics(self) -> dict:
        return self._owner.consumer_metrics(self.name)


class IndependentAudioBuffer:
    """Fan out immutable audio chunks; a consumer never advances another's cursor.

    Each consumer has a bounded queue. Overflow is handled independently and
    is always visible in that consumer's gap records and counters. The producer
    never waits for a consumer under the default ``drop_oldest`` policy.
    """

    def __init__(
        self,
        sample_rate: int,
        queue_capacity: int = 256,
        overflow_policy: OverflowPolicy = "drop_oldest",
    ):
        if sample_rate <= 0 or queue_capacity <= 0:
            raise ValueError("Sample rate and queue capacity must be positive.")
        if overflow_policy not in ("drop_oldest", "drop_newest", "raise"):
            raise ValueError(f"Unknown overflow policy: {overflow_policy}")
        self.sample_rate = sample_rate
        self.queue_capacity = queue_capacity
        self.overflow_policy = overflow_policy
        self._lock = threading.RLock()
        self._consumers: dict[str, _ConsumerState] = {}
        self._sequence = 0
        self._published_samples = 0
        self._latest_sequence: int | None = None
        self._latest_end_time: float | None = None

    def register_consumer(self, name: str) -> ConsumerCursor:
        if not name or not name.strip():
            raise ValueError("Consumer name cannot be empty.")
        with self._lock:
            if name in self._consumers:
                raise ValueError(f"Consumer already registered: {name}")
            self._consumers[name] = _ConsumerState(
                queue=queue.Queue(maxsize=self.queue_capacity)
            )
        return ConsumerCursor(self, name)

    def publish(
        self,
        samples: np.ndarray,
        start_time: float | None = None,
    ) -> AudioChunk:
        audio = np.asarray(samples)
        if audio.ndim != 1 or audio.size == 0:
            raise ValueError("Audio chunks must be non-empty mono arrays.")
        if not np.issubdtype(audio.dtype, np.number) or not np.isfinite(audio).all():
            raise ValueError("Audio chunks must contain finite numeric samples.")
        audio = np.ascontiguousarray(audio).copy()
        audio.setflags(write=False)

        with self._lock:
            start = time.monotonic() if start_time is None else float(start_time)
            if self._latest_end_time is not None and not np.isclose(
                start, self._latest_end_time, atol=1e-6
            ):
                raise ValueError("Audio chunks must be contiguous in sample time.")
            if self._latest_end_time is not None:
                start = self._latest_end_time
            sequence = self._sequence
            end = start + audio.size / self.sample_rate
            chunk = AudioChunk(
                sequence=sequence,
                start_time=start,
                end_time=end,
                sample_rate=self.sample_rate,
                sample_count=audio.size,
                samples=audio,
            )
            if self.overflow_policy == "raise" and any(
                state.queue.full() for state in self._consumers.values()
            ):
                full_consumers = [
                    name
                    for name, state in self._consumers.items()
                    if state.queue.full()
                ]
                raise BufferError(
                    "Audio publication aborted because consumer queues are full: "
                    f"{full_consumers}"
                )
            for name, state in self._consumers.items():
                self._enqueue_for_consumer(name, state, chunk)
            self._sequence += 1
            self._published_samples += audio.size
            self._latest_sequence = sequence
            self._latest_end_time = end
        return chunk

    def _enqueue_for_consumer(
        self, name: str, state: _ConsumerState, chunk: AudioChunk
    ) -> None:
        try:
            state.queue.put_nowait(chunk)
            return
        except queue.Full:
            if self.overflow_policy == "raise":
                raise BufferError(
                    f"Consumer {name!r} queue is full at sequence {chunk.sequence}."
                )
            if self.overflow_policy == "drop_newest":
                self._record_gap(state, chunk.sequence, "producer_overflow_newest")
                return

        try:
            dropped = state.queue.get_nowait()
        except queue.Empty:
            state.queue.put_nowait(chunk)
            return
        self._record_gap(state, dropped.sequence, "producer_overflow_oldest")
        state.queue.put_nowait(chunk)

    @staticmethod
    def _record_gap(state: _ConsumerState, sequence: int, reason: str) -> None:
        now = time.monotonic()
        if (
            state.gaps
            and state.gaps[-1].reason == reason
            and state.gaps[-1].last_sequence + 1 == sequence
        ):
            previous = state.gaps[-1]
            state.gaps[-1] = SequenceGap(
                previous.first_sequence, sequence, reason, now
            )
        else:
            state.gaps.append(SequenceGap(sequence, sequence, reason, now))

    def _read(self, name: str, timeout: float | None) -> AudioChunk | None:
        with self._lock:
            try:
                state = self._consumers[name]
            except KeyError as exc:
                raise KeyError(f"Unknown audio consumer: {name}") from exc
        try:
            chunk = state.queue.get(
                block=timeout is None or timeout > 0,
                timeout=timeout if timeout is not None and timeout > 0 else None,
            )
        except queue.Empty:
            return None
        with self._lock:
            state.last_sequence = chunk.sequence
            state.processed_chunks += 1
            state.processed_samples += chunk.sample_count
        return chunk

    def consumer_metrics(self, name: str) -> dict:
        with self._lock:
            try:
                state = self._consumers[name]
            except KeyError as exc:
                raise KeyError(f"Unknown audio consumer: {name}") from exc
            queue_depth = state.queue.qsize()
            with state.queue.mutex:
                next_sequence = state.queue.queue[0].sequence if queue_depth else None
                queued_samples = sum(
                    item.sample_count for item in state.queue.queue
                )
            lag_chunks = (
                max(0, self._latest_sequence - next_sequence + 1)
                if next_sequence is not None and self._latest_sequence is not None
                else 0
            )
            return {
                "consumer": name,
                "queue_depth": queue_depth,
                "queue_capacity": self.queue_capacity,
                "queued_audio_seconds": (
                    queued_samples / self.sample_rate
                ),
                "lag_chunks": lag_chunks,
                "processed_chunks": state.processed_chunks,
                "processed_samples": state.processed_samples,
                "audio_coverage_percent": (
                    100.0 * state.processed_samples / self._published_samples
                    if self._published_samples
                    else 0.0
                ),
                "gap_count": sum(
                    gap.last_sequence - gap.first_sequence + 1
                    for gap in state.gaps
                ),
                "gaps": [
                    {
                        "first_sequence": gap.first_sequence,
                        "last_sequence": gap.last_sequence,
                        "reason": gap.reason,
                    }
                    for gap in state.gaps
                ],
            }

    def metrics(self) -> dict:
        with self._lock:
            consumers = list(self._consumers)
            return {
                "sample_rate": self.sample_rate,
                "published_chunks": self._sequence,
                "published_samples": self._published_samples,
                "buffered_seconds_per_consumer_capacity": (
                    self.queue_capacity / self.sample_rate
                ),
                "consumers": {
                    name: self.consumer_metrics(name) for name in consumers
                },
            }
