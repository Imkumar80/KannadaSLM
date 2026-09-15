"""
Shared audio ring buffer.

Design intent (per project decisions):
  - A single writer (the microphone / audio source) appends raw PCM
    continuously.
  - Multiple independent readers (TEN-VAD, SraVaani) each track their
    own read cursor into the same underlying buffer, at their own
    pace, without consuming or removing each other's data. This is
    why a ring buffer is used instead of a queue: a queue implies
    single-consumer semantics.
  - The writer never blocks on a slow reader. If a reader falls behind
    by more than the buffer capacity, its cursor is advanced to the
    oldest still-available sample and it is told how many samples it
    dropped, so slow consumers degrade gracefully instead of
    corrupting the read.
  - Backpressure must favor the VAD reader: this class enforces no
    policy on that itself (both readers use the same interface), but
    the *workers* built on top of this buffer are responsible for
    never letting the encoder's pace throttle the VAD reader's thread.
    See vad_worker.py / encoder_worker.py.
"""

import threading
import numpy as np


class AudioRingBuffer:
    def __init__(self, capacity_samples: int, dtype=np.int16):
        self._capacity = capacity_samples
        self._buf = np.zeros(capacity_samples, dtype=dtype)
        self._write_pos = 0          # total samples ever written (monotonic)
        self._lock = threading.Lock()
        self._data_available = threading.Condition(self._lock)

    def capacity(self) -> int:
        return self._capacity

    def write(self, samples: np.ndarray) -> None:
        """Append new audio. Called from exactly one writer thread."""
        samples = np.asarray(samples, dtype=self._buf.dtype).ravel()
        n = samples.shape[0]
        if n == 0:
            return
        with self._data_available:
            start = self._write_pos % self._capacity
            end = start + n
            if end <= self._capacity:
                self._buf[start:end] = samples
            else:
                first_part = self._capacity - start
                self._buf[start:] = samples[:first_part]
                self._buf[: end - self._capacity] = samples[first_part:]
            self._write_pos += n
            self._data_available.notify_all()

    def new_cursor(self) -> int:
        """A fresh reader starts at 'now' — it only sees audio written from this point on."""
        with self._lock:
            return self._write_pos

    def write_position(self) -> int:
        """Current absolute write position. Lets a reader check its own lag
        (write_position() - cursor) without performing a read."""
        with self._lock:
            return self._write_pos

    def read(self, cursor: int, n: int, block: bool = True, timeout: float = None):
        """
        Read exactly n samples starting at absolute position `cursor`.

        Returns (samples, next_cursor, dropped_count). If the reader had
        fallen behind by more than the buffer capacity, dropped_count
        reports how many samples were skipped so it could catch up.
        Never blocks a different reader's call to read() or the writer's
        call to write() — only this call itself may wait on new data.
        """
        with self._data_available:
            oldest_available = max(0, self._write_pos - self._capacity)
            dropped = 0
            if cursor < oldest_available:
                dropped = oldest_available - cursor
                cursor = oldest_available

            end_cursor = cursor + n
            while self._write_pos < end_cursor:
                if not block:
                    return None, cursor, dropped
                if not self._data_available.wait(timeout=timeout):
                    return None, cursor, dropped

            start = cursor % self._capacity
            out = np.empty(n, dtype=self._buf.dtype)
            first_part = min(n, self._capacity - start)
            out[:first_part] = self._buf[start : start + first_part]
            if first_part < n:
                out[first_part:] = self._buf[: n - first_part]
            return out, end_cursor, dropped

    def read_available(self, cursor: int, max_n: int):
        """Non-blocking: read up to max_n samples that already exist, may return fewer (or zero)."""
        with self._lock:
            available = self._write_pos - cursor
            if available <= 0:
                return np.empty(0, dtype=self._buf.dtype), cursor, 0
            n = min(available, max_n)
        return self.read(cursor, n, block=False)
