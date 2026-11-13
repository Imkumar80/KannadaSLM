"""
Tier-1: understanding layer (SraVaani-0.5-live).

Design intent (per project decisions):
  - Reads LARGER windows off the same shared ring buffer that TEN-VAD
    reads tiny hops from — same buffer, independent cursor, never
    chained after the VAD.
  - Is GATED by TEN-VAD's speech/silence signal: it only spins up
    active encoding while Tier-0 has confirmed speech, so SraVaani
    isn't burning compute encoding silence. This is a genuine
    encoder-worker responsibility, not the ring buffer's — the buffer
    itself has no gating policy.
  - Is allowed to be slower than Tier-0. If it lags, that's acceptable;
    it must never be allowed to throttle the VAD thread. Nothing in
    this class touches vad_worker's thread or lock beyond reading the
    shared buffer, which never blocks a different reader.
  - Produces embeddings, not text. There is no ASR string step here or
    anywhere else in the pipeline — see project notes.

SraVaani-1.0 is now loaded for real (see SraVaani1Encoder below) from
a local model directory. MockSraVaaniEncoder is kept for pipeline
tests that don't need real inference (overflow stress tests, etc.).
"""

import abc
import importlib.util
import os
import sys
import threading
import time
import logging
import numpy as np

import config
from ring_buffer import AudioRingBuffer

logger = logging.getLogger("voice_stack.encoder")


class SraVaaniEncoder(abc.ABC):
    """Interface every real backend must implement."""

    @abc.abstractmethod
    def load(self) -> None:
        """Load weights / initialize the streaming encoder session."""

    @abc.abstractmethod
    def encode_window(self, audio_window: np.ndarray) -> np.ndarray:
        """
        audio_window: int16 mono PCM at config.SAMPLE_RATE, length
        config.SRAVAANI_WINDOW_SAMPLES.

        Returns: embedding array (shape depends on the checkpoint —
        confirm from the model card once you have real weights loaded;
        this is what feeds the adapter next).
        """

    def warmup(self) -> None:
        """
        Optional: run one dummy forward pass right after load(), before
        the serving loop starts taking real audio. On GPU this absorbs
        CUDA kernel compilation and cuDNN's one-time algorithm search —
        both real, one-time costs that otherwise land on whichever real
        utterance happens to be first, making it look far slower than
        every call after it. Default no-op; override if your backend
        benefits from it (SraVaani1Encoder does, see below).
        """
        pass


class SraVaani1Encoder(SraVaaniEncoder):
    """
    Real SraVaani-1.0 encoder backend. Loads the model from a local
    model directory (ARTPARK-IISc/SraVaani-1.0) and encodes audio
    windows into embeddings.
    """

    def __init__(self):
        self._model = None
        self._processor = None
        self._device = None
        self._loaded = False

    def load(self) -> None:
        """Load the local SraVaani-1.0 model package from the project models directory."""
        import torch

        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        if self._device == "cuda":
            # SraVaani's window size is fixed (config.SRAVAANI_WINDOW_SAMPLES),
            # so every call has the same input shape — this lets cuDNN pick
            # the fastest convolution algorithm for that exact shape after
            # its one-time benchmark, instead of using a safe generic default.
            torch.backends.cudnn.benchmark = True
        model_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "models", "SraVaani-1.0"))
        print(f"Loading local SraVaani-1.0 checkpoint from {model_dir} (device: {self._device})...")

        try:
            pkg_name = "sravaani_local_pkg"
            if pkg_name not in sys.modules:
                package = type(sys)(pkg_name)
                package.__path__ = [model_dir]
                sys.modules[pkg_name] = package

            for module_name in ["configuration_sravaani", "modeling_sravaani", "processing_sravaani"]:
                module_path = os.path.join(model_dir, f"{module_name}.py")
                full_name = f"{pkg_name}.{module_name}"
                if full_name not in sys.modules:
                    spec = importlib.util.spec_from_file_location(full_name, module_path)
                    module = importlib.util.module_from_spec(spec)
                    sys.modules[full_name] = module
                    spec.loader.exec_module(module)

            from sravaani_local_pkg.modeling_sravaani import SraVaaniTDTModel
            from sravaani_local_pkg.processing_sravaani import SraVaaniProcessor

            self._processor = SraVaaniProcessor.from_pretrained(model_dir)
            self._model = SraVaaniTDTModel.from_pretrained(model_dir)
            self._model = self._model.to(self._device)
            self._model.eval()
            self._loaded = True
            print("SraVaani-1.0 loaded successfully.")
        except Exception as e:
            raise RuntimeError(f"Failed to load local SraVaani-1.0: {e}")

    def warmup(self) -> None:
        """Run one throwaway forward pass at the real window size, so CUDA
        kernel compilation and cuDNN's algorithm search happen here, during
        startup, instead of during the first real speech segment a user
        produces. This is the single most likely explanation for a first
        GPU call measuring far slower than every call after it."""
        if not self._loaded:
            return
        dummy = np.zeros(config.SRAVAANI_WINDOW_SAMPLES, dtype=np.int16)
        try:
            self.encode_window(dummy)
        except Exception as e:  # noqa: BLE001
            print(f"SraVaani-1.0 warmup pass failed (non-fatal, continuing): {e}")

    def encode_window(self, audio_window: np.ndarray) -> np.ndarray:
        """
        Encode an audio window to get SraVaani embeddings.

        audio_window: int16 mono PCM at 16kHz, shape (SRAVAANI_WINDOW_SAMPLES,)
        Returns: embedding array (float32)
        """
        import torch

        if not self._loaded:
            raise RuntimeError("Call load() before encode_window().")

        # Convert int16 to float32 in [-1, 1] range
        audio_float = audio_window.astype(np.float32) / 32768.0

        # Prepare inputs using the processor
        inputs = self._processor(
            audio_float,
            sampling_rate=config.SAMPLE_RATE,
            return_tensors="pt",
        )

        # Move inputs to device
        inputs = {k: v.to(self._device) for k, v in inputs.items()}

        # Get model outputs using the local SraVaani-1.0 custom ASR model
        with torch.no_grad():
            outputs = self._model(**inputs)

        # The local model's forward() returns ModelOutput(last_hidden_state=enc, ...)
        if hasattr(outputs, "last_hidden_state"):
            embedding = outputs.last_hidden_state
        elif hasattr(outputs, "embeddings"):
            embedding = outputs.embeddings
        elif isinstance(outputs, (tuple, list)) and len(outputs) > 0:
            embedding = outputs[0]
        else:
            raise RuntimeError(f"Unsupported SraVaani-1.0 output type: {type(outputs)}")

        # Pool over time dimension to obtain a single fixed-length embedding
        if embedding.dim() == 3:
            embedding = embedding.mean(dim=1)
        if embedding.dim() > 2:
            embedding = embedding.reshape(embedding.shape[0], -1)

        return embedding[0].cpu().numpy().astype(np.float32)


class MockSraVaaniEncoder(SraVaaniEncoder):
    """
    Stand-in used for local pipeline testing only. Returns a
    deterministic fake embedding (mean/energy of the window) shaped
    like a plausible encoder output, so downstream code (the adapter,
    once it exists) can be developed against a stable interface before
    real weights are available.
    """

    def __init__(self, embedding_dim: int = 512):
        self.embedding_dim = embedding_dim
        self._loaded = False

    def load(self) -> None:
        time.sleep(0.05)  # pretend there's a real load cost
        self._loaded = True

    def encode_window(self, audio_window: np.ndarray) -> np.ndarray:
        if not self._loaded:
            raise RuntimeError("Call load() before encode_window().")
        energy = float(np.mean(np.abs(audio_window.astype(np.float32))))
        rng = np.random.default_rng(seed=int(energy) % (2**32))
        return rng.normal(loc=energy / 32768.0, scale=0.01, size=self.embedding_dim).astype(
            np.float32
        )


class EncoderWorker:
    def __init__(
        self,
        ring_buffer: AudioRingBuffer,
        encoder: SraVaaniEncoder,
        on_embedding=None,
        on_overflow=None,
    ):
        self._buf = ring_buffer
        self._encoder = encoder
        self._on_embedding = on_embedding or (lambda emb, t_ms: None)
        # Fired whenever the encoder was too far behind and had to skip
        # forward instead of processing stale backlog. Wire this to
        # logging, metrics, or a UI indicator in a real deployment —
        # frequent firing means your encoder can't keep up with live
        # speech and needs a faster backend (e.g. GPU) or a shorter window.
        self._on_overflow = on_overflow or (lambda lag_ms, skipped_samples: None)

        self._cursor = self._buf.new_cursor()
        self._gate_open = threading.Event()  # set() by VadWorker.on_gate_change(True)
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._run, name="SraVaani-Tier1", daemon=True)

        self.windows_encoded = 0
        self.last_latency_ms = 0.0
        self.windows_skipped = 0        # proactive catch-up skips (this class's own policy)
        self.samples_hard_dropped = 0   # reactive drops (buffer already overwrote them)
        self._last_overflow_log_time = 0.0
        self._overflow_log_interval_s = 1.0  # log at most once/sec, still counted every time
        self._latencies_ms = []  # every window's latency — "last_latency_ms" alone hides warm-up spikes and outliers

    def latency_stats(self) -> dict:
        """Real distribution, not just the last sample. A single 'last
        latency' number can be a one-off GPU warm-up spike or a lucky fast
        call — this is what you actually need to judge CPU-vs-GPU claims."""
        if not self._latencies_ms:
            return {"count": 0}
        arr = np.array(self._latencies_ms)
        return {
            "count": len(arr),
            "mean_ms": float(arr.mean()),
            "median_ms": float(np.median(arr)),
            "p95_ms": float(np.percentile(arr, 95)),
            "max_ms": float(arr.max()),
            "min_ms": float(arr.min()),
        }

    def _throttled_warning(self, msg, *args):
        """Rate-limits console output so a burst of overflow events (e.g. a
        sustained CPU-bound encoder during continuous speech) can't flood
        the terminal and stall other threads sharing the GIL/console —
        every event is still counted in stats, only the printing is capped."""
        now = time.perf_counter()
        if now - self._last_overflow_log_time >= self._overflow_log_interval_s:
            logger.warning(msg, *args)
            self._last_overflow_log_time = now

    def set_gate(self, is_open: bool):
        """Wire this to VadWorker(on_gate_change=...). Never call from Tier-0's own wait path."""
        if is_open:
            self._gate_open.set()
        else:
            self._gate_open.clear()

    def start(self):
        self._encoder.load()
        self._encoder.warmup()
        self._thread.start()

    def stop(self):
        self._stop_event.set()
        self._thread.join(timeout=2.0)

    def _run(self):
        window = config.SRAVAANI_WINDOW_SAMPLES
        while not self._stop_event.is_set():
            # Idle politely while the gate is closed instead of reading
            # (and discarding) audio nobody asked it to encode.
            if not self._gate_open.wait(timeout=0.2):
                continue

            # Proactive catch-up: if we're already sitting on more backlog
            # than our lag budget allows, jump forward to the freshest
            # window instead of grinding through stale audio and falling
            # further behind with every window we process. This is a
            # controlled, counted skip — distinct from the buffer's own
            # reactive overwrite handling below, which only kicks in once
            # data is already gone.
            current_write_pos = self._buf.write_position()
            lag_samples = current_write_pos - self._cursor
            if lag_samples > config.ENCODER_MAX_LAG_SAMPLES:
                skipped = lag_samples - window
                new_cursor = current_write_pos - window
                lag_ms = 1000 * lag_samples / config.SAMPLE_RATE
                self._throttled_warning(
                    "Encoder falling behind (%.0fms backlog) — skipping forward, "
                    "discarding %d stale samples. Consider a faster backend (GPU) "
                    "or a shorter SraVaani window.",
                    lag_ms,
                    skipped,
                )
                self.windows_skipped += 1
                self._on_overflow(lag_ms, skipped)
                self._cursor = new_cursor

            samples, self._cursor, dropped = self._buf.read(
                self._cursor, window, block=True, timeout=0.5
            )
            if samples is None:
                continue
            if dropped > 0:
                # The buffer itself had to overwrite data we hadn't read yet —
                # this is the hard-overwrite case the proactive skip above is
                # meant to prevent from ever being reached in practice.
                self.samples_hard_dropped += dropped
                self._throttled_warning(
                    "Ring buffer overwrote %d un-encoded samples before the "
                    "encoder could read them.", dropped
                )
                self._on_overflow(1000 * dropped / config.SAMPLE_RATE, dropped)

            t0 = time.perf_counter()
            embedding = self._encoder.encode_window(samples)
            latency_ms = (time.perf_counter() - t0) * 1000.0

            self.windows_encoded += 1
            self.last_latency_ms = latency_ms
            self._latencies_ms.append(latency_ms)
            if len(self._latencies_ms) > 2000:  # bounded — this runs indefinitely in production
                self._latencies_ms.pop(0)
            self._on_embedding(embedding, latency_ms)