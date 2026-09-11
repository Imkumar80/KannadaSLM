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

SraVaani-1.0 / SraVaani-0.5-live weights are hosted on Hugging Face
(ARTPARK/IISc) and are not reachable from this sandboxed environment,
so the real encoder cannot be loaded or run here. What follows is a
real, runnable interface plus a MockSraVaaniEncoder that returns
correctly-shaped dummy embeddings, so the surrounding pipeline
(threading, gating, buffering, latency behavior) can be built and
tested end-to-end now. Swap in the real backend by implementing
SraVaaniEncoder.load()/encode_window() against whatever loading API
the actual checkpoint you download documents (NeMo .nemo checkpoint
or a Hugging Face transformers checkpoint, depending on which release
you pull) — do not assume the exact class names below are final until
you've checked the model card yourself.
"""

import abc
import threading
import time
import numpy as np

import config
from ring_buffer import AudioRingBuffer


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


class SraVaani1Encoder(SraVaaniEncoder):
    """
    Real SraVaani-1.0 encoder backend. Loads the model from Hugging Face
    (ARTPARK-IISc/SraVaani-1.0) and encodes audio windows into embeddings.
    """

    def __init__(self):
        self._model = None
        self._processor = None
        self._device = None
        self._loaded = False

    def load(self) -> None:
        """Load SraVaani-1.0 model and processor from Hugging Face."""
        import torch
        from transformers import AutoProcessor, AutoModel

        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Loading SraVaani-1.0 from Hugging Face (device: {self._device})...")

        try:
            self._processor = AutoProcessor.from_pretrained("ARTPARK-IISc/SraVaani-1.0")
            self._model = AutoModel.from_pretrained("ARTPARK-IISc/SraVaani-1.0")
            self._model = self._model.to(self._device)
            self._model.eval()
            self._loaded = True
            print("SraVaani-1.0 loaded successfully.")
        except Exception as e:
            raise RuntimeError(f"Failed to load SraVaani-1.0: {e}")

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

        # Get embeddings
        with torch.no_grad():
            outputs = self._model(**inputs)

        # Extract embeddings (typically last_hidden_state or similar)
        # The exact key depends on SraVaani-1.0's model output;
        # adjust based on the actual model card
        if hasattr(outputs, "last_hidden_state"):
            embedding = outputs.last_hidden_state
        elif hasattr(outputs, "embeddings"):
            embedding = outputs.embeddings
        else:
            # Fallback: take the first output
            embedding = outputs[0]

        # Pool across time dimension to get a single embedding vector
        # Mean pooling is common; adjust if the model expects something else
        if embedding.dim() == 3:  # (batch, time, features)
            embedding = embedding.mean(dim=1)  # (batch, features)

        # Return as numpy float32, remove batch dimension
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
    def __init__(self, ring_buffer: AudioRingBuffer, encoder: SraVaaniEncoder, on_embedding=None):
        self._buf = ring_buffer
        self._encoder = encoder
        self._on_embedding = on_embedding or (lambda emb, t_ms: None)

        self._cursor = self._buf.new_cursor()
        self._gate_open = threading.Event()  # set() by VadWorker.on_gate_change(True)
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._run, name="SraVaani-Tier1", daemon=True)

        self.windows_encoded = 0
        self.last_latency_ms = 0.0

    def set_gate(self, is_open: bool):
        """Wire this to VadWorker(on_gate_change=...). Never call from Tier-0's own wait path."""
        if is_open:
            self._gate_open.set()
        else:
            self._gate_open.clear()

    def start(self):
        self._encoder.load()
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

            samples, self._cursor, dropped = self._buf.read(
                self._cursor, window, block=True, timeout=0.5
            )
            if samples is None:
                continue
            if not self._gate_open.is_set():
                # Speech ended while we were waiting for a full window;
                # still encode what we captured, VAD's offset debounce
                # already confirmed this was a real utterance.
                pass

            t0 = time.perf_counter()
            embedding = self._encoder.encode_window(samples)
            latency_ms = (time.perf_counter() - t0) * 1000.0

            self.windows_encoded += 1
            self.last_latency_ms = latency_ms
            self._on_embedding(embedding, latency_ms)
