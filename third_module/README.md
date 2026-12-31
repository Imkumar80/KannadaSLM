# Module 3: Independent Kannada Text-to-Speech (TTS)

Module 3 is an independent, production-grade Text-to-Speech (TTS) and speech scheduling subsystem for conversational Kannada. It is built around **frozen Model A** (`svara_kannada_lora`, an adaptation of Svara-TTS v1 on IndicVoices-R) and provides a decoupled, swappable architecture designed for real-time conversational assistants.

---

## 1. Architectural Overview

```
                                  +-----------------------------+
                                  |   Conversational System     |
                                  |   (Module 2 SLM - Future)   |
                                  +--------------+--------------+
                                                 |
                       SpeechRequest(REFLEX / BRIDGE / MAIN, StyleTag)
                                                 v
+-----------------------------------------------------------------------------------------+
|                               MODULE 3: KANNADA TTS SUBSYSTEM                           |
|                                                                                         |
|  +-----------------------------------------------------------------------------------+  |
|  |                                  SPEECH SCHEDULER                                 |  |
|  |                                                                                   |  |
|  |   Priority Queue:  REFLEX (1)  >  BRIDGE (2)  >  MAIN (3)                         |  |
|  |   Turn Preemption: Barge-In Interruption (immediate cancel & queue purge)          |  |
|  |   Speculative Management: discard_bridge() removes obsolete bridge predictions     |  |
|  +-----------------------------------------+-----------------------------------------+  |
|                                            |                                            |
|                  +-------------------------+-------------------------+                  |
|                  | (Reflex Backchannels)                             | (Neural Synthesis)|
|                  v                                                   v                  |
|  +-------------------------------+                 +---------------------------------+  |
|  |     RecordedAssetRegistry     |                 |       SentenceChunker &         |  |
|  | (Pre-recorded breaths/fillers |                 |    PunctuationPauseHandler      |  |
|  |  isolated from TTS training)  |                 | (Max 120 chars, pause insertion)|  |
|  +---------------+---------------+                 +----------------+----------------+  |
|                  |                                                  |                   |
|                  |                                                  v                   |
|                  |                                 +---------------------------------+  |
|                  |                                 |       TTSBackend Interface      |  |
|                  |                                 |                                 |  |
|                  |                                 | [MockTTSBackend] (CI / Test)    |  |
|                  |                                 | [SvaraTTSBackend] (Model A 3B)  |  |
|                  |                                 +----------------+----------------+  |
|                  |                                                  |                   |
|                  +-------------------------+------------------------+                   |
|                                            |                                            |
|                                            v                                            |
|                          +-----------------------------------+                          |
|                          |     Audio Streaming / Output      |                          |
|                          |    (24 kHz Mono PCM / Chunks)     |                          |
|                          +-----------------------------------+                          |
+-----------------------------------------------------------------------------------------+
```

---

## 2. Key Architectural Invariants & Boundaries

1. **Model A Frozen Weights:**
   - Adapter weights reside in `svara_kannada_lora/adapter_model.safetensors` (`SHA256: 4A81493E2716B5DDFAD23C31FA00845D5C9D1B21B378EF469229CA22F39B511C`).
   - No retraining or parameter mutation is permitted.
2. **Dataset Isolation:**
   - Pre-recorded conversational breaths and backchannels (`RecordedAssetRegistry`) are strictly managed at the playback scheduler level.
   - External audio files and the separate 150 `.wav` prosody dataset are **never mixed into TTS training data**.
3. **Decoupled Module Boundaries:**
   - Module 3 does **not** depend on or assume Module 2's internal API.
   - It exposes clean, self-contained abstractions (`SpeechRequest`, `SpeechPriority`, `StyleTag`, `TTSBackend`, `SpeechScheduler`) that will connect to Module 2 once it is available.
4. **Runaway Loop Mitigation:**
   - Front-end `SentenceChunker` segments Kannada text on punctuation (`.`, `।`, `?`, `!`, `,`, `;`) with conservative per-chunk generation bounds (`max_new_tokens_per_chunk = 700`), eliminating the runaway token repetition defect identified in the Stage 3 benchmark.

---

## 3. Core Components

### `StyleTag` (`tts/style.py`)
Encapsulates prosody, speaker, and emotional metadata.

```python
from tts.style import StyleTag

style = StyleTag(
    speaker="kn_female",    # 'kn_female' or 'kn_male'
    emotion="neutral",      # 'neutral', 'happy', 'sad', 'anger', 'fear', 'surprise'
    intensity=1.0,          # [0.0, 2.0]
    pace=1.0,               # [0.5, 2.0]
    dialect="standard",     # Optional metadata
    pitch_shift=0.0,        # Semitones [-12.0, 12.0]
)
```

#### Honest Model A Capability Matrix
| Control | Model A Status | Technical Rationale & Audited Behavior |
| :--- | :--- | :--- |
| **Speaker / Voice** | **Supported** | Female (~199 Hz mean $F_0$) vs Male (~138 Hz mean $F_0$) pitch and timbre contrast verified. |
| **Emotion** | **Unsupported / Unreliable** | Model A was trained on neutral conversational speech (`IndicVoices-R`). Audit revealed <3.5% $F_0$ variation across emotion tags. Model C emotion adapter introduced pauses without emotion and was rejected. |
| **Intensity** | **Unsupported** | Svara-TTS v1 causal LM has no token conditioning mechanism for expressiveness intensity. |
| **Pace** | **Unsupported Generatively** | Cannot alter token duration via prompt tokens; requires DSP time-stretching post-processing. |
| **Dialect** | **Unsupported** | No dialect-conditioning tokens exist in Svara-TTS v1; field is preserved for metadata only. |
| **Pitch Shift** | **DSP-Only** | Requires post-synthesis phase vocoder, not generative neural latent control. |

---

### `TTSBackend` (`tts/backend.py`)
Swappable speech generation backend supporting chunked streaming, whole-utterance synthesis, and cancellation:

- **`MockTTSBackend`**: Instant, deterministic synthetic tone generation with realistic sentence chunking and latency simulation. Perfect for CI/CD and unit testing.
- **`SvaraTTSBackend`**: Production backend loading frozen Model A + base Svara-TTS v1 + SNAC 24kHz decoder. Integrates `CancellationStoppingCriteria` to halt GPU generation immediately upon token cancellation.

```python
from tts.backend import SvaraTTSBackend, CancellationToken
from tts.config import TTSConfig

backend = SvaraTTSBackend(config=TTSConfig.default())
backend.load()

token = CancellationToken()
result = backend.synthesize("ನಮಸ್ಕಾರ! ನೀವು ಹೇಗಿದ್ದೀರಿ?", cancellation_token=token)
result.save("output.wav")
backend.unload()
```

---

### `SpeechScheduler` (`tts/scheduler.py`)
Thread-safe priority speech scheduler managing turn-taking dynamics:

- **Priority Hierarchy:** `REFLEX (1) > BRIDGE (2) > MAIN (3)`.
- **FIFO Stability:** Requests with the same priority maintain strict FIFO sequencing.
- **Barge-In Interruption:** When the user interrupts (`scheduler.barge_in()`), the currently synthesizing request is halted via its `CancellationToken`, all queued pending items are purged, and the audio output queue is flushed.
- **Speculative Bridge Discarding:** Speculative filler phrases (e.g. *"ಒಂದು ನಿಮಿಷ ನೋಡ್ತೀನಿ..."*) scheduled with `priority=BRIDGE` and `is_speculative=True` can be discarded via `scheduler.discard_bridge()` if LLM reasoning completes early, preventing unwanted speech from playing.

```python
from tts.scheduler import SpeechScheduler, SpeechRequest, SpeechPriority
from tts.backend import MockTTSBackend

scheduler = SpeechScheduler(backend=MockTTSBackend())
scheduler.start()

# 1. Speculative Bridge
bridge_id = scheduler.schedule(
    SpeechRequest(
        priority=SpeechPriority.BRIDGE,
        text="ಒಂದು ಕ್ಷಣ...",
        is_speculative=True,
    )
)

# 2. Main Response Arrives Early -> Discard Bridge!
scheduler.discard_bridge(bridge_id)

scheduler.schedule(
    SpeechRequest(
        priority=SpeechPriority.MAIN,
        text="ಖಚಿತ ಉತ್ತರ ಇಲ್ಲಿದೆ.",
    )
)

# Stream synthesized chunks
for scheduled_chunk in scheduler.stream_audio():
    print(f"Playing chunk for request {scheduled_chunk.request_id}...")
```

---

### `SentenceChunker` & `PunctuationPauseHandler` (`tts/audio_handler.py`)
- Recognizes Kannada and Indic punctuation: `.`, `।`, `?`, `!`, `,`, `;`, newline.
- Splits text into natural breath units between `min_chunk_chars` (4) and `max_chunk_chars` (120).
- Inserts tuned pause silence buffers:
  - Comma (`,`): 150 ms
  - Semicolon/Colon (`;`, `:`): 200 ms
  - Period/Danda (`.`, `।`): 350 ms
  - Question mark (`?`): 400 ms
  - Exclamation mark (`!`): 400 ms
  - Paragraph/Newline: 500 ms

---

### `RecordedAssetRegistry` (`tts/audio_handler.py`)
Manages pre-recorded conversational backchannels and breaths:
- Registers in-memory or on-disk WAV audio.
- Integrates seamlessly into `SpeechScheduler` under `REFLEX` priority, delivering instant audio playback without neural inference latency.
- Completely isolated from TTS training datasets.

---

## 4. Setup and Installation

### Prerequisites
- Python 3.10 or 3.11
- PyTorch with CUDA support (for GPU inference)
- Pretrained base model (`model/svara-tts-v1`)
- Frozen LoRA checkpoint (`svara_kannada_lora/`)

### Quick Setup
```bash
# In third_module directory
cd third_module

# Ensure dependencies are available in virtualenv
pip install torch transformers peft snac soundfile librosa pytest
```

---

## 5. Command-Line Usage (CLI)

### Synthetic / Mock Synthesis (Instant, No GPU Required)
```bash
python -m tts.cli --backend mock --text "ನಮಸ್ಕಾರ! ಇದು ಪರೀಕ್ಷಾರ್ಥ ಧ್ವನಿ." --output tts_output/mock.wav
```

### Real Model A GPU Synthesis
```bash
python -m tts.cli --backend svara --device cuda --speaker kn_female --text "ನಮಸ್ಕಾರ! ಕನ್ನಡ ಧ್ವನಿ ಸಂಯೋಜನೆ ಯಶಸ್ವಿಯಾಗಿ ಕಾರ್ಯನಿರ್ವಹಿಸುತ್ತಿದೆ." --output tts_output/real_female.wav
```

### Male Speaker Synthesis
```bash
python -m tts.cli --backend svara --device cuda --speaker kn_male --text "ನಾನು ದಿನಾ ಕಾಲೇಜಿಗೆ ಹೋಗ್ತೀನಿ." --output tts_output/real_male.wav
```

---

## 6. Running the Test Suite

All unit tests and the Model A smoke test can be executed via `pytest` or `unittest`:

```bash
# Run all unit tests (fast mock and scheduler tests)
pytest tests/ -v -k "not test_02_real_inference_smoke"

# Run the complete test suite including real Model A GPU inference
pytest tests/ -v

# Run tests using Python standard library unittest
python -m unittest discover tests/
```

### Verification Matrix
- `tests/test_style.py`: 5/5 PASSED (defaults, validation, capability reporting, serialization).
- `tests/test_audio_handler.py`: 7/7 PASSED (Kannada punctuation chunking, danda support, pause buffers, asset registry).
- `tests/test_backend.py`: 9/9 PASSED (Mock lifecycle, streaming, cancellation tokens, simulated errors, WAV persistence).
- `tests/test_scheduler.py`: 6/6 PASSED (REFLEX > BRIDGE > MAIN priority, FIFO ordering, barge-in queue purge, bridge discard, background concurrency).
- `tests/test_svara_smoke.py`: 2/2 PASSED (Model A SHA-256 bit-level integrity, end-to-end neural synthesis, audio validity).

---

## 7. Future Integration Design (Module 2)

When Module 2 (SLM Reasoning Engine) becomes available, integration can be achieved cleanly through the `SpeechScheduler`:
1. When user speech starts: Module 2 emits a barge-in signal (`scheduler.barge_in()`).
2. While generating reasoning tokens: Module 2 can optionally schedule a speculative bridge (`priority=BRIDGE, is_speculative=True`).
3. If reasoning finishes before the bridge finishes: Module 2 invokes `scheduler.discard_bridge()`.
4. As conversational sentences are completed: Module 2 streams sentence strings into `scheduler.schedule(SpeechRequest(priority=MAIN, text=sentence, style=style))`.

---

## 8. Technical & Research Dossier

For complete scientific provenance, dataset audits, training curves, hyperparameter search grids (C01–C12), the 72-sample controlled benchmark, the pause-exploitation paradox analysis, legal licensing assessments, and proposed Hugging Face release structures, refer to:

👉 **[`MODULE_3_TECHNICAL_AND_RESEARCH_DOSSIER.md`](MODULE_3_TECHNICAL_AND_RESEARCH_DOSSIER.md)**

