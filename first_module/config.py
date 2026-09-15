"""
Central configuration for Gated Duplex Voice Stack v2 — Module 1
(parallel input capture: TEN-VAD reflex tier + SraVaani-1.0 encoder tier).

Every latency-sensitive constant lives here so the two consumer tiers
stay in sync with the shared ring buffer without hunting through files.
"""

# --- Audio format ---------------------------------------------------------
SAMPLE_RATE = 16_000          # Hz. Matches both TEN-VAD and SraVaani's expected input rate.
SAMPLE_DTYPE = "int16"        # PCM16, mono.

# --- Tier-0: TEN-VAD (reflex path) ----------------------------------------
# hop_size is in *samples*. TEN-VAD supports 160 (10ms) or 256 (16ms) at 16kHz.
# 256 is TEN-VAD's benchmarked default and what we validated our numbers against.
VAD_HOP_SIZE = 256
VAD_HOP_MS = 1000 * VAD_HOP_SIZE / SAMPLE_RATE   # 16.0ms
VAD_THRESHOLD = 0.5

# Consecutive speech hops required before we call it a confirmed speech
# onset (debounces single-frame flickers without adding real latency,
# since this is just a counter on top of the already-fast per-hop flag).
VAD_ONSET_HOPS = 2      # ~32ms to confirm speech has started
VAD_OFFSET_HOPS = 12    # ~192ms of silence to confirm speech has ended (turn-end)

# --- Tier-1: SraVaani-0.5-live (understanding path) ------------------------
# Lookahead options in ms, per SraVaani-0.5-live's documented streaming modes.
# Still PENDING per project notes: benchmark WER at each setting on real
# Kannada audio before locking one in. 480ms is used as the working default
# below purely as a reasonable middle ground until that benchmark is done.
SRAVAANI_LOOKAHEAD_MS = 480
SRAVAANI_WINDOW_SAMPLES = int(SAMPLE_RATE * SRAVAANI_LOOKAHEAD_MS / 1000)

# If the encoder falls this far behind the live write position (in ms of
# un-encoded backlog), it proactively jumps forward to the freshest
# available window instead of grinding through increasingly stale audio.
# This trades "hearing everything" for "never falling further and further
# behind" — the right trade for a live assistant, where stale
# understanding is worse than a dropped fragment. Set relative to the
# window size so it scales sensibly if lookahead changes.
ENCODER_MAX_LAG_MS = 2 * SRAVAANI_LOOKAHEAD_MS
ENCODER_MAX_LAG_SAMPLES = int(SAMPLE_RATE * ENCODER_MAX_LAG_MS / 1000)

# --- Shared ring buffer -----------------------------------------------------
# Must comfortably hold the largest consumer's window (SraVaani's lookahead)
# plus margin, even though TEN-VAD only ever looks at a tiny slice of it.
RING_BUFFER_SECONDS = 2.0
RING_BUFFER_SAMPLES = int(SAMPLE_RATE * RING_BUFFER_SECONDS)
