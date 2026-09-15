import time
import wave
import numpy as np

import config
from pipeline import VoiceInputPipeline
from encoder_worker import SraVaani1Encoder

WAV_PATH = r"D:\vad_benchmark\first_module\sample_audio\s0724-s0730.wav"


def load_wav(path):
    with wave.open(path, 'rb') as w:
        assert w.getframerate() == config.SAMPLE_RATE
        assert w.getnchannels() == 1
        assert w.getsampwidth() == 2
        raw = w.readframes(w.getnframes())
    return np.frombuffer(raw, dtype=np.int16)


if __name__ == '__main__':
    audio = load_wav(WAV_PATH)
    chunk_samples = int(config.SAMPLE_RATE * 0.02)
    print('START_PIPELINE_CHECK')
    print('sample_rate', config.SAMPLE_RATE)
    print('frame_count', len(audio))
    pipeline = VoiceInputPipeline(encoder=SraVaani1Encoder())
    pipeline.start()
    pos = 0
    try:
        while pos < len(audio):
            chunk = audio[pos:pos + chunk_samples]
            pipeline.push_audio(chunk)
            pos += chunk_samples
            time.sleep(len(chunk) / config.SAMPLE_RATE)
        time.sleep(0.5)
    finally:
        pipeline.stop()

    print('speech_events', pipeline.speech_events[:10])
    print('starts', sum(1 for e in pipeline.speech_events if e[0] == 'start'))
    print('ends', sum(1 for e in pipeline.speech_events if e[0] == 'end'))
    print('windows_encoded', pipeline.encoder_worker.windows_encoded)
    print('last_latency_ms', pipeline.encoder_worker.last_latency_ms)
    print('max_vad_latency_ms', pipeline.vad_worker.max_hop_latency_ms)
    print('embeddings_count', len(pipeline.embeddings_received))
    print('DONE')
