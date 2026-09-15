import warnings
warnings.filterwarnings('ignore')
import time, wave, numpy as np, config
from pipeline import VoiceInputPipeline
from encoder_worker import MockSraVaaniEncoder, SraVaani1Encoder

WAV_PATH = 'sample_audio/s0724-s0730.wav'
def load_wav(path):
    with wave.open(path, 'rb') as w:
        assert w.getframerate() == config.SAMPLE_RATE
        assert w.getnchannels() == 1
        assert w.getsampwidth() == 2
        raw = w.readframes(w.getnframes())
    return np.frombuffer(raw, dtype=np.int16)

audio = load_wav(WAV_PATH)
chunk_samples = int(config.SAMPLE_RATE * 0.02)

print('=== TEST 1: Mock Encoder ===')
pipeline_mock = VoiceInputPipeline(encoder=MockSraVaaniEncoder())
pipeline_mock.start()
pos = 0
while pos < len(audio):
    chunk = audio[pos:pos+chunk_samples]
    pipeline_mock.push_audio(chunk)
    pos += chunk_samples
    time.sleep(len(chunk)/config.SAMPLE_RATE)
time.sleep(0.3)
pipeline_mock.stop()
starts = sum(1 for e in pipeline_mock.speech_events if e[0]=='start')
ends = sum(1 for e in pipeline_mock.speech_events if e[0]=='end')
print(f'  VAD starts: {starts}')
print(f'  VAD ends: {ends}')
print(f'  Windows encoded: {pipeline_mock.encoder_worker.windows_encoded}')
print(f'  Embeddings: {len(pipeline_mock.embeddings_received)}')
print(f'  Max VAD latency: {pipeline_mock.vad_worker.max_hop_latency_ms:.2f}ms')

print()
print('=== TEST 2: SraVaani-1.0 Local Model ===')
pipeline_real = VoiceInputPipeline(encoder=SraVaani1Encoder())
pipeline_real.start()
pos = 0
while pos < len(audio):
    chunk = audio[pos:pos+chunk_samples]
    pipeline_real.push_audio(chunk)
    pos += chunk_samples
    time.sleep(len(chunk)/config.SAMPLE_RATE)
time.sleep(0.5)
pipeline_real.stop()
starts = sum(1 for e in pipeline_real.speech_events if e[0]=='start')
ends = sum(1 for e in pipeline_real.speech_events if e[0]=='end')
print(f'  VAD starts: {starts}')
print(f'  VAD ends: {ends}')
print(f'  Windows encoded: {pipeline_real.encoder_worker.windows_encoded}')
print(f'  Embeddings: {len(pipeline_real.embeddings_received)}')
print(f'  Max VAD latency: {pipeline_real.vad_worker.max_hop_latency_ms:.2f}ms')
print(f'  Encoder last latency: {pipeline_real.encoder_worker.last_latency_ms:.2f}ms')
print('DONE')
