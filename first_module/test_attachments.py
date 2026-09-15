import os
import glob
import time
import numpy as np
import librosa
import config
from pipeline import VoiceInputPipeline
from encoder_worker import SraVaani1Encoder

def load_audio(path):
    # Load as float32 in [-1, 1] at 16kHz
    audio_float, _ = librosa.load(path, sr=config.SAMPLE_RATE, mono=True)
    # Convert to PCM16
    return (audio_float * 32767.0).astype(np.int16)

def test_all_attachments():
    files = sorted(glob.glob("attachments/*.mp3"))
    if not files:
        print("No .mp3 files found in attachments/")
        return

    print("=== Initializing SraVaani-1.0 Local Encoder ===")
    encoder = SraVaani1Encoder()
    # We load it manually here to avoid loading per file
    encoder.load()
    
    chunk_samples = int(config.SAMPLE_RATE * 0.02)
    
    print("\n{:<35} | {:<10} | {:<10} | {:<15} | {:<15}".format("Filename", "VAD Starts", "VAD Ends", "Windows Encoded", "Max VAD Latency"))
    print("-" * 95)

    for file_path in files:
        filename = os.path.basename(file_path)
        try:
            audio = load_audio(file_path)
        except Exception as e:
            print(f"{filename:<35} | Error reading file: {e}")
            continue
            
        # Reset pipeline state for each file
        pipeline = VoiceInputPipeline(encoder=encoder)
        pipeline.encoder_worker._encoder._loaded = True # Already loaded
        pipeline.start()
        
        pos = 0
        while pos < len(audio):
            chunk = audio[pos:pos+chunk_samples]
            pipeline.push_audio(chunk)
            pos += chunk_samples
            
            # Since this is a benchmark over files, we don't necessarily need to 
            # sleep real-time if we want it to run fast, but the threads might
            # behave differently if we push too fast. Let's do a fast sleep to let threads catch up.
            time.sleep(0.001)
            
        time.sleep(0.5) # let the tail end drain through both workers
        pipeline.stop()
        
        starts = sum(1 for e in pipeline.speech_events if e[0] == 'start')
        ends = sum(1 for e in pipeline.speech_events if e[0] == 'end')
        encoded = pipeline.encoder_worker.windows_encoded
        max_vad = pipeline.vad_worker.max_hop_latency_ms
        
        print("{:<35} | {:<10} | {:<10} | {:<15} | {:.2f}ms".format(
            filename, starts, ends, encoded, max_vad))

if __name__ == "__main__":
    test_all_attachments()
