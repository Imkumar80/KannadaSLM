import os
import sys
import pandas as pd
import soundfile as sf
import librosa
import numpy as np

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

def extract_acoustics(audio_np, sr=24000):
    duration = len(audio_np) / float(sr)
    if duration < 0.2:
        return {"duration": round(duration, 3), "f0_mean": 0, "f0_std": 0, "rms_mean": 0, "rms_std": 0, "pause_ratio": 0}
    try:
        f0, voiced_flag, _ = librosa.pyin(audio_np, fmin=librosa.note_to_hz('C2'), fmax=librosa.note_to_hz('C7'), sr=sr)
        voiced_f0 = f0[voiced_flag]
        f0_mean = float(np.mean(voiced_f0)) if len(voiced_f0) > 0 else 0
        f0_std = float(np.std(voiced_f0)) if len(voiced_f0) > 0 else 0
    except Exception:
        f0_mean, f0_std = 0, 0
    rms = librosa.feature.rms(y=audio_np)[0]
    rms_mean = float(np.mean(rms))
    rms_std = float(np.std(rms))
    intervals = librosa.effects.split(audio_np, top_db=25)
    voiced_dur = sum((end - start) for start, end in intervals) / sr if len(intervals) > 0 else 0
    pause_ratio = max(0.0, (duration - voiced_dur) / max(duration, 0.001))
    return {
        "duration": round(duration, 3),
        "f0_mean": round(f0_mean, 2),
        "f0_std": round(f0_std, 2),
        "rms_mean": round(rms_mean, 4),
        "rms_std": round(rms_std, 4),
        "pause_ratio": round(pause_ratio, 3)
    }

samples = [
    {
        "filename": "baseline_s1_bookish_kn_female.wav",
        "model_version": "baseline",
        "sentence_style": "bookish",
        "sentence_text": "ನಾನು ಪ್ರತಿದಿನ ಬೆಳಿಗ್ಗೆ ಎದ್ದು ವ್ಯಾಯಾಮ ಮಾಡುತ್ತೇನೆ ಮತ್ತು ಕಾಲೇಜಿಗೆ ಹೋಗುತ್ತೇನೆ.",
        "voice": "kn_female",
        "prompt_speaker": "Kannada (Female)",
        "seed": 42,
        "latency_sec": 8.10
    },
    {
        "filename": "baseline_s1_bookish_kn_male.wav",
        "model_version": "baseline",
        "sentence_style": "bookish",
        "sentence_text": "ನಾನು ಪ್ರತಿದಿನ ಬೆಳಿಗ್ಗೆ ಎದ್ದು ವ್ಯಾಯಾಮ ಮಾಡುತ್ತೇನೆ ಮತ್ತು ಕಾಲೇಜಿಗೆ ಹೋಗುತ್ತೇನೆ.",
        "voice": "kn_male",
        "prompt_speaker": "Kannada (Male)",
        "seed": 42,
        "latency_sec": 7.55
    },
    {
        "filename": "baseline_s2_colloquial_kn_female.wav",
        "model_version": "baseline",
        "sentence_style": "colloquial",
        "sentence_text": "ನಾನು ದಿನಾ ಬೆಳಿಗ್ಗೆ ಎದ್ದು ಎಕ್ಸರ್‌ಸೈಸ್ ಮಾಡ್ತೀನಿ, ಆಮೇಲೆ ಕಾಲೇಜಿಗೆ ಹೋಗ್ತೀನಿ.",
        "voice": "kn_female",
        "prompt_speaker": "Kannada (Female)",
        "seed": 42,
        "latency_sec": 7.66
    },
    {
        "filename": "baseline_s2_colloquial_kn_male.wav",
        "model_version": "baseline",
        "sentence_style": "colloquial",
        "sentence_text": "ನಾನು ದಿನಾ ಬೆಳಿಗ್ಗೆ ಎದ್ದು ಎಕ್ಸರ್‌ಸೈಸ್ ಮಾಡ್ತೀನಿ, ಆಮೇಲೆ ಕಾಲೇಜಿಗೆ ಹೋಗ್ತೀನಿ.",
        "voice": "kn_male",
        "prompt_speaker": "Kannada (Male)",
        "seed": 42,
        "latency_sec": 7.71
    },
    {
        "filename": "finetuned_s1_bookish_kn_female.wav",
        "model_version": "finetuned_lora",
        "sentence_style": "bookish",
        "sentence_text": "ನಾನು ಪ್ರತಿದಿನ ಬೆಳಿಗ್ಗೆ ಎದ್ದು ವ್ಯಾಯಾಮ ಮಾಡುತ್ತೇನೆ ಮತ್ತು ಕಾಲೇಜಿಗೆ ಹೋಗುತ್ತೇನೆ.",
        "voice": "kn_female",
        "prompt_speaker": "Kannada (Female)",
        "seed": 42,
        "latency_sec": 13.39
    },
    {
        "filename": "finetuned_s1_bookish_kn_male.wav",
        "model_version": "finetuned_lora",
        "sentence_style": "bookish",
        "sentence_text": "ನಾನು ಪ್ರತಿದಿನ ಬೆಳಿಗ್ಗೆ ಎದ್ದು ವ್ಯಾಯಾಮ ಮಾಡುತ್ತೇನೆ ಮತ್ತು ಕಾಲೇಜಿಗೆ ಹೋಗುತ್ತೇನೆ.",
        "voice": "kn_male",
        "prompt_speaker": "Kannada (Male)",
        "seed": 42,
        "latency_sec": 12.82
    },
    {
        "filename": "finetuned_s2_colloquial_kn_female.wav",
        "model_version": "finetuned_lora",
        "sentence_style": "colloquial",
        "sentence_text": "ನಾನು ದಿನಾ ಬೆಳಿಗ್ಗೆ ಎದ್ದು ಎಕ್ಸರ್‌ಸೈಸ್ ಮಾಡ್ತೀನಿ, ಆಮೇಲೆ ಕಾಲೇಜಿಗೆ ಹೋಗ್ತೀನಿ.",
        "voice": "kn_female",
        "prompt_speaker": "Kannada (Female)",
        "seed": 42,
        "latency_sec": 13.67
    },
    {
        "filename": "finetuned_s2_colloquial_kn_male.wav",
        "model_version": "finetuned_lora",
        "sentence_style": "colloquial",
        "sentence_text": "ನಾನು ದಿನಾ ಬೆಳಿಗ್ಗೆ ಎದ್ದು ಎಕ್ಸರ್‌ಸೈಸ್ ಮಾಡ್ತೀನಿ, ಆಮೇಲೆ ಕಾಲೇಜಿಗೆ ಹೋಗ್ತೀನಿ.",
        "voice": "kn_male",
        "prompt_speaker": "Kannada (Male)",
        "seed": 42,
        "latency_sec": 13.85
    }
]

rows = []
for idx, s in enumerate(samples, 1):
    file_path = os.path.join("./quick_sanity_audio", s["filename"])
    audio_np, sr = sf.read(file_path)
    ac = extract_acoustics(audio_np, sr)
    rtf = round(s["latency_sec"] / max(ac["duration"], 0.001), 3)
    rows.append({
        "sample_id": idx,
        "model_version": s["model_version"],
        "sentence_style": s["sentence_style"],
        "sentence_text": s["sentence_text"],
        "voice": s["voice"],
        "prompt_speaker": s["prompt_speaker"],
        "seed": s["seed"],
        "output_path": os.path.abspath(file_path),
        "duration_sec": ac["duration"],
        "latency_sec": s["latency_sec"],
        "rtf": rtf,
        "f0_mean": ac["f0_mean"],
        "f0_std": ac["f0_std"],
        "rms_mean": ac["rms_mean"],
        "pause_ratio": ac["pause_ratio"]
    })

df = pd.DataFrame(rows)
df.to_csv("./quick_sanity_manifest.csv", index=False, encoding="utf-8")
print("Manifest created successfully:")
print(df[["sample_id", "model_version", "sentence_style", "voice", "seed", "f0_mean", "f0_std", "pause_ratio"]])
