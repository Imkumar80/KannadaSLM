import os
import sys
import json
import warnings
import numpy as np
import pandas as pd
import librosa
import soundfile as sf

warnings.filterwarnings('ignore')
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

def analyze_sample(audio_path):
    y, sr = librosa.load(audio_path, sr=24000)
    duration = librosa.get_duration(y=y, sr=sr)
    
    # 1. Pitch (F0) analysis using pyin
    f0, voiced_flag, voiced_probs = librosa.pyin(
        y, 
        fmin=librosa.note_to_hz('C2'), 
        fmax=librosa.note_to_hz('C7'), 
        sr=sr
    )
    voiced_f0 = f0[voiced_flag]
    if len(voiced_f0) > 0:
        mean_f0 = float(np.mean(voiced_f0))
        std_f0 = float(np.std(voiced_f0))
        min_f0 = float(np.min(voiced_f0))
        max_f0 = float(np.max(voiced_f0))
        f0_range = max_f0 - min_f0
    else:
        mean_f0, std_f0, min_f0, max_f0, f0_range = 0.0, 0.0, 0.0, 0.0, 0.0
        
    # 2. Energy / RMS analysis
    rms = librosa.feature.rms(y=y)[0]
    mean_energy = float(np.mean(rms))
    std_energy = float(np.std(rms))
    max_energy = float(np.max(rms))
    
    # 3. Pause and Speaking Rate Analysis
    # Split non-silent intervals using top_db=25
    intervals = librosa.effects.split(y, top_db=25)
    voiced_dur = sum((end - start) for start, end in intervals) / sr if len(intervals) > 0 else 0
    pause_dur = max(0.0, duration - voiced_dur)
    pause_ratio = pause_dur / max(duration, 0.001)
    num_pauses = max(0, len(intervals) - 1)
    
    return {
        "duration": round(duration, 3),
        "mean_f0": round(mean_f0, 2),
        "std_f0": round(std_f0, 2),
        "f0_range": round(f0_range, 2),
        "mean_energy": round(mean_energy, 4),
        "std_energy": round(std_energy, 4),
        "voiced_duration": round(voiced_dur, 3),
        "pause_duration": round(pause_dur, 3),
        "pause_ratio": round(pause_ratio, 3),
        "num_pauses": num_pauses
    }

def main():
    manifest_csv = "phase1_manifest.csv"
    if not os.path.exists(manifest_csv):
        print(f"Error: {manifest_csv} not found.")
        return
        
    df = pd.read_csv(manifest_csv)
    print(f"Loaded {len(df)} samples from {manifest_csv}. Analyzing acoustics...")
    
    acoustic_results = []
    for idx, row in df.iterrows():
        audio_path = row["audio_path"]
        if os.path.exists(audio_path):
            metrics = analyze_sample(audio_path)
            metrics["sample_id"] = row["sample_id"]
            acoustic_results.append(metrics)
        else:
            print(f"Warning: Audio file not found: {audio_path}")
            
    ac_df = pd.DataFrame(acoustic_results)
    merged = pd.merge(df, ac_df, on="sample_id")
    merged.to_csv("phase1_analysis_detailed.csv", index=False, encoding="utf-8")
    print(f"Saved detailed analysis to phase1_analysis_detailed.csv")
    
    # Summary by Emotion Tag
    print("\n--- Summary by Emotion Tag ---")
    emotion_summary = merged.groupby("emotion_tag")[[
        "mean_f0", "std_f0", "f0_range", "mean_energy", "std_energy", "pause_ratio", "duration"
    ]].mean().round(2)
    print(emotion_summary)
    
    # Summary by Sentence Type (Bookish vs Colloquial)
    print("\n--- Summary by Sentence Type (Bookish vs Colloquial) ---")
    type_summary = merged.groupby("sentence_type")[[
        "mean_f0", "std_f0", "f0_range", "mean_energy", "std_energy", "pause_ratio", "duration"
    ]].mean().round(2)
    print(type_summary)
    
    # Summary by Voice
    print("\n--- Summary by Voice (kn_male vs kn_female) ---")
    voice_summary = merged.groupby("voice_id")[[
        "mean_f0", "std_f0", "f0_range", "mean_energy", "std_energy", "pause_ratio", "duration"
    ]].mean().round(2)
    print(voice_summary)
    
    # Paired Comparison (Pair 1-5 Bookish vs Colloquial)
    print("\n--- Paired Comparison (Bookish vs Colloquial Pairs) ---")
    paired_summary = merged.groupby(["pair_id", "sentence_type"])[[
        "mean_f0", "std_f0", "mean_energy", "pause_ratio", "duration"
    ]].mean().round(2)
    print(paired_summary)

if __name__ == "__main__":
    main()
