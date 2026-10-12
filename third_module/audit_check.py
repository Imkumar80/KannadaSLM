import os
import sys
import json
import soundfile as sf
import librosa
import numpy as np
import pandas as pd

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

def audit_manifests():
    files = {
        "train_manifest": "train_manifest.jsonl",
        "val_manifest": "val_manifest.jsonl",
        "test_manifest": "test_manifest.jsonl",
        "train_preprocessed": "train_preprocessed.jsonl",
        "val_preprocessed": "val_preprocessed.jsonl"
    }
    
    data = {}
    speakers = {}
    for name, fpath in files.items():
        if not os.path.exists(fpath):
            print(f"File {fpath} does not exist!")
            continue
        with open(fpath, "r", encoding="utf-8") as f:
            lines = [json.loads(line) for line in f]
        data[name] = lines
        
        # Extract speakers: look for speaker_id or speaker or speaker_name
        spk_set = set()
        total_dur = 0.0
        for item in lines:
            # Check fields
            spk = item.get("speaker_id") or item.get("speaker") or item.get("speaker_name")
            if not spk and "audio_filepath" in item:
                # IndicVoices file path often has speaker in filename or path
                parts = os.path.normpath(item["audio_filepath"]).split(os.sep)
                spk = parts[-2] if len(parts) >= 2 else "unknown"
            spk_set.add(spk)
            total_dur += item.get("duration", 0.0)
        speakers[name] = spk_set
        print(f"{name}: {len(lines)} samples, {len(spk_set)} speakers, {total_dur/3600:.2f} hours (or {total_dur:.1f}s)")

    # Check overlaps
    print("\n--- Speaker Overlap Analysis ---")
    tr_spk = speakers.get("train_manifest", set())
    val_spk = speakers.get("val_manifest", set())
    te_spk = speakers.get("test_manifest", set())
    
    print(f"Train vs Val Overlap: {len(tr_spk.intersection(val_spk))} (speakers: {tr_spk.intersection(val_spk)})")
    print(f"Train vs Test Overlap: {len(tr_spk.intersection(te_spk))} (speakers: {tr_spk.intersection(te_spk)})")
    print(f"Val vs Test Overlap: {len(val_spk.intersection(te_spk))} (speakers: {val_spk.intersection(te_spk)})")
    
    tr_prep_spk = speakers.get("train_preprocessed", set())
    val_prep_spk = speakers.get("val_preprocessed", set())
    print(f"Train Preprocessed vs Val Preprocessed Overlap: {len(tr_prep_spk.intersection(val_prep_spk))}")
    print(f"Train Preprocessed vs Test Overlap: {len(tr_prep_spk.intersection(te_spk))}")
    print(f"Val Preprocessed vs Test Overlap: {len(val_prep_spk.intersection(te_spk))}")

def audit_sanity_audio():
    print("\n--- Quick Sanity Audio Inspection ---")
    manifest = "quick_sanity_manifest.csv"
    if os.path.exists(manifest):
        df = pd.read_csv(manifest)
        print(df[["sample_id", "model_version", "sentence_style", "voice", "duration_sec", "f0_mean", "f0_std", "pause_ratio"]])
        
        # Check actual audio files in quick_sanity_audio/
        for idx, row in df.iterrows():
            fpath = row["output_path"]
            if os.path.exists(fpath):
                data, sr = sf.read(fpath)
                exact_dur = len(data) / sr
                exact_samples = len(data)
                print(f"Sample {row['sample_id']} ({os.path.basename(fpath)}): {exact_samples} samples = {exact_dur:.6f}s")

if __name__ == "__main__":
    audit_manifests()
    audit_sanity_audio()
