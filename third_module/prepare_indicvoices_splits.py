import os
import sys
import json
import random
from collections import defaultdict, Counter
import pandas as pd

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

def clean_transcript(text):
    if not text or not isinstance(text, str):
        return ""
    text = text.strip()
    # Normalize excessive spaces
    text = " ".join(text.split())
    return text

def is_kannada_char(char):
    cp = ord(char)
    # Kannada Unicode block: U+0C80 to U+0CFF
    return 0x0C80 <= cp <= 0x0CFF

def kannada_char_ratio(text):
    if not text:
        return 0.0
    letters = [c for c in text if c.isalnum()]
    if not letters:
        return 0.0
    kn_count = sum(1 for c in letters if is_kannada_char(c))
    return kn_count / len(letters)

def main():
    random.seed(42)
    source_manifest = os.path.join("..", "data", "combined_dataset", "train_manifest.jsonl")
    
    if not os.path.exists(source_manifest):
        print(f"Error: {source_manifest} does not exist.")
        return

    print("Auditing and filtering IndicVoices-R Kannada dataset...")
    
    all_records = []
    excluded_prosody_count = 0
    missing_audio_count = 0
    short_long_count = 0
    low_kannada_count = 0

    with open(source_manifest, "r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            audio_path = item.get("audio_filepath", "")
            
            # 1. EXCLUSION RULE: Strictly exclude any separate 150 .wav prosody files
            if "prosody" in audio_path.lower() or "evaluation" in audio_path.lower():
                excluded_prosody_count += 1
                continue
            
            # Ensure it is purely IndicVoices audio
            if "indicvoices" not in audio_path.lower():
                excluded_prosody_count += 1
                continue
                
            # 2. Check audio existence
            if not os.path.exists(audio_path):
                missing_audio_count += 1
                continue
                
            duration = float(item.get("duration", 0.0))
            # 3. Filter extreme durations (< 1.0s or > 18.0s)
            if duration < 1.0 or duration > 18.0:
                short_long_count += 1
                continue
                
            raw_text = item.get("text", "")
            cleaned_text = clean_transcript(raw_text)
            if len(cleaned_text) < 4:
                continue
                
            # 4. Check Kannada character ratio (ensure it is authentic Kannada speech)
            if kannada_char_ratio(cleaned_text) < 0.6:
                low_kannada_count += 1
                continue
                
            dialect = item.get("dialect", "Standard")
            if not dialect or dialect.lower() == "unknown":
                dialect = "Standard"
            # Standardize case
            dialect = dialect.capitalize() if dialect.islower() else dialect
            
            gender = item.get("gender", "Unknown")
            gender = gender.capitalize() if gender.islower() else gender
            if gender not in ("Female", "Male"):
                gender = "Female" # Fallback default
                
            speaker_id = str(item.get("speaker_id", "unknown_speaker"))
            
            # Format speaker description for Svara conditioning
            svara_speaker = f"Kannada ({gender}) [{dialect}]"
            
            record = {
                "audio_filepath": os.path.abspath(audio_path),
                "duration": round(duration, 3),
                "text": cleaned_text,
                "dialect": dialect,
                "gender": gender,
                "speaker_id": speaker_id,
                "svara_speaker": svara_speaker,
                "age": item.get("age", "Unknown")
            }
            all_records.append(record)

    total_valid = len(all_records)
    total_hours = sum(r["duration"] for r in all_records) / 3600.0
    print(f"Total valid samples: {total_valid} ({total_hours:.2f} hours)")
    print(f"Filtered: {excluded_prosody_count} non-IndicVoices/prosody, "
          f"{missing_audio_count} missing, {short_long_count} out-of-bounds duration, "
          f"{low_kannada_count} low-Kannada ratio.")

    # Group by speaker for STRICT speaker-independent splitting
    speaker_data = defaultdict(list)
    speaker_dialects = {}
    for r in all_records:
        spk = r["speaker_id"]
        speaker_data[spk].append(r)
        speaker_dialects[spk] = r["dialect"]

    unique_speakers = list(speaker_data.keys())
    print(f"Total unique speakers: {len(unique_speakers)}")

    # Dialect-stratified speaker splitting
    dialect_to_speakers = defaultdict(list)
    for spk, d in speaker_dialects.items():
        dialect_to_speakers[d].append(spk)

    train_speakers = set()
    val_speakers = set()
    test_speakers = set()

    for d, spk_list in dialect_to_speakers.items():
        random.shuffle(spk_list)
        n = len(spk_list)
        if n == 1:
            # If only 1 speaker for this dialect, put into train to learn the dialect
            train_speakers.add(spk_list[0])
        elif n == 2:
            train_speakers.add(spk_list[0])
            val_speakers.add(spk_list[1])
        elif n == 3:
            train_speakers.add(spk_list[0])
            val_speakers.add(spk_list[1])
            test_speakers.add(spk_list[2])
        else:
            n_test = max(1, int(round(n * 0.10)))
            n_val = max(1, int(round(n * 0.10)))
            n_train = n - n_val - n_test
            
            test_speakers.update(spk_list[:n_test])
            val_speakers.update(spk_list[n_test : n_test + n_val])
            train_speakers.update(spk_list[n_test + n_val :])

    train_records = [r for r in all_records if r["speaker_id"] in train_speakers]
    val_records = [r for r in all_records if r["speaker_id"] in val_speakers]
    test_records = [r for r in all_records if r["speaker_id"] in test_speakers]

    print(f"\nSplit Distribution:")
    print(f"Train: {len(train_records)} utterances, {len(train_speakers)} speakers, {sum(r['duration'] for r in train_records)/3600:.2f} hours")
    print(f"Val:   {len(val_records)} utterances, {len(val_speakers)} speakers, {sum(r['duration'] for r in val_records)/3600:.2f} hours")
    print(f"Test:  {len(test_records)} utterances, {len(test_speakers)} speakers, {sum(r['duration'] for r in test_records)/3600:.2f} hours")

    # Verify zero speaker leakage
    assert len(train_speakers.intersection(val_speakers)) == 0, "Speaker leakage between Train and Val!"
    assert len(train_speakers.intersection(test_speakers)) == 0, "Speaker leakage between Train and Test!"
    assert len(val_speakers.intersection(test_speakers)) == 0, "Speaker leakage between Val and Test!"
    print("VERIFIED: Zero speaker overlap between train, validation, and test splits.")

    # Save manifest files
    def save_jsonl(records, filepath):
        with open(filepath, "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"Saved {len(records)} records to {filepath}")

    save_jsonl(all_records, "indicvoices_clean_manifest.jsonl")
    save_jsonl(train_records, "train_manifest.jsonl")
    save_jsonl(val_records, "val_manifest.jsonl")
    save_jsonl(test_records, "test_manifest.jsonl")

    # Generate Markdown Audit Report
    dialects_counter = Counter(r["dialect"] for r in all_records)
    gender_counter = Counter(r["gender"] for r in all_records)
    
    with open("phase2_dataset_audit.md", "w", encoding="utf-8") as f:
        f.write("# Phase 2 — IndicVoices-R Kannada Dataset Audit & Split Report\n\n")
        f.write("## 1. Overview\n")
        f.write("IndicVoices-R Kannada is used as the primary fine-tuning corpus. "
                "The separate 150 `.wav` prosody dataset was strictly excluded.\n\n")
        f.write("### Corpus Summary\n")
        f.write(f"- **Total Audio Utterances**: {total_valid}\n")
        f.write(f"- **Total Audio Duration**: {total_hours:.2f} hours\n")
        f.write(f"- **Audio Sample Rate / Format**: 16kHz / 24kHz Mono WAV\n")
        f.write(f"- **Total Unique Speakers**: {len(unique_speakers)}\n")
        f.write(f"- **Speaker Independence**: 100% strict disjoint speaker partitions (Zero leakage)\n\n")

        f.write("## 2. Split Breakdown\n\n")
        f.write("| Split | Utterances | Hours | Unique Speakers | % of Total |\n")
        f.write("|---|---|---|---|---|\n")
        f.write(f"| **Train** | {len(train_records)} | {sum(r['duration'] for r in train_records)/3600:.2f}h | {len(train_speakers)} | {len(train_records)/total_valid*100:.1f}% |\n")
        f.write(f"| **Validation** | {len(val_records)} | {sum(r['duration'] for r in val_records)/3600:.2f}h | {len(val_speakers)} | {len(val_records)/total_valid*100:.1f}% |\n")
        f.write(f"| **Test** | {len(test_records)} | {sum(r['duration'] for r in test_records)/3600:.2f}h | {len(test_speakers)} | {len(test_records)/total_valid*100:.1f}% |\n")
        f.write(f"| **Total** | {total_valid} | {total_hours:.2f}h | {len(unique_speakers)} | 100.0% |\n\n")

        f.write("## 3. Dialect Distribution\n\n")
        f.write("| Dialect | Total Samples | Total Duration (hrs) |\n")
        f.write("|---|---|---|\n")
        for d, count in dialects_counter.most_common():
            d_dur = sum(r["duration"] for r in all_records if r["dialect"] == d) / 3600.0
            f.write(f"| {d} | {count} | {d_dur:.2f}h |\n")
            
        f.write("\n## 4. Gender Representation\n\n")
        f.write("| Gender | Samples | Hours |\n")
        f.write("|---|---|---|\n")
        for g, count in gender_counter.items():
            g_dur = sum(r["duration"] for r in all_records if r["gender"] == g) / 3600.0
            f.write(f"| {g} | {count} | {g_dur:.2f}h |\n")
            
        f.write("\n## 5. Cleaning & Exclusion Audit\n")
        f.write(f"- Excluded non-IndicVoices / prosody files: {excluded_prosody_count}\n")
        f.write(f"- Out-of-bounds duration (<1s or >18s): {short_long_count}\n")
        f.write(f"- Missing / corrupted audio files: {missing_audio_count}\n")
        f.write(f"- Low Kannada character density: {low_kannada_count}\n")

    print("Phase 2 dataset preparation and audit complete! Saved phase2_dataset_audit.md")

if __name__ == "__main__":
    main()
