import os
import json
import pandas as pd
import subprocess
from pathlib import Path

# Paths
INDIC_VOICES_PARQUET_DIR = Path('data/indicvoices/kannada/kannada')
ATTACHMENTS_DIR = Path('first_module/attachments')
OUT_AUDIO_DIR = Path('data/combined_dataset/audio')
MANIFEST_PATH = Path('data/combined_dataset/train_manifest.jsonl')

def convert_mp3_to_wav(mp3_path, wav_path):
    # Using ffmpeg assuming it's available in the final training environment
    subprocess.run(['ffmpeg', '-y', '-i', str(mp3_path), '-ar', '16000', '-ac', '1', str(wav_path)], 
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

def generate_attachment_transcripts():
    # Helper to transcribe local attachments using base SraVaani model
    import sys, torch
    sys.path.insert(0, os.path.abspath('first_module/models/SraVaani-1.0'))
    from transformers import AutoModel
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModel.from_pretrained('first_module/models/SraVaani-1.0', trust_remote_code=True).to(device).eval()
    
    transcripts = {}
    wav_files = list((OUT_AUDIO_DIR / 'attachments').glob('*.wav'))
    if not wav_files:
        return transcripts
        
    hyps = model.transcribe([str(p) for p in wav_files], return_hypotheses=True)
    for p, h in zip(wav_files, hyps):
        transcripts[p.stem] = h.text
    return transcripts

def process_datasets():
    OUT_AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_AUDIO_DIR / 'indicvoices').mkdir(exist_ok=True)
    (OUT_AUDIO_DIR / 'attachments').mkdir(exist_ok=True)
    
    entries = []
    
    # 1. Clean IndicVoices dataset (Extracts audio and required columns)
    print("Processing IndicVoices...")
    parquet_files = list(INDIC_VOICES_PARQUET_DIR.glob('*.parquet'))
    
    for pq in parquet_files:
        df = pd.read_parquet(pq)
        for i, row in df.iterrows():
            # Keep required columns only
            try:
                audio_data = row['audio_filepath']['bytes']
                speaker_id = row.get('speaker_id', f'unknown_{i}')
                wav_path = OUT_AUDIO_DIR / 'indicvoices' / f"{pq.stem}_{i}.wav"
                
                with open(wav_path, 'wb') as f:
                    f.write(audio_data)
                    
                entries.append({
                    "audio_filepath": str(wav_path.absolute()),
                    "duration": row['duration'],
                    "text": row['normalized'], # clean corrected transcript
                    "dialect": row.get('district', 'unknown'),
                    "age": row.get('age_group', 'unknown'),
                    "gender": row.get('gender', 'unknown'),
                    "speaker_id": speaker_id
                })
            except Exception as e:
                continue
        # For demonstration, limit to 1 parquet file if running locally without full resources
        # Remove break for the complete dataset processing
        break

    # 2. Duplicate local dataset (attachments) & uniform format
    print("Processing local attachments...")
    for mp3_file in ATTACHMENTS_DIR.glob('*.mp3'):
        wav_path = OUT_AUDIO_DIR / 'attachments' / f"{mp3_file.stem}.wav"
        convert_mp3_to_wav(mp3_file, wav_path)
    
    # Generate transcripts for local data
    transcripts = generate_attachment_transcripts()
    
    for mp3_file in ATTACHMENTS_DIR.glob('*.mp3'):
        wav_path = OUT_AUDIO_DIR / 'attachments' / f"{mp3_file.stem}.wav"
        if not wav_path.exists():
            continue
            
        import librosa
        duration = librosa.get_duration(path=wav_path)
        
        # Parse metadata from filename format: {speaker}_{dialect}_{id}_{emotion}.mp3
        parts = mp3_file.stem.split('_')
        speaker, dialect, emotion = parts[0], parts[1], parts[-1]
        
        entries.append({
            "audio_filepath": str(wav_path.absolute()),
            "duration": float(duration),
            "text": transcripts.get(mp3_file.stem, ""), 
            "dialect": dialect,
            "age": "unknown",
            "gender": "unknown",
            "speaker_id": speaker
        })

    # Write combined dataset to NeMo manifest
    with open(MANIFEST_PATH, 'w', encoding='utf-8') as f:
        for entry in entries:
            f.write(json.dumps(entry, ensure_ascii=False) + '\n')
            
    print(f"Combined dataset manifest generated at {MANIFEST_PATH}")
    print(f"Total uniform entries: {len(entries)}")

if __name__ == '__main__':
    process_datasets()
