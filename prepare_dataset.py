import os
import json
import pandas as pd
import soundfile as sf
import librosa
from pathlib import Path
import torch

def process_indicvoices():
    print("Processing IndicVoices subset...")
    parquet_file = 'data/indicvoices/kannada/kannada/valid-00001-of-00002.parquet'
    df = pd.read_parquet(parquet_file)
    
    out_dir = Path('data/combined_dataset/audio/indicvoices')
    out_dir.mkdir(parents=True, exist_ok=True)
    
    manifest_entries = []
    # Process just 50 samples for quick demonstration/testing
    for i, row in df.head(50).iterrows():
        try:
            audio_data = row['audio_filepath']['bytes']
            audio_path = out_dir / f"iv_{i}.wav"
            
            with open(audio_path, 'wb') as f:
                f.write(audio_data)
                
            manifest_entries.append({
                "audio_filepath": str(audio_path.absolute()),
                "duration": row['duration'],
                "text": row['normalized'],
                "dialect": row['district']
            })
        except Exception as e:
            print(f"Error processing IV {i}: {e}")
            
    return manifest_entries


def transcribe_and_process_attachments():
    print("Processing attachments...")
    import sys
    sys.path.insert(0, os.path.abspath('first_module/models/SraVaani-1.0'))
    from transformers import AutoModel
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModel.from_pretrained('first_module/models/SraVaani-1.0', trust_remote_code=True).to(device).eval()
    
    in_dir = Path('first_module/attachments')
    out_dir = Path('data/combined_dataset/audio/attachments')
    out_dir.mkdir(parents=True, exist_ok=True)
    
    manifest_entries = []
    files = list(in_dir.glob('*.mp3'))
    
    for f in files:
        # Convert mp3 to wav
        wav_path = out_dir / f"{f.stem}.wav"
        audio, sr = librosa.load(f, sr=16000)
        sf.write(wav_path, audio, sr)
        duration = len(audio) / sr
        
        # Transcribe using base model to get pseudo-transcript
        hyps = model.transcribe([str(wav_path)], return_hypotheses=True)
        text = hyps[0].text
        
        manifest_entries.append({
            "audio_filepath": str(wav_path.absolute()),
            "duration": duration,
            "text": text,
            "dialect": "gulbarga" if "gulbarga" in f.stem else "unknown"
        })
        
    return manifest_entries


def main():
    entries = []
    entries.extend(process_indicvoices())
    entries.extend(transcribe_and_process_attachments())
    
    manifest_path = 'data/combined_dataset/train_manifest.jsonl'
    with open(manifest_path, 'w', encoding='utf-8') as f:
        for entry in entries:
            f.write(json.dumps(entry, ensure_ascii=False) + '\n')
            
    print(f"Created combined manifest at {manifest_path} with {len(entries)} entries.")

if __name__ == '__main__':
    main()
