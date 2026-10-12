import os
import torch
import pandas as pd
import json
import librosa
from snac import SNAC
from transformers import AutoTokenizer
import argparse

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', type=str, default='training_data_manifest.csv')
    parser.add_argument('--output', type=str, default='processed_training_data.jsonl')
    args = parser.parse_args()

    print(f"Loading SNAC model...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    snac_model = SNAC.from_pretrained("hubertsiuzdak/snac_24khz").eval().to(device)

    print(f"Loading Tokenizer...")
    # Load tokenizer from svara-tts-v1 (assuming kenpath/svara-tts-v1)
    # Note: For this script to work, the user needs HuggingFace token if it's gated,
    # or internet access.
    try:
        tokenizer = AutoTokenizer.from_pretrained("kenpath/svara-tts-v1")
    except Exception as e:
        print(f"Warning: Could not load tokenizer directly: {e}")
        print("Using dummy tokenizer logic for illustration in pilot.")
        tokenizer = None

    df = pd.read_csv(args.manifest)
    processed = []

    for idx, row in df.iterrows():
        audio_path = row['audio_filepath']
        # Adjust path if needed
        if not os.path.exists(audio_path):
            audio_path = os.path.join('..', 'data', 'combined_dataset', audio_path.split('data/combined_dataset/')[-1])
            if not os.path.exists(audio_path):
                print(f"Skipping {audio_path}: file not found")
                continue

        try:
            # Load audio at 24kHz for SNAC
            audio, sr = librosa.load(audio_path, sr=24000)
            audio_tensor = torch.tensor(audio).unsqueeze(0).unsqueeze(0).to(device)
            
            with torch.no_grad():
                audio_tokens = snac_model.encode(audio_tensor)
                # SNAC returns a list of tensors for different codebook levels.
                # Svara TTS typically flattens them or takes the first level.
                flattened_tokens = [t.cpu().tolist() for t in audio_tokens]

            processed.append({
                'audio_filepath': audio_path,
                'speaker_id': row['speaker_id'],
                'text': row['text'],
                'audio_tokens': flattened_tokens
            })
            
            if idx % 10 == 0:
                print(f"Processed {idx+1}/{len(df)} files")
                
        except Exception as e:
            print(f"Error processing {audio_path}: {e}")

    with open(args.output, 'w', encoding='utf-8') as f:
        for item in processed:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
    
    print(f"Successfully processed {len(processed)} files. Saved to {args.output}")

if __name__ == "__main__":
    main()
