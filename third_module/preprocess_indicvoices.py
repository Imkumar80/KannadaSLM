import os
import sys
import json
import torch
import librosa
import soundfile as sf
from snac import SNAC
import argparse

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

# Svara Audio Token Offsets
AUDIO_TOKEN_OFFSETS = [
    128266, # Level 0
    132362, # Level 1 (a)
    136458, # Level 2 (a)
    140554, # Level 2 (b)
    144650, # Level 1 (b)
    148746, # Level 2 (c)
    152842  # Level 2 (d)
]

def encode_audio_to_svara_tokens(snac_model, audio_tensor, device):
    """
    Encode 24kHz audio into 7-token interleaved SNAC frames with Svara token offsets.
    """
    if audio_tensor.dim() == 1:
        audio_tensor = audio_tensor.unsqueeze(0).unsqueeze(0)
    elif audio_tensor.dim() == 2:
        audio_tensor = audio_tensor.unsqueeze(0)
        
    audio_tensor = audio_tensor.to(dtype=torch.float32, device=device)
    
    with torch.inference_mode():
        codes = snac_model.encode(audio_tensor)
        
    num_coarse_frames = codes[0].shape[1]
    all_tokens = []
    
    for i in range(num_coarse_frames):
        c0 = codes[0][0][i].item()
        c1 = codes[1][0][2 * i].item()
        c2 = codes[2][0][4 * i].item()
        c3 = codes[2][0][4 * i + 1].item()
        c4 = codes[1][0][2 * i + 1].item()
        c5 = codes[2][0][4 * i + 2].item()
        c6 = codes[2][0][4 * i + 3].item()
        
        all_tokens.append(c0 + AUDIO_TOKEN_OFFSETS[0])
        all_tokens.append(c1 + AUDIO_TOKEN_OFFSETS[1])
        all_tokens.append(c2 + AUDIO_TOKEN_OFFSETS[2])
        all_tokens.append(c3 + AUDIO_TOKEN_OFFSETS[3])
        all_tokens.append(c4 + AUDIO_TOKEN_OFFSETS[4])
        all_tokens.append(c5 + AUDIO_TOKEN_OFFSETS[5])
        all_tokens.append(c6 + AUDIO_TOKEN_OFFSETS[6])
        
    return all_tokens

def process_manifest(manifest_path, output_path, snac_model, device, max_samples=None):
    print(f"\nProcessing {manifest_path} -> {output_path}...")
    with open(manifest_path, "r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f]
        
    if max_samples is not None and max_samples > 0:
        records = records[:max_samples]
        
    processed_count = 0
    skipped_count = 0
    
    with open(output_path, "w", encoding="utf-8") as out_f:
        for idx, item in enumerate(records):
            audio_path = item["audio_filepath"]
            if not os.path.exists(audio_path):
                skipped_count += 1
                continue
                
            try:
                # Load and resample to 24000 Hz
                audio, sr = librosa.load(audio_path, sr=24000)
                if len(audio) < 2400: # < 0.1s
                    skipped_count += 1
                    continue
                    
                audio_t = torch.from_numpy(audio)
                audio_tokens = encode_audio_to_svara_tokens(snac_model, audio_t, device)
                
                # Svara prompt text
                svara_speaker = item.get("svara_speaker", f"Kannada ({item.get('gender', 'Female')})")
                text = item["text"]
                prompt = f"{svara_speaker}: {text}"
                
                entry = {
                    "audio_filepath": audio_path,
                    "speaker_id": svara_speaker,
                    "dialect": item.get("dialect", "Unknown"),
                    "gender": item.get("gender", "Female"),
                    "text": text,
                    "prompt": prompt,
                    "duration": item.get("duration", round(len(audio)/24000.0, 3)),
                    "num_audio_tokens": len(audio_tokens),
                    "audio_tokens": audio_tokens
                }
                out_f.write(json.dumps(entry, ensure_ascii=False) + "\n")
                processed_count += 1
                
                if (processed_count) % 50 == 0:
                    print(f"[{processed_count}/{len(records)}] Processed {os.path.basename(audio_path)} ({len(audio_tokens)} tokens)")
                    
            except Exception as e:
                print(f"Error processing {audio_path}: {e}")
                skipped_count += 1
                
    print(f"Finished {output_path}: {processed_count} saved, {skipped_count} skipped.")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_manifest", type=str, default="train_manifest.jsonl")
    parser.add_argument("--val_manifest", type=str, default="val_manifest.jsonl")
    parser.add_argument("--train_output", type=str, default="train_preprocessed.jsonl")
    parser.add_argument("--val_output", type=str, default="val_preprocessed.jsonl")
    parser.add_argument("--max_train", type=int, default=300, help="Max train samples (default 300 for focused high-quality training)")
    parser.add_argument("--max_val", type=int, default=50, help="Max validation samples")
    args = parser.parse_args()
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading SNAC 24kHz codec on {device}...")
    snac_model = SNAC.from_pretrained("hubertsiuzdak/snac_24khz").eval().to(device)
    
    process_manifest(args.train_manifest, args.train_output, snac_model, device, args.max_train)
    process_manifest(args.val_manifest, args.val_output, snac_model, device, args.max_val)

if __name__ == "__main__":
    main()
