import os
import sys
import json
import time
import torch
import pandas as pd
import soundfile as sf
from transformers import AutoModelForCausalLM, AutoTokenizer
from snac import SNAC

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

# Svara Token constants
BOS_TOKEN = 128000
END_OF_TURN = 128009
START_OF_HUMAN = 128259
END_OF_HUMAN = 128260
START_OF_AI = 128261
START_OF_SPEECH = 128257
END_OF_SPEECH = 128258
AUDIO_TOKEN = 156939

AUDIO_TOKEN_OFFSETS = [
    128266,
    132362,
    136458,
    140554,
    144650,
    148746,
    152842
]

def encode_prompt(tokenizer, speaker_id, text, emotion_tag):
    # Formulate prompt with emotion tag
    if emotion_tag and emotion_tag != "clear":
        prompt_str = f"{speaker_id} [{emotion_tag}]: {text}"
    else:
        prompt_str = f"{speaker_id}: {text}"
        
    text_ids = tokenizer(prompt_str, add_special_tokens=False).input_ids
    
    prompt_ids = (
        [BOS_TOKEN, START_OF_HUMAN, AUDIO_TOKEN] +
        text_ids +
        [END_OF_HUMAN, END_OF_TURN, START_OF_AI, START_OF_SPEECH]
    )
    return prompt_ids, prompt_str

def tokens_to_snac_codes(generated_tokens):
    tokens = []
    for t in generated_tokens:
        if t in (END_OF_SPEECH, END_OF_TURN, 128001):
            break
        tokens.append(t)
    
    num_frames = len(tokens) // 7
    if num_frames == 0:
        return None
        
    tokens = tokens[:num_frames * 7]
    
    codes_0 = torch.zeros((1, num_frames), dtype=torch.int64)
    codes_1 = torch.zeros((1, 2 * num_frames), dtype=torch.int64)
    codes_2 = torch.zeros((1, 4 * num_frames), dtype=torch.int64)
    
    for i in range(num_frames):
        f = tokens[i * 7 : (i + 1) * 7]
        c0 = f[0] - AUDIO_TOKEN_OFFSETS[0]
        c1 = f[1] - AUDIO_TOKEN_OFFSETS[1]
        c2 = f[2] - AUDIO_TOKEN_OFFSETS[2]
        c3 = f[3] - AUDIO_TOKEN_OFFSETS[3]
        c4 = f[4] - AUDIO_TOKEN_OFFSETS[4]
        c5 = f[5] - AUDIO_TOKEN_OFFSETS[5]
        c6 = f[6] - AUDIO_TOKEN_OFFSETS[6]
        
        codes_0[0, i] = max(0, min(4095, c0))
        codes_1[0, 2 * i] = max(0, min(4095, c1))
        codes_2[0, 4 * i] = max(0, min(4095, c2))
        codes_2[0, 4 * i + 1] = max(0, min(4095, c3))
        codes_1[0, 2 * i + 1] = max(0, min(4095, c4))
        codes_2[0, 4 * i + 2] = max(0, min(4095, c5))
        codes_2[0, 4 * i + 3] = max(0, min(4095, c6))
        
    return [codes_0, codes_1, codes_2]

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    output_audio_dir = "phase1_audio"
    os.makedirs(output_audio_dir, exist_ok=True)
    
    with open("phase1_sentences.json", "r", encoding="utf-8") as f:
        sentences = json.load(f)
        
    emotion_tags = ["happy", "sad", "anger", "fear", "clear"]
    voices = [
        {"voice_id": "kn_male", "speaker_id": "Kannada (Male)"},
        {"voice_id": "kn_female", "speaker_id": "Kannada (Female)"}
    ]
    
    print("Loading Svara-TTS v1 and SNAC models...")
    tokenizer = AutoTokenizer.from_pretrained("model/svara-tts-v1")
    model = AutoModelForCausalLM.from_pretrained("model/svara-tts-v1", dtype=torch.bfloat16, device_map=device)
    model.eval()
    snac = SNAC.from_pretrained("hubertsiuzdak/snac_24khz").eval().to(device)
    
    manifest_records = []
    sample_idx = 1
    total_samples = len(sentences) * len(emotion_tags) * len(voices)
    print(f"Starting generation of {total_samples} samples...")
    
    start_all = time.time()
    for s in sentences:
        sent_id = s["id"]
        sent_type = s["type"]
        text = s["text"]
        pair_id = s["pair_id"]
        
        for v in voices:
            voice_id = v["voice_id"]
            speaker_id = v["speaker_id"]
            
            for emotion in emotion_tags:
                prompt_ids, prompt_str = encode_prompt(tokenizer, speaker_id, text, emotion)
                input_tensor = torch.tensor([prompt_ids], dtype=torch.int64, device=device)
                
                audio_filename = f"sample_{sample_idx:03d}_s{sent_id}_{sent_type}_{voice_id}_{emotion}.wav"
                audio_path = os.path.join(output_audio_dir, audio_filename)
                
                t0 = time.time()
                with torch.no_grad():
                    outputs = model.generate(
                        input_tensor,
                        max_new_tokens=490, # up to ~70 frames (~7 sec max)
                        do_sample=True,
                        temperature=0.7,
                        top_p=0.95,
                        repetition_penalty=1.1,
                        pad_token_id=128263,
                        eos_token_id=END_OF_SPEECH
                    )
                gen_time = time.time() - t0
                
                generated_tokens = outputs[0, input_tensor.shape[1]:].tolist()
                codes = tokens_to_snac_codes(generated_tokens)
                
                audio_duration = 0.0
                if codes is not None:
                    codes = [c.to(device) for c in codes]
                    with torch.inference_mode():
                        audio = snac.decode(codes)
                    audio_np = audio.detach().cpu().squeeze().numpy()
                    audio_duration = len(audio_np) / 24000.0
                    sf.write(audio_path, audio_np, 24000)
                else:
                    print(f"Warning: Failed to generate audio codes for sample {sample_idx}")
                
                record = {
                    "sample_id": sample_idx,
                    "sentence_id": sent_id,
                    "pair_id": pair_id,
                    "sentence_type": sent_type,
                    "text": text,
                    "voice_id": voice_id,
                    "speaker_id": speaker_id,
                    "emotion_tag": emotion,
                    "prompt": prompt_str,
                    "audio_path": audio_path,
                    "tokens_generated": len(generated_tokens),
                    "duration_seconds": round(audio_duration, 3),
                    "generation_time_sec": round(gen_time, 3),
                    "rtf": round(gen_time / max(audio_duration, 0.001), 3)
                }
                manifest_records.append(record)
                
                if sample_idx % 10 == 0 or sample_idx == total_samples:
                    print(f"[{sample_idx}/{total_samples}] Generated {audio_filename} "
                          f"({audio_duration:.2f}s in {gen_time:.2f}s, RTF: {record['rtf']})")
                
                sample_idx += 1
                
    total_time = time.time() - start_all
    print(f"\nAll {total_samples} samples generated in {total_time:.1f}s.")
    
    # Save manifest as JSONL and CSV
    df = pd.DataFrame(manifest_records)
    df.to_csv("phase1_manifest.csv", index=False, encoding="utf-8")
    
    with open("phase1_manifest.jsonl", "w", encoding="utf-8") as f:
        for r in manifest_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            
    print(f"Saved manifest to phase1_manifest.csv and phase1_manifest.jsonl")

if __name__ == "__main__":
    main()
