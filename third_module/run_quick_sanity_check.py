import os
import sys
import json
import time
import torch
import numpy as np
import pandas as pd
import soundfile as sf
import librosa
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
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
    128266, 132362, 136458, 140554, 144650, 148746, 152842
]

def encode_prompt(tokenizer, speaker_id, text):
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
        codes_0[0, i] = max(0, min(4095, f[0] - AUDIO_TOKEN_OFFSETS[0]))
        codes_1[0, 2 * i] = max(0, min(4095, f[1] - AUDIO_TOKEN_OFFSETS[1]))
        codes_2[0, 4 * i] = max(0, min(4095, f[2] - AUDIO_TOKEN_OFFSETS[2]))
        codes_2[0, 4 * i + 1] = max(0, min(4095, f[3] - AUDIO_TOKEN_OFFSETS[3]))
        codes_1[0, 2 * i + 1] = max(0, min(4095, f[4] - AUDIO_TOKEN_OFFSETS[4]))
        codes_2[0, 4 * i + 2] = max(0, min(4095, f[5] - AUDIO_TOKEN_OFFSETS[5]))
        codes_2[0, 4 * i + 3] = max(0, min(4095, f[6] - AUDIO_TOKEN_OFFSETS[6]))
    return [codes_0, codes_1, codes_2]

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

def main():
    base_model_path = "model/svara-tts-v1"
    lora_dir = "./svara_kannada_lora"
    output_dir = "./quick_sanity_audio"
    manifest_csv = "./quick_sanity_manifest.csv"

    os.makedirs(output_dir, exist_ok=True)

    print("=== Step 1: Verifying Checkpoint & Summary ===")
    assert os.path.exists(lora_dir), f"LoRA dir not found: {lora_dir}"
    adapter_weights = os.path.join(lora_dir, "adapter_model.safetensors")
    adapter_config = os.path.join(lora_dir, "adapter_config.json")
    train_summary = os.path.join(lora_dir, "train_summary.json")

    assert os.path.exists(adapter_weights), "Missing adapter_model.safetensors"
    assert os.path.exists(adapter_config), "Missing adapter_config.json"
    assert os.path.exists(train_summary), "Missing train_summary.json"

    print(f"Adapter weights: {adapter_weights} ({os.path.getsize(adapter_weights) / (1024*1024):.2f} MB)")
    with open(train_summary, "r", encoding="utf-8") as f:
        summary_data = json.load(f)
    print("Train Summary Data:", json.dumps(summary_data, indent=2))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\nUsing device: {device}")

    # Load tokenizer & SNAC
    print("Loading Tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(base_model_path)
    print("Loading SNAC 24kHz...")
    snac = SNAC.from_pretrained("hubertsiuzdak/snac_24khz").eval().to(device)

    # Sentences to test
    test_cases = [
        {
            "id": "s1_bookish",
            "style": "bookish",
            "text": "ನಾನು ಪ್ರತಿದಿನ ಬೆಳಿಗ್ಗೆ ಎದ್ದು ವ್ಯಾಯಾಮ ಮಾಡುತ್ತೇನೆ ಮತ್ತು ಕಾಲೇಜಿಗೆ ಹೋಗುತ್ತೇನೆ.",
            "seed": 42
        },
        {
            "id": "s2_colloquial",
            "style": "colloquial",
            "text": "ನಾನು ದಿನಾ ಬೆಳಿಗ್ಗೆ ಎದ್ದು ಎಕ್ಸರ್‌ಸೈಸ್ ಮಾಡ್ತೀನಿ, ಆಮೇಲೆ ಕಾಲೇಜಿಗೆ ಹೋಗ್ತೀನಿ.",
            "seed": 42
        }
    ]

    voices = [
        {"name": "kn_female", "prompt_speaker": "Kannada (Female)"},
        {"name": "kn_male", "prompt_speaker": "Kannada (Male)"}
    ]

    results = []

    # 1. Generate Baseline Samples
    print("\nLoading Base Svara-TTS model...")
    base_model = AutoModelForCausalLM.from_pretrained(base_model_path, dtype=torch.bfloat16, device_map=device)
    base_model.eval()

    print("\n--- Generating 4 Baseline Samples ---")
    for tc in test_cases:
        for vc in voices:
            prompt_speaker = vc["prompt_speaker"]
            voice_id = vc["name"]
            seed = tc["seed"]

            prompt_ids, prompt_str = encode_prompt(tokenizer, prompt_speaker, tc["text"])
            inp = torch.tensor([prompt_ids], dtype=torch.int64, device=device)

            # Fix seed
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
            np.random.seed(seed)

            t0 = time.time()
            with torch.no_grad():
                out = base_model.generate(
                    inp,
                    max_new_tokens=420,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.95,
                    repetition_penalty=1.1,
                    pad_token_id=128263,
                    eos_token_id=END_OF_SPEECH
                )
            latency = time.time() - t0

            gen_tokens = out[0, inp.shape[1]:].tolist()
            codes = tokens_to_snac_codes(gen_tokens)
            assert codes is not None, "Failed to decode SNAC codes"
            codes = [c.to(device) for c in codes]

            with torch.inference_mode():
                audio = snac.decode(codes)
            audio_np = audio.detach().cpu().squeeze().numpy()

            out_filename = f"baseline_{tc['id']}_{voice_id}.wav"
            out_path = os.path.join(output_dir, out_filename)
            sf.write(out_path, audio_np, 24000)

            acoustics = extract_acoustics(audio_np, 24000)
            rtf = round(latency / max(acoustics["duration"], 0.001), 3)

            rec = {
                "sample_id": len(results) + 1,
                "model_version": "baseline",
                "sentence_style": tc["style"],
                "sentence_text": tc["text"],
                "voice": voice_id,
                "prompt_speaker": prompt_speaker,
                "seed": seed,
                "output_path": os.path.abspath(out_path),
                "duration_sec": acoustics["duration"],
                "latency_sec": round(latency, 3),
                "rtf": rtf,
                "f0_mean": acoustics["f0_mean"],
                "f0_std": acoustics["f0_std"],
                "pause_ratio": acoustics["pause_ratio"]
            }
            results.append(rec)
            print(f"Generated [Baseline] {out_filename} (dur={acoustics['duration']}s, latency={latency:.2f}s, rtf={rtf})")

    # 2. Attach LoRA Adapter and Generate Fine-Tuned Samples
    print("\n--- Attaching LoRA Adapter from Checkpoint ---")
    lora_model = PeftModel.from_pretrained(base_model, lora_dir)
    lora_model.eval()
    print("LoRA Adapter successfully loaded into base model!")

    print("\n--- Generating 4 Fine-Tuned LoRA Samples ---")
    for tc in test_cases:
        for vc in voices:
            prompt_speaker = vc["prompt_speaker"]
            voice_id = vc["name"]
            seed = tc["seed"]

            prompt_ids, prompt_str = encode_prompt(tokenizer, prompt_speaker, tc["text"])
            inp = torch.tensor([prompt_ids], dtype=torch.int64, device=device)

            # Fix seed strictly matched with baseline
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
            np.random.seed(seed)

            t0 = time.time()
            with torch.no_grad():
                out = lora_model.generate(
                    inp,
                    max_new_tokens=420,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.95,
                    repetition_penalty=1.1,
                    pad_token_id=128263,
                    eos_token_id=END_OF_SPEECH
                )
            latency = time.time() - t0

            gen_tokens = out[0, inp.shape[1]:].tolist()
            codes = tokens_to_snac_codes(gen_tokens)
            assert codes is not None, "Failed to decode SNAC codes"
            codes = [c.to(device) for c in codes]

            with torch.inference_mode():
                audio = snac.decode(codes)
            audio_np = audio.detach().cpu().squeeze().numpy()

            out_filename = f"finetuned_{tc['id']}_{voice_id}.wav"
            out_path = os.path.join(output_dir, out_filename)
            sf.write(out_path, audio_np, 24000)

            acoustics = extract_acoustics(audio_np, 24000)
            rtf = round(latency / max(acoustics["duration"], 0.001), 3)

            rec = {
                "sample_id": len(results) + 1,
                "model_version": "finetuned_lora",
                "sentence_style": tc["style"],
                "sentence_text": tc["text"],
                "voice": voice_id,
                "prompt_speaker": prompt_speaker,
                "seed": seed,
                "output_path": os.path.abspath(out_path),
                "duration_sec": acoustics["duration"],
                "latency_sec": round(latency, 3),
                "rtf": rtf,
                "f0_mean": acoustics["f0_mean"],
                "f0_std": acoustics["f0_std"],
                "pause_ratio": acoustics["pause_ratio"]
            }
            results.append(rec)
            print(f"Generated [Fine-Tuned] {out_filename} (dur={acoustics['duration']}s, latency={latency:.2f}s, rtf={rtf})")

    # Save manifest CSV
    df = pd.DataFrame(results)
    df.to_csv(manifest_csv, index=False, encoding="utf-8")
    print(f"\nSaved CSV manifest with exactly {len(df)} samples to {manifest_csv}")

    print("\nSummary Table:")
    print(df[["sample_id", "model_version", "sentence_style", "voice", "seed", "duration_sec", "f0_mean", "f0_std", "pause_ratio"]])

if __name__ == "__main__":
    main()
