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
import argparse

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
        return {"f0_mean": 0, "f0_std": 0, "rms_mean": 0, "rms_std": 0, "pause_ratio": 0}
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model", type=str, default="model/svara-tts-v1")
    parser.add_argument("--lora_dir", type=str, default="./svara_kannada_lora")
    parser.add_argument("--test_data", type=str, default="phase1_sentences.json")
    parser.add_argument("--output_dir", type=str, default="./eval_output")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.output_dir, exist_ok=True)

    print(f"Loading Tokenizer from {args.base_model}...")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    print(f"Loading Base Model on {device}...")
    base_model = AutoModelForCausalLM.from_pretrained(args.base_model, dtype=torch.bfloat16, device_map=device)
    
    snac = SNAC.from_pretrained("hubertsiuzdak/snac_24khz").eval().to(device)

    with open(args.test_data, "r", encoding="utf-8") as f:
        sentences = json.load(f)

    # We evaluate both Base Model and LoRA Fine-Tuned Model on the test sentences
    models_to_eval = [
        {"name": "Base Svara-TTS v1", "model": base_model, "tag": "baseline"}
    ]
    if os.path.exists(os.path.join(args.lora_dir, "adapter_model.safetensors")):
        print(f"Loading LoRA weights from {args.lora_dir}...")
        lora_model = PeftModel.from_pretrained(base_model, args.lora_dir)
        models_to_eval.append({"name": "Fine-Tuned LoRA", "model": lora_model, "tag": "finetuned"})
    else:
        print(f"Note: LoRA weights not found at {args.lora_dir}. Evaluating baseline only.")

    results = []
    voices = ["Kannada (Female)", "Kannada (Male)"]

    for m_info in models_to_eval:
        m_name = m_info["name"]
        m_tag = m_info["tag"]
        m = m_info["model"]
        m.eval()
        print(f"\nEvaluating: {m_name}")

        for s in sentences:
            s_id = s["id"]
            s_type = s["type"]
            text = s["text"]

            for speaker in voices:
                prompt_ids, prompt_str = encode_prompt(tokenizer, speaker, text)
                inp = torch.tensor([prompt_ids], dtype=torch.int64, device=device)

                t0 = time.time()
                with torch.no_grad():
                    out = m.generate(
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

                if codes is not None:
                    codes = [c.to(device) for c in codes]
                    with torch.inference_mode():
                        audio = snac.decode(codes)
                    audio_np = audio.detach().cpu().squeeze().numpy()
                    audio_filename = f"{m_tag}_s{s_id}_{s_type}_{speaker.replace(' ', '_').replace('(', '').replace(')', '')}.wav"
                    audio_filepath = os.path.join(args.output_dir, audio_filename)
                    sf.write(audio_filepath, audio_np, 24000)

                    acoustics = extract_acoustics(audio_np, 24000)
                    rtf = round(latency / max(acoustics["duration"], 0.001), 3)

                    res = {
                        "model": m_name,
                        "model_tag": m_tag,
                        "sentence_id": s_id,
                        "sentence_type": s_type,
                        "speaker": speaker,
                        "text": text,
                        "audio_file": audio_filepath,
                        "latency_sec": round(latency, 3),
                        "rtf": rtf,
                        **acoustics
                    }
                    results.append(res)
                    print(f"  [{m_tag}] S{s_id} ({s_type}) {speaker}: {acoustics['duration']}s audio, RTF={rtf}, F0_std={acoustics['f0_std']}")

    res_df = pd.DataFrame(results)
    res_df.to_csv(os.path.join(args.output_dir, "eval_comparison_results.csv"), index=False, encoding="utf-8")
    print(f"\nSaved evaluation comparison to {os.path.join(args.output_dir, 'eval_comparison_results.csv')}")

if __name__ == "__main__":
    main()
