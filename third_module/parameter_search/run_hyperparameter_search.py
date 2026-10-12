import os
import sys
import json
import time
import shutil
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
PAD_TOKEN = 128263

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
    hit_eos = False
    for t in generated_tokens:
        if t in (END_OF_SPEECH, END_OF_TURN, 128001):
            hit_eos = True
            break
        tokens.append(t)
    num_frames = len(tokens) // 7
    if num_frames == 0:
        return None, hit_eos, 0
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
    return [codes_0, codes_1, codes_2], hit_eos, num_frames * 7

def extract_acoustics_and_quality(audio_np, sr=24000):
    duration = len(audio_np) / float(sr)
    if duration < 0.2:
        return {
            "duration": round(duration, 3),
            "f0_mean": np.nan, "f0_std": np.nan,
            "rms_mean": 0.0, "rms_std": 0.0,
            "internal_pause_ratio": np.nan,
            "quality_flag": "too_short"
        }

    rms = librosa.feature.rms(y=audio_np)[0]
    rms_mean = float(np.mean(rms))
    rms_std = float(np.std(rms))

    if rms_mean < 0.005:
        return {
            "duration": round(duration, 3),
            "f0_mean": np.nan, "f0_std": np.nan,
            "rms_mean": round(rms_mean, 5), "rms_std": round(rms_std, 5),
            "internal_pause_ratio": np.nan,
            "quality_flag": "near_silent"
        }

    # Trim leading and trailing dead silence before pause analysis
    trimmed_audio, _ = librosa.effects.trim(audio_np, top_db=25)
    trimmed_dur = len(trimmed_audio) / float(sr)
    if trimmed_dur > 0.3:
        intervals = librosa.effects.split(trimmed_audio, top_db=25)
        voiced_dur = sum((end - start) for start, end in intervals) / sr if len(intervals) > 0 else 0
        internal_pause_ratio = max(0.0, (trimmed_dur - voiced_dur) / max(trimmed_dur, 0.001))
    else:
        internal_pause_ratio = 0.0

    # Human-pitch clamped F0 estimation (50Hz to 500Hz)
    try:
        f0, voiced_flag, _ = librosa.pyin(audio_np, fmin=50, fmax=500, sr=sr)
        voiced_f0 = f0[voiced_flag & (f0 >= 50) & (f0 <= 500)]
        if len(voiced_f0) >= 15:
            f0_mean = round(float(np.mean(voiced_f0)), 2)
            f0_std = round(float(np.std(voiced_f0)), 2)
            quality_flag = "valid"
        else:
            f0_mean = np.nan
            f0_std = np.nan
            quality_flag = "unvoiced_or_squeak"
    except Exception:
        f0_mean, f0_std = np.nan, np.nan
        quality_flag = "pitch_calc_error"

    return {
        "duration": round(duration, 3),
        "f0_mean": f0_mean,
        "f0_std": f0_std,
        "rms_mean": round(rms_mean, 4),
        "rms_std": round(rms_std, 4),
        "internal_pause_ratio": round(internal_pause_ratio, 3) if not np.isnan(internal_pause_ratio) else np.nan,
        "quality_flag": quality_flag
    }

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    third_mod_dir = os.path.abspath(os.path.join(base_dir, ".."))
    search_audio_dir = os.path.join(base_dir, "search_audio")
    listening_pack_dir = os.path.join(base_dir, "listening_pack")
    seed_stability_dir = os.path.join(base_dir, "seed_stability_audio")

    os.makedirs(search_audio_dir, exist_ok=True)
    os.makedirs(listening_pack_dir, exist_ok=True)
    os.makedirs(seed_stability_dir, exist_ok=True)

    base_model_path = os.path.join(third_mod_dir, "model", "svara-tts-v1")
    lora_dir = os.path.join(third_mod_dir, "svara_kannada_lora")
    config_csv = os.path.join(base_dir, "search_configurations.csv")

    assert os.path.exists(config_csv), f"Missing {config_csv}"
    configs_df = pd.read_csv(config_csv)
    print(f"Loaded {len(configs_df)} configurations from {config_csv}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Target execution device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    tokenizer = AutoTokenizer.from_pretrained(base_model_path)
    snac = SNAC.from_pretrained("hubertsiuzdak/snac_24khz").eval().to(device)

    # 2 Colloquial test sentences
    test_sentences = [
        {
            "sentence_id": "sent1",
            "style": "colloquial_routine",
            "text": "ನಾನು ದಿನಾ ಬೆಳಿಗ್ಗೆ ಎದ್ದು ಎಕ್ಸರ್‌ಸೈಸ್ ಮಾಡ್ತೀನಿ, ಆಮೇಲೆ ಕಾಲೇಜಿಗೆ ಹೋಗ್ತೀನಿ.",
            "speaker_name": "Kannada (Female)",
            "voice_tag": "kn_female"
        },
        {
            "sentence_id": "sent2",
            "style": "colloquial_exclamation",
            "text": "ಎಕ್ಸಾಮ್ ರಿಸಲ್ಟ್ ಬಂತು ಕಣೋ, ನಾನು ಒಳ್ಳೆ ಮಾರ್ಕ್ಸ್ ತಗೊಂಡು ಪಾಸ್ ಆದೆ!",
            "speaker_name": "Kannada (Male)",
            "voice_tag": "kn_male"
        }
    ]

    print(f"\n=======================================================")
    print(f" Phase 6C: Controlled Hyperparameter Search (48 samples)")
    print(f" 12 Configs x 2 Sentences x 2 Models = 48 runs")
    print(f"=======================================================\n")

    # Load Base Model
    print("Loading Base Svara-TTS Model...")
    base_model = AutoModelForCausalLM.from_pretrained(base_model_path, dtype=torch.bfloat16, device_map=device)
    base_model.eval()

    # Load Fine-Tuned LoRA Model
    print("Loading Fine-Tuned LoRA Adapter...")
    lora_model = PeftModel.from_pretrained(base_model, lora_dir)
    lora_model.eval()
    print("Models ready.\n")

    models_to_test = [
        {"model_tag": "baseline", "model": base_model, "is_lora": False},
        {"model_tag": "finetuned", "model": lora_model, "is_lora": True}
    ]

    all_results = []
    run_idx = 0
    total_runs = len(configs_df) * len(test_sentences) * len(models_to_test)

    # Execution loop
    for c_idx, cfg in configs_df.iterrows():
        cid = cfg["config_id"]
        temp = float(cfg["temperature"])
        top_p = float(cfg["top_p"])
        rep_pen = float(cfg["repetition_penalty"])
        max_tokens = int(cfg["max_new_tokens"])
        seed = int(cfg["seed"])

        print(f"\n--- Running Config {cid} [T={temp}, P={top_p}, Rep={rep_pen}, MaxTok={max_tokens}] ---")

        for s in test_sentences:
            s_id = s["sentence_id"]
            text = s["text"]
            spk = s["speaker_name"]
            vtag = s["voice_tag"]

            prompt_ids, prompt_str = encode_prompt(tokenizer, spk, text)
            inp = torch.tensor([prompt_ids], dtype=torch.int64, device=device)

            for m_info in models_to_test:
                run_idx += 1
                mtag = m_info["model_tag"]
                m = m_info["model"]
                is_lora = m_info["is_lora"]

                # Strict seed matching
                torch.manual_seed(seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(seed)
                np.random.seed(seed)

                # Context management for base vs lora if using adapter
                t0 = time.time()
                with torch.no_grad():
                    if is_lora:
                        out = lora_model.generate(
                            inp,
                            max_new_tokens=max_tokens,
                            do_sample=True,
                            temperature=temp,
                            top_p=top_p,
                            repetition_penalty=rep_pen,
                            pad_token_id=PAD_TOKEN,
                            eos_token_id=END_OF_SPEECH
                        )
                    else:
                        with lora_model.disable_adapter():
                            out = base_model.generate(
                                inp,
                                max_new_tokens=max_tokens,
                                do_sample=True,
                                temperature=temp,
                                top_p=top_p,
                                repetition_penalty=rep_pen,
                                pad_token_id=PAD_TOKEN,
                                eos_token_id=END_OF_SPEECH
                            )
                latency = time.time() - t0

                gen_tokens = out[0, inp.shape[1]:].tolist()
                codes, hit_eos, num_audio_tokens = tokens_to_snac_codes(gen_tokens)

                if codes is not None:
                    codes = [c.to(device) for c in codes]
                    with torch.inference_mode():
                        audio = snac.decode(codes)
                    audio_np = audio.detach().cpu().squeeze().numpy()
                    filename = f"{cid}_{mtag}_{s_id}_{vtag}.wav"
                    filepath = os.path.join(search_audio_dir, filename)
                    sf.write(filepath, audio_np, 24000)
                    ac = extract_acoustics_and_quality(audio_np, 24000)
                else:
                    audio_np = np.zeros(2400)
                    filename = f"{cid}_{mtag}_{s_id}_{vtag}_FAILED.wav"
                    filepath = os.path.join(search_audio_dir, filename)
                    sf.write(filepath, audio_np, 24000)
                    ac = {
                        "duration": 0.0, "f0_mean": np.nan, "f0_std": np.nan,
                        "rms_mean": 0.0, "rms_std": 0.0, "internal_pause_ratio": np.nan,
                        "quality_flag": "failed_decode"
                    }

                rtf = round(latency / max(ac["duration"], 0.001), 3)

                rec = {
                    "sample_id": run_idx,
                    "config_id": cid,
                    "model_version": mtag,
                    "sentence_id": s_id,
                    "sentence_style": s["style"],
                    "voice": vtag,
                    "speaker": spk,
                    "temperature": temp,
                    "top_p": top_p,
                    "repetition_penalty": rep_pen,
                    "max_new_tokens": max_tokens,
                    "seed": seed,
                    "tokens_generated": len(gen_tokens),
                    "audio_tokens_used": num_audio_tokens,
                    "natural_eos": hit_eos,
                    "duration_sec": ac["duration"],
                    "latency_sec": round(latency, 3),
                    "rtf": rtf,
                    "f0_mean": ac["f0_mean"],
                    "f0_std": ac["f0_std"],
                    "rms_mean": ac["rms_mean"],
                    "internal_pause_ratio": ac["internal_pause_ratio"],
                    "quality_flag": ac["quality_flag"],
                    "audio_filename": filename,
                    "audio_path": filepath
                }
                all_results.append(rec)
                print(f"[{run_idx:02d}/{total_runs}] {cid} | {mtag:9s} | {s_id} | EOS={str(hit_eos):5s} | Dur={ac['duration']:5.2f}s | Lat={latency:5.2f}s | RTF={rtf:4.2f} | Flag={ac['quality_flag']}")

    # Save all samples manifest
    manifest_csv = os.path.join(base_dir, "all_samples_manifest.csv")
    df_all = pd.DataFrame(all_results)
    df_all.to_csv(manifest_csv, index=False, encoding="utf-8")
    print(f"\nSaved all 48 samples manifest to {manifest_csv}")

    # =======================================================
    # Automatic Ranking Analysis
    # =======================================================
    print("\nComputing Objective Rankings across 12 configurations...")
    config_scores = []

    for cid in configs_df["config_id"].unique():
        cdf = df_all[df_all["config_id"] == cid]
        cfg_row = configs_df[configs_df["config_id"] == cid].iloc[0]

        eos_rate = float(cdf["natural_eos"].mean())
        valid_q_rate = float((cdf["quality_flag"] == "valid").mean())
        avg_dur = float(cdf["duration_sec"].mean())
        avg_rtf = float(cdf["rtf"].mean())
        avg_rms = float(cdf["rms_mean"].mean())

        # Fine-tuned specific metrics
        ft_df = cdf[cdf["model_version"] == "finetuned"]
        ft_eos = float(ft_df["natural_eos"].mean())
        ft_dur = float(ft_df["duration_sec"].mean())

        # Scoring System (0 to 100)
        # 1. Natural Termination (EOS): up to 35 pts
        eos_pts = eos_rate * 35.0

        # 2. Duration Appropriateness (colloquial sentence duration should be ~3.0s to 7.0s): up to 25 pts
        if 3.0 <= avg_dur <= 7.5:
            dur_pts = 25.0
        elif 2.0 <= avg_dur < 3.0 or 7.5 < avg_dur <= 10.0:
            dur_pts = 15.0
        else:
            dur_pts = 5.0 # runaway or prematurely cut off

        # 3. Audio Quality & Intelligibility: up to 20 pts
        # (valid pitch frames, healthy RMS > 0.01)
        q_pts = valid_q_rate * 15.0 + (5.0 if avg_rms >= 0.015 else 0.0)

        # 4. Latency / RTF efficiency: up to 10 pts
        rtf_pts = max(0.0, min(10.0, 10.0 * (3.0 / max(avg_rtf, 1.0))))

        # 5. Fine-Tuned Naturalness/Stability Bonus: up to 10 pts
        ft_bonus = (ft_eos * 5.0) + (5.0 if 3.0 <= ft_dur <= 7.0 else 2.0)

        total_score = round(eos_pts + dur_pts + q_pts + rtf_pts + ft_bonus, 2)

        config_scores.append({
            "config_id": cid,
            "composite_score": total_score,
            "eos_rate": round(eos_rate, 3),
            "finetuned_eos_rate": round(ft_eos, 3),
            "quality_valid_rate": round(valid_q_rate, 3),
            "avg_duration_sec": round(avg_dur, 2),
            "avg_rtf": round(avg_rtf, 2),
            "avg_rms_energy": round(avg_rms, 4),
            "temperature": cfg_row["temperature"],
            "top_p": cfg_row["top_p"],
            "repetition_penalty": cfg_row["repetition_penalty"],
            "max_new_tokens": cfg_row["max_new_tokens"],
            "description": cfg_row["description"]
        })

    ranked_df = pd.DataFrame(config_scores).sort_values("composite_score", ascending=False).reset_index(drop=True)
    ranked_df["rank"] = ranked_df.index + 1
    ranked_csv = os.path.join(base_dir, "ranked_results.csv")
    ranked_df.to_csv(ranked_csv, index=False, encoding="utf-8")
    print(f"Saved ranked results to {ranked_csv}")
    print("\nTop 5 Configurations:")
    print(ranked_df[["rank", "config_id", "composite_score", "eos_rate", "avg_duration_sec", "avg_rtf", "description"]].head(5))

    # =======================================================
    # Step 3: Manual Listening Pack (Top 3 Candidates)
    # =======================================================
    top3_cids = ranked_df["config_id"].head(3).tolist()
    print(f"\nTop 3 Finalists for Listening Pack: {top3_cids}")

    listening_pack_records = []
    for rank_idx, cid in enumerate(top3_cids, 1):
        c_samples = df_all[df_all["config_id"] == cid]
        for _, s_row in c_samples.iterrows():
            src_path = s_row["audio_path"]
            dest_filename = f"rank{rank_idx}_{cid}_{s_row['model_version']}_{s_row['sentence_id']}_{s_row['voice']}.wav"
            dest_path = os.path.join(listening_pack_dir, dest_filename)
            shutil.copy2(src_path, dest_path)

            listening_pack_records.append({
                "listening_rank": rank_idx,
                "config_id": cid,
                "model_version": s_row["model_version"],
                "sentence_id": s_row["sentence_id"],
                "sentence_style": s_row["sentence_style"],
                "voice": s_row["voice"],
                "sentence_text": s_row["sentence_style"],
                "duration_sec": s_row["duration_sec"],
                "natural_eos": s_row["natural_eos"],
                "temperature": s_row["temperature"],
                "top_p": s_row["top_p"],
                "repetition_penalty": s_row["repetition_penalty"],
                "listening_audio_file": dest_filename,
                "listening_path": dest_path
            })

    lp_df = pd.DataFrame(listening_pack_records)
    lp_manifest_csv = os.path.join(base_dir, "listening_pack_manifest.csv")
    lp_df.to_csv(lp_manifest_csv, index=False, encoding="utf-8")
    print(f"Created Listening Pack with exactly {len(lp_df)} samples in {listening_pack_dir}")

    # =======================================================
    # Step 4: Seed Stability Testing (Seeds 42, 123, 2026)
    # =======================================================
    print("\n--- Running Seed Stability on Top 3 Finalists (Seeds 123, 2026) ---")
    test_seeds = [123, 2026]
    seed_stability_records = []

    # First add seed 42 data from all_results
    for cid in top3_cids:
        for r in all_results:
            if r["config_id"] == cid:
                seed_stability_records.append(r)

    # Now run seeds 123 and 2026
    for cid in top3_cids:
        cfg = configs_df[configs_df["config_id"] == cid].iloc[0]
        temp = float(cfg["temperature"])
        top_p = float(cfg["top_p"])
        rep_pen = float(cfg["repetition_penalty"])
        max_tokens = int(cfg["max_new_tokens"])

        for seed in test_seeds:
            for s in test_sentences:
                s_id = s["sentence_id"]
                text = s["text"]
                spk = s["speaker_name"]
                vtag = s["voice_tag"]
                prompt_ids, _ = encode_prompt(tokenizer, spk, text)
                inp = torch.tensor([prompt_ids], dtype=torch.int64, device=device)

                for m_info in models_to_test:
                    mtag = m_info["model_tag"]
                    is_lora = m_info["is_lora"]

                    torch.manual_seed(seed)
                    if torch.cuda.is_available():
                        torch.cuda.manual_seed_all(seed)
                    np.random.seed(seed)

                    t0 = time.time()
                    with torch.no_grad():
                        if is_lora:
                            out = lora_model.generate(
                                inp,
                                max_new_tokens=max_tokens,
                                do_sample=True,
                                temperature=temp,
                                top_p=top_p,
                                repetition_penalty=rep_pen,
                                pad_token_id=PAD_TOKEN,
                                eos_token_id=END_OF_SPEECH
                            )
                        else:
                            with lora_model.disable_adapter():
                                out = base_model.generate(
                                    inp,
                                    max_new_tokens=max_tokens,
                                    do_sample=True,
                                    temperature=temp,
                                    top_p=top_p,
                                    repetition_penalty=rep_pen,
                                    pad_token_id=PAD_TOKEN,
                                    eos_token_id=END_OF_SPEECH
                                )
                    latency = time.time() - t0

                    gen_tokens = out[0, inp.shape[1]:].tolist()
                    codes, hit_eos, num_audio_tokens = tokens_to_snac_codes(gen_tokens)

                    if codes is not None:
                        codes = [c.to(device) for c in codes]
                        with torch.inference_mode():
                            audio = snac.decode(codes)
                        audio_np = audio.detach().cpu().squeeze().numpy()
                        filename = f"{cid}_seed{seed}_{mtag}_{s_id}_{vtag}.wav"
                        filepath = os.path.join(seed_stability_dir, filename)
                        sf.write(filepath, audio_np, 24000)
                        ac = extract_acoustics_and_quality(audio_np, 24000)
                    else:
                        ac = {"duration": 0.0, "f0_mean": np.nan, "f0_std": np.nan, "rms_mean": 0.0, "rms_std": 0.0, "internal_pause_ratio": np.nan, "quality_flag": "failed"}
                        filename = f"{cid}_seed{seed}_{mtag}_{s_id}_{vtag}_FAILED.wav"
                        filepath = os.path.join(seed_stability_dir, filename)

                    rtf = round(latency / max(ac["duration"], 0.001), 3)

                    seed_stability_records.append({
                        "config_id": cid,
                        "seed": seed,
                        "model_version": mtag,
                        "sentence_id": s_id,
                        "voice": vtag,
                        "temperature": temp,
                        "top_p": top_p,
                        "repetition_penalty": rep_pen,
                        "natural_eos": hit_eos,
                        "duration_sec": ac["duration"],
                        "latency_sec": round(latency, 3),
                        "rtf": rtf,
                        "quality_flag": ac["quality_flag"],
                        "audio_filename": filename
                    })
                    print(f"Seed {seed:4d} | {cid} | {mtag:9s} | {s_id} | EOS={str(hit_eos):5s} | Dur={ac['duration']:5.2f}s")

    seed_df = pd.DataFrame(seed_stability_records)
    seed_csv = os.path.join(base_dir, "seed_stability_results.csv")
    seed_df.to_csv(seed_csv, index=False, encoding="utf-8")
    print(f"Saved seed stability data to {seed_csv}")

    print("\nPhase 6C Parameter Search Execution Completed Successfully!")

if __name__ == "__main__":
    main()
