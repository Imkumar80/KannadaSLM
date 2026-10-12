import sys
import torch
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

def encode_prompt(tokenizer, speaker_id, text):
    prompt_str = f"{speaker_id}: {text}"
    text_ids = tokenizer(prompt_str, add_special_tokens=False).input_ids
    
    # BOS_ID, START_OF_HUMAN_ID, AUDIO_TOKEN_ID, text_ids, END_OF_HUMAN_ID, END_OF_TURN_ID, START_OF_AI_ID, START_OF_SPEECH_ID
    prompt_ids = (
        [BOS_TOKEN, START_OF_HUMAN, AUDIO_TOKEN] +
        text_ids +
        [END_OF_HUMAN, END_OF_TURN, START_OF_AI, START_OF_SPEECH]
    )
    return prompt_ids

def tokens_to_snac_codes(generated_tokens):
    # Filter only audio tokens that fall within expected bands or stop at END_OF_SPEECH
    tokens = []
    for t in generated_tokens:
        if t in (END_OF_SPEECH, END_OF_TURN, 128001): # Stop tokens
            break
        tokens.append(t)
    
    # Needs to be a multiple of 7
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
    print("Loading models...")
    device = "cuda"
    tokenizer = AutoTokenizer.from_pretrained("model/svara-tts-v1")
    model = AutoModelForCausalLM.from_pretrained("model/svara-tts-v1", dtype=torch.bfloat16, device_map=device)
    snac = SNAC.from_pretrained("hubertsiuzdak/snac_24khz").eval().to(device)
    
    speaker_id = "Kannada (Female)"
    text = "ನಮಸ್ಕಾರ, ನೀವು ಹೇಗಿದ್ದೀರಿ?"
    
    prompt_ids = encode_prompt(tokenizer, speaker_id, text)
    input_tensor = torch.tensor([prompt_ids], dtype=torch.int64, device=device)
    
    print(f"Generating for prompt: '{speaker_id}: {text}' (prompt tokens: {len(prompt_ids)})")
    with torch.no_grad():
        outputs = model.generate(
            input_tensor,
            max_new_tokens=280, # ~40 frames (~0.4s)
            do_sample=True,
            temperature=0.7,
            top_p=0.95,
            pad_token_id=128263,
            eos_token_id=END_OF_SPEECH
        )
    
    generated_tokens = outputs[0, input_tensor.shape[1]:].tolist()
    print(f"Generated {len(generated_tokens)} audio tokens.")
    print("First 14 generated tokens:", generated_tokens[:14])
    
    codes = tokens_to_snac_codes(generated_tokens)
    if codes is not None:
        codes = [c.to(device) for c in codes]
        with torch.inference_mode():
            audio = snac.decode(codes)
        audio_np = audio.detach().cpu().squeeze().numpy()
        sf.write("test_output.wav", audio_np, 24000)
        print("Successfully generated and saved test_output.wav! Length:", len(audio_np)/24000, "sec")
    else:
        print("Failed to parse codes from generated tokens.")

if __name__ == "__main__":
    main()
