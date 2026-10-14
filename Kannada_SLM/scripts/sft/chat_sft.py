import os
import sys

# Windows UTF-8 and OpenMP workarounds
sys.stdout.reconfigure(encoding="utf-8")
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_PATH = "checkpoints/M1-100M-SFT/final"

def main():
    print(f"Loading SFT model from {MODEL_PATH}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    
    # Crucial ChatML stop tokens
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    eos_token_ids = [im_end_id]
    if tokenizer.eos_token_id is not None and tokenizer.eos_token_id != im_end_id:
        eos_token_ids.append(tokenizer.eos_token_id)

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
        device_map="auto",
        trust_remote_code=True
    ).eval()

    def generate_response(prompt_text, max_new_tokens=128, temperature=0.3, do_sample=False):
        # Match the exact SFT training format (pure user/assistant ChatML, no English system prompt)
        formatted_prompt = f"<|im_start|>user\n{prompt_text}<|im_end|>\n<|im_start|>assistant\n"
        inputs = tokenizer(formatted_prompt, return_tensors="pt").to(model.device)

        gen_kwargs = {
            "max_new_tokens": max_new_tokens,
            "eos_token_id": eos_token_ids,
            "pad_token_id": tokenizer.pad_token_id or tokenizer.eos_token_id,
            "repetition_penalty": 1.15,
        }
        if do_sample:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = 0.9
        else:
            gen_kwargs["do_sample"] = False

        with torch.no_grad():
            outputs = model.generate(**inputs, **gen_kwargs)

        generated_ids = outputs[0][inputs.input_ids.shape[1]:]
        # Remove trailing <|im_end|> if present
        decoded = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
        return decoded

    print("\n" + "="*50)
    print("M1-100M-SFT Kannada Chat Model Loaded Successfully!")
    print("Type your prompt in Kannada or English. Type 'exit' to quit.")
    print("="*50 + "\n")

    test_prompts = [
        "ಕರ್ನಾಟಕದ ರಾಜಧಾನಿ ಯಾವುದು?",
        "ಮಳೆಗಾಲದ ಬಗ್ಗೆ ಎರಡು ಸಾಲುಗಳನ್ನು ಬರೆಯಿರಿ.",
        "ಭಾರತದ ಪ್ರಧಾನಿ ಯಾರು?",
    ]

    print("Running quick validation prompts (Greedy decoding):\n")
    for p in test_prompts:
        resp = generate_response(p, max_new_tokens=100, do_sample=False)
        print(f"User: {p}")
        print(f"Lumma: {resp}\n")

    while True:
        try:
            user_input = input("User > ")
            if not user_input.strip():
                continue
            if user_input.strip().lower() in ["exit", "quit"]:
                break

            response = generate_response(user_input, max_new_tokens=200, do_sample=True, temperature=0.3)
            print(f"\nLumma > {response}\n")
        except KeyboardInterrupt:
            break

if __name__ == "__main__":
    main()
