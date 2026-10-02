"""
Inference & Inspection Tool for M1-Lumma-100M (Kannada CPT Model).

Evaluates the raw CPT checkpoint across:
  1. Pure Sentence Continuations (prefix completion)
  2. In-Context / Few-Shot QA
  3. Direct QA & Reasoning
  4. Conversational turns
  5. Interactive Mode (user can type any Kannada prompt)

Supports comparing:
  - Greedy decoding
  - Controlled Sampling (temperature=0.7, top_p=0.9, repetition_penalty=1.15)
"""

import argparse
import sys
import time
from pathlib import Path

# Ensure UTF-8 output on Windows console
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_MODEL = PROJECT_ROOT / "checkpoints" / "lumma" / "M1-Lumma-100M"

BENCHMARK_PROMPTS = [
    {
        "category": "Prefix Continuation (Natural CPT Task)",
        "prompts": [
            ("ಕುವೆಂಪು", "ಕುವೆಂಪು ಅವರು ಕನ್ನಡದ ಪ್ರಸಿದ್ಧ"),
            ("ಕರ್ನಾಟಕ ರಾಜಧಾನಿ", "ಕರ್ನಾಟಕದ ರಾಜಧಾನಿ"),
            ("ಕನ್ನಡ ಭಾಷೆ", "ಕನ್ನಡ ಭಾಷೆಯು ಭಾರತದ ಅತ್ಯಂತ ಪ್ರಾಚೀನ"),
            ("ಬೆಂಗಳೂರು", "ಬೆಂಗಳೂರು ಕರ್ನಾಟಕ ರಾಜ್ಯದ ಒಂದು ದೊಡ್ಡ"),
            ("ಕಾವೇರಿ ನದಿ", "ಕಾವೇರಿ ನದಿಯು ಕರ್ನಾಟಕದಲ್ಲಿ ಹರಿಯುವ"),
        ],
    },
    {
        "category": "Few-Shot / In-Context QA",
        "prompts": [
            (
                "ರಾಜಧಾನಿ QA",
                "ಪ್ರಶ್ನೆ: ಭಾರತದ ರಾಜಧಾನಿ ಯಾವುದು?\nಉತ್ತರ: ನವದೆಹಲಿ.\n\nಪ್ರಶ್ನೆ: ಕರ್ನಾಟಕದ ರಾಜಧಾನಿ ಯಾವುದು?\nಉತ್ತರ:",
            ),
            (
                "ಪದದ ಅರ್ಥ QA",
                "ಪ್ರಶ್ನೆ: 'ಸೂರ್ಯ' ಪದದ ಅರ್ಥವೇನು?\nಉತ್ತರ: ರವಿ ಅಥವಾ ಭಾಸ್ಕರ.\n\nಪ್ರಶ್ನೆ: 'ಮಳೆ' ಪದದ ಅರ್ಥವೇನು?\nಉತ್ತರ:",
            ),
        ],
    },
    {
        "category": "Reasoning & Math Continuation",
        "prompts": [
            ("ಸರಳ ಲೆಕ್ಕ", "ರಮೇಶ್ ಬಳಿ 10 ಮಾವಿನಹಣ್ಣುಗಳಿವೆ. ಅವನು 3 ಹಣ್ಣುಗಳನ್ನು ಗೆಳೆಯನಿಗೆ ಕೊಟ್ಟರೆ, ಅವನ ಬಳಿ ಉಳಿಯುವ ಹಣ್ಣುಗಳ ಸಂಖ್ಯೆ"),
            ("ಗಣಿತ", "5 ಮತ್ತು 5 ನ್ನು ಕೂಡಿಸಿದರೆ ಬರುವ ಮೊತ್ತ"),
        ],
    },
    {
        "category": "Conversational & Code-Mixing",
        "prompts": [
            ("ಸಂಭಾಷಣೆ", "ನಮಸ್ಕಾರ, ನೀವು ಹೇಗಿದ್ದೀರಾ?"),
            ("ಕೋಡ್ ಮಿಕ್ಸಿಂಗ್", "ನಾಳೆ ನಮಗೆ project submit ಮಾಡಲು deadline ಇದೆ, ಆದ್ದರಿಂದ"),
        ],
    },
]


def load_model(model_path):
    print(f"Loading checkpoint from: {model_path} ...")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
        trust_remote_code=True,
    ).to(device)
    model.eval()

    print(f"Model loaded successfully on {device}! (Params: {model.num_parameters():,})")
    return model, tokenizer, device


def generate_text(model, tokenizer, prompt, device, max_new_tokens=60, do_sample=True, temperature=0.7, top_p=0.9, rep_penalty=1.15):
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature if do_sample else None,
            top_p=top_p if do_sample else None,
            repetition_penalty=rep_penalty,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    # Decode only the generated completion
    input_len = inputs["input_ids"].shape[1]
    completion = tokenizer.decode(output_ids[0][input_len:], skip_special_tokens=True).strip()
    return completion


def run_benchmark(model, tokenizer, device, max_new_tokens=60):
    print("\n" + "=" * 75)
    print("  M1-Lumma-100M CPT Inference Benchmark")
    print("=" * 75)

    for section in BENCHMARK_PROMPTS:
        category = section["category"]
        print(f"\n--- {category} ---")
        for label, prompt in section["prompts"]:
            print(f"\n[Test: {label}]")
            print(f"Prompt: {prompt}")

            # 1. Greedy (Repetition penalty 1.0)
            greedy_out = generate_text(
                model, tokenizer, prompt, device,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                rep_penalty=1.0,
            )
            print(f"  → Greedy (Raw Base):")
            print(f"    {greedy_out[:180]}{'...' if len(greedy_out) > 180 else ''}")

            # 2. Controlled Sampling (temp=0.7, top_p=0.9, rep_penalty=1.15)
            sampled_out = generate_text(
                model, tokenizer, prompt, device,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                rep_penalty=1.15,
            )
            print(f"  → Controlled Sampling (temp=0.7, top_p=0.9, rep_penalty=1.15):")
            print(f"    {sampled_out[:180]}{'...' if len(sampled_out) > 180 else ''}")


def run_interactive(model, tokenizer, device):
    print("\n" + "=" * 75)
    print("  M1-Lumma-100M Interactive Terminal (Kannada Voice Brain Test)")
    print("  Type your Kannada prompt below. Type 'exit' or 'quit' to stop.")
    print("=" * 75 + "\n")

    streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)

    while True:
        try:
            prompt = input("\nEnter Prompt > ").strip()
            if not prompt:
                continue
            if prompt.lower() in ("exit", "quit", "q"):
                print("Exiting interactive test.")
                break

            print("\nGenerating (streaming tokens) ...")
            inputs = tokenizer(prompt, return_tensors="pt").to(device)
            print("-" * 50)
            print(prompt, end="")
            with torch.no_grad():
                model.generate(
                    **inputs,
                    max_new_tokens=100,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.9,
                    repetition_penalty=1.15,
                    streamer=streamer,
                    pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                )
            print("-" * 50)
        except KeyboardInterrupt:
            print("\nExiting interactive test.")
            break


def main():
    parser = argparse.ArgumentParser(description="Test M1-Lumma-100M outputs")
    parser.add_argument("--model", default=str(DEFAULT_MODEL), help="Path to checkpoint")
    parser.add_argument("--interactive", action="store_true", help="Launch interactive prompt loop")
    parser.add_argument("--prompt", help="Single custom prompt to run")
    parser.add_argument("--max-new-tokens", type=int, default=60)
    args = parser.parse_args()

    model, tokenizer, device = load_model(args.model)

    if args.prompt:
        out = generate_text(model, tokenizer, args.prompt, device, max_new_tokens=args.max_new_tokens)
        print(f"\nPrompt: {args.prompt}")
        print(f"Generated: {out}")
    elif args.interactive:
        run_interactive(model, tokenizer, device)
    else:
        run_benchmark(model, tokenizer, device, max_new_tokens=args.max_new_tokens)


if __name__ == "__main__":
    main()
