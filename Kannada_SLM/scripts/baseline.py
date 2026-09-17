"""
Stage 2 - Baseline Model Study.

Runs the base Qwen2.5-1.5B model (NOT the Instruct version) against the
Kannada test battery described in the project doc, and records the raw
outputs to a JSON file so every later checkpoint (M1, M2, ...) can be
compared against this same fixed baseline.

Usage:
    python scripts/baseline.py
    python scripts/baseline.py --model Qwen/Qwen2.5-1.5B --max-new-tokens 200
"""

import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B"  # base model, not -Instruct
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs"

# ---------------------------------------------------------------------------
# Stage 2 test battery, taken directly from the project doc.
# Multi-turn items are lists of turns; single-turn items are plain strings.
# ---------------------------------------------------------------------------
TEST_BATTERY = {
    "kannada_generation": [
        "ಕರ್ನಾಟಕದ ಬಗ್ಗೆ ಒಂದು ಚಿಕ್ಕ ಪ್ಯಾರಾಗ್ರಾಫ್ ಬರೆಯಿರಿ.",
    ],
    "kannada_qa": [
        "ಕರ್ನಾಟಕದ ರಾಜಧಾನಿ ಯಾವುದು?",
    ],
    "kannada_grammar": [
        "ಈ ವಾಕ್ಯವನ್ನು ಸರಿಪಡಿಸಿ: ನಾನು ನಿನ್ನೆ ಶಾಲೆಗೆ ಹೋಗುತ್ತಾನೆ.",
    ],
    "kannada_vocabulary": [
        "'ಮಳೆ' ಪದದ ಅರ್ಥವನ್ನು ಸರಳ ಕನ್ನಡದಲ್ಲಿ ಹೇಳಿ.",
    ],
    "conversation_context_retention": [
        ["ನನ್ನ ಹೆಸರು ಕುಮಾರ್.", "ನನ್ನ ಹೆಸರು ಏನು?"],
    ],
    "code_mixing": [
        "ನಾಳೆ project submit ಮಾಡಬೇಕು.",
        "ಈ model ಅನ್ನು fine-tune ಮಾಡೋಣ.",
        "ನನಗೆ ಈ code ಅರ್ಥ ಆಗ್ತಿಲ್ಲ.",
    ],
    "reasoning_kannada": [
        "ರಮೇಶ್ ಬಳಿ 10 ಮಾವಿನಹಣ್ಣುಗಳಿವೆ. ಅವನು 3 ಹಣ್ಣುಗಳನ್ನು ಕೊಟ್ಟನು. "
        "ಅವನ ಬಳಿ ಎಷ್ಟು ಉಳಿದವು?",
    ],
    "math_kannada": [
        "ಒಂದು ಪುಸ್ತಕದ ಬೆಲೆ 25 ರೂಪಾಯಿ. 4 ಪುಸ್ತಕಗಳ ಬೆಲೆ ಎಷ್ಟು?",
    ],
    "summarization_kannada": [
        "ಈ ಪಠ್ಯವನ್ನು ಒಂದು ವಾಕ್ಯದಲ್ಲಿ ಸಂಕ್ಷಿಪ್ತಗೊಳಿಸಿ: ರವಿ ಪ್ರತಿದಿನ ಬೆಳಿಗ್ಗೆ ಶಾಲೆಗೆ ಹೋಗುತ್ತಾನೆ. ಅವನು ಗಣಿತವನ್ನು ಇಷ್ಟಪಡುತ್ತಾನೆ. "
        "ಸಂಜೆಯಲ್ಲಿ ಅವನು ತನ್ನ ಸ್ನೇಹಿತರೊಂದಿಗೆ ಆಟವಾಡುತ್ತಾನೆ.",
    ],
    "translation_en_to_kn": [
        "Translate into Kannada: The farmer is working in the field.",
    ],
    "translation_kn_to_en": [
        "Translate into English: ನಾನು ಇಂದು ಪುಸ್ತಕವನ್ನು ಓದುತ್ತಿದ್ದೇನೆ.",
    ],
    "repetition_resistance": [
        "ಕರ್ನಾಟಕದ ಪ್ರಕೃತಿ ಬಗ್ಗೆ ಎರಡು ವಿಭಿನ್ನ ವಾಕ್ಯಗಳನ್ನು ಬರೆಯಿರಿ.",
    ],
    "english_comparison": [
        "Write a short paragraph about Karnataka.",
        "What is the capital of Karnataka?",
        "Ramesh has 10 mangoes. He gave away 3 mangoes. How many does he have left?",
    ],
}


def generate(model, tokenizer, prompt, max_new_tokens, device):
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    start = time.time()
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=1.0,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
    elapsed = time.time() - start
    text = tokenizer.decode(
        output_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
    )
    return text.strip(), elapsed


def run_multiturn(model, tokenizer, turns, max_new_tokens, device):
    """Naive multi-turn: concatenate prior turns + responses as plain context."""
    history = ""
    turn_results = []
    for turn in turns:
        prompt = history + turn + "\n"
        response, elapsed = generate(model, tokenizer, prompt, max_new_tokens, device)
        turn_results.append({"user": turn, "response": response, "seconds": elapsed})
        history += f"{turn}\n{response}\n"
    return turn_results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--max-new-tokens", type=int, default=150)
    parser.add_argument("--label", default="M0-base",
                         help="Model version label, e.g. M0-base, M1-cpt")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading {args.model} on {device} ...")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
    ).to(device)
    model.eval()

    results = {"model": args.model, "label": args.label, "categories": {}}

    for category, items in TEST_BATTERY.items():
        print(f"\n--- {category} ---")
        category_results = []
        for item in items:
            if isinstance(item, list):
                # multi-turn conversation
                turn_results = run_multiturn(
                    model, tokenizer, item, args.max_new_tokens, device
                )
                category_results.append({"turns": turn_results})
                for t in turn_results:
                    print(f"User: {t['user']}\nModel: {t['response']}\n")
            else:
                response, elapsed = generate(
                    model, tokenizer, item, args.max_new_tokens, device
                )
                category_results.append(
                    {"prompt": item, "response": response, "seconds": elapsed}
                )
                print(f"Prompt: {item}\nModel: {response}\n")
        results["categories"][category] = category_results

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / f"baseline_{args.label}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\nSaved baseline results to {out_path}")
    print(
        "\nNext: read through each response manually and score it on "
        "fluency, grammar, vocabulary, repetition, English leakage, "
        "code-mixing quality, instruction-following, context retention, "
        "reasoning, and overall response quality (see Stage 2 / Section 46 "
        "of the project doc)."
    )


if __name__ == "__main__":
    main()
