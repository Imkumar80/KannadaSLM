"""
Stage 3 - Tokenizer Study.

Measures how efficiently the Qwen tokenizer represents Kannada compared to
English, using the metrics listed in the project doc:

    English characters / token      Kannada characters / token
    English words / token           Kannada words / token
    Common Kannada words             Rare Kannada words
    Kannada + English code-mixing

The goal here is not to prove Kannada is "bad" — it's to measure, so that
later (after CPT) we can tell whether Kannada generation quality is limited
by tokenization efficiency, by insufficient training exposure, or both.

Usage:
    python scripts/tokenizer_analysis.py
    python scripts/tokenizer_analysis.py --model Qwen/Qwen2.5-1.5B
"""

import argparse
import json
from pathlib import Path

from transformers import AutoTokenizer

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs"

DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B"

# ---------------------------------------------------------------------------
# Sample sets. These are intentionally small and hand-picked so the results
# are easy to eyeball; a larger corpus-based measurement can come later once
# we have a real Kannada dataset assembled (Stage 4).
# ---------------------------------------------------------------------------

ENGLISH_SAMPLES = [
    "The capital of Karnataka is Bengaluru.",
    "I need to submit my project report tomorrow.",
    "This model needs to be fine-tuned on more data.",
    "She walked to the market to buy some vegetables.",
    "The weather today is pleasant and sunny.",
]

# A mix of common everyday words and less common / more formal words.
KANNADA_COMMON = [
    "ಕರ್ನಾಟಕದ ರಾಜಧಾನಿ ಬೆಂಗಳೂರು.",
    "ನಾನು ಮಾರುಕಟ್ಟೆಗೆ ಹೋಗಬೇಕು.",
    "ಇಂದು ಹವಾಮಾನ ಚೆನ್ನಾಗಿದೆ.",
    "ಅವಳು ಶಾಲೆಗೆ ಹೋಗುತ್ತಾಳೆ.",
    "ನಮಗೆ ಊಟ ಬೇಕು.",
]

KANNADA_RARE_OR_FORMAL = [
    "ಸಂವಿಧಾನಾತ್ಮಕ ಹಕ್ಕುಗಳನ್ನು ರಕ್ಷಿಸುವುದು ಸರ್ಕಾರದ ಕರ್ತವ್ಯವಾಗಿದೆ.",
    "ಭೌಗೋಳಿಕ ಪರಿಸ್ಥಿತಿಗಳು ಕೃಷಿಯ ಮೇಲೆ ಪ್ರಭಾವ ಬೀರುತ್ತವೆ.",
    "ನ್ಯಾಯಾಂಗ ವ್ಯವಸ್ಥೆಯ ಸ್ವಾತಂತ್ರ್ಯ ಪ್ರಜಾಪ್ರಭುತ್ವಕ್ಕೆ ಅತ್ಯಗತ್ಯ.",
]

KANNADA_ENGLISH_CODE_MIXED = [
    "ನಾಳೆ project submit ಮಾಡಬೇಕು.",
    "ಈ model ಅನ್ನು fine-tune ಮಾಡೋಣ.",
    "ನನಗೆ ಈ code ಅರ್ಥ ಆಗ್ತಿಲ್ಲ.",
    "meeting ಎಷ್ಟು ಗಂಟೆಗೆ ಇದೆ?",
]


def analyze(tokenizer, samples):
    """Return per-sample and aggregate char/token and word/token ratios."""
    per_sample = []
    total_chars = 0
    total_words = 0
    total_tokens = 0

    for text in samples:
        token_ids = tokenizer.encode(text, add_special_tokens=False)
        tokens = tokenizer.convert_ids_to_tokens(token_ids)
        n_chars = len(text)
        n_words = len(text.split())
        n_tokens = len(token_ids)

        per_sample.append(
            {
                "text": text,
                "n_chars": n_chars,
                "n_words": n_words,
                "n_tokens": n_tokens,
                "chars_per_token": round(n_chars / n_tokens, 3) if n_tokens else None,
                "words_per_token": round(n_words / n_tokens, 3) if n_tokens else None,
                "tokens": tokens,
            }
        )

        total_chars += n_chars
        total_words += n_words
        total_tokens += n_tokens

    aggregate = {
        "n_samples": len(samples),
        "total_chars": total_chars,
        "total_words": total_words,
        "total_tokens": total_tokens,
        "avg_chars_per_token": round(total_chars / total_tokens, 3) if total_tokens else None,
        "avg_words_per_token": round(total_words / total_tokens, 3) if total_tokens else None,
    }

    return {"per_sample": per_sample, "aggregate": aggregate}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    args = parser.parse_args()

    print(f"Loading tokenizer for {args.model} ...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    print(f"Vocab size: {tokenizer.vocab_size}\n")

    groups = {
        "english": ENGLISH_SAMPLES,
        "kannada_common": KANNADA_COMMON,
        "kannada_rare_formal": KANNADA_RARE_OR_FORMAL,
        "kannada_english_code_mixed": KANNADA_ENGLISH_CODE_MIXED,
    }

    results = {"model": args.model, "vocab_size": tokenizer.vocab_size, "groups": {}}

    for name, samples in groups.items():
        print(f"--- {name} ---")
        group_result = analyze(tokenizer, samples)
        results["groups"][name] = group_result

        agg = group_result["aggregate"]
        print(
            f"avg chars/token: {agg['avg_chars_per_token']}  "
            f"avg words/token: {agg['avg_words_per_token']}  "
            f"(n={agg['n_samples']} samples, {agg['total_tokens']} tokens total)"
        )
        # Show one worked example per group so it's easy to eyeball the split.
        example = group_result["per_sample"][0]
        print(f"  example: {example['text']}")
        print(f"  tokens : {example['tokens']}\n")

    # Headline comparison: English vs plain Kannada
    eng = results["groups"]["english"]["aggregate"]
    kan = results["groups"]["kannada_common"]["aggregate"]
    if eng["avg_chars_per_token"] and kan["avg_chars_per_token"]:
        ratio = round(eng["avg_chars_per_token"] / kan["avg_chars_per_token"], 2)
        print(
            f"Headline: English gets ~{ratio}x more characters per token than "
            f"Kannada with this tokenizer (higher chars/token = more efficient)."
        )
        results["headline_chars_per_token_ratio_en_to_kn"] = ratio

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / "tokenizer_analysis.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\nSaved full results to {out_path}")


if __name__ == "__main__":
    main()
    