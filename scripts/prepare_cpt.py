"""
Stage 4.5 - Train/validation split + token-count measurement.

Splits the filtered corpus into train/validation, then tokenizes with the
actual Qwen2.5-1.5B tokenizer to report the REAL usable token count -- per
the doc's Section 22, this is an engineering measurement, not an assumption.

Validation set is held out by document (not by tokens) and is small --
its only job is tracking CPT loss, not serving as a big benchmark.

Usage:
    python scripts/prepare_cpt.py
    python scripts/prepare_cpt.py --val-fraction 0.01
"""

import argparse
import json
import random
from pathlib import Path

from transformers import AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
IN_PATH = PROJECT_ROOT / "data" / "final" / "filtered.jsonl"
TRAIN_OUT = PROJECT_ROOT / "data" / "final" / "train.jsonl"
VAL_OUT = PROJECT_ROOT / "data" / "final" / "validation.jsonl"

DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=str(IN_PATH))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--val-fraction", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--sample-for-token-count", type=int, default=200_000,
        help="Tokenize a random sample of this many docs to estimate total "
             "token count, instead of tokenizing every single document "
             "(which would be slow for a large corpus)."
    )
    args = parser.parse_args()

    random.seed(args.seed)

    print(f"Loading tokenizer: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    print(f"Reading {args.input} ...")
    docs = []
    with open(args.input, "r", encoding="utf-8") as f:
        for line in f:
            docs.append(json.loads(line))
    print(f"Loaded {len(docs):,} documents.")

    random.shuffle(docs)
    n_val = max(1, int(len(docs) * args.val_fraction))
    val_docs = docs[:n_val]
    train_docs = docs[n_val:]

    TRAIN_OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(TRAIN_OUT, "w", encoding="utf-8") as f:
        for doc in train_docs:
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")
    with open(VAL_OUT, "w", encoding="utf-8") as f:
        for doc in val_docs:
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")

    print(f"\nTrain: {len(train_docs):,} docs -> {TRAIN_OUT}")
    print(f"Validation: {len(val_docs):,} docs -> {VAL_OUT}")

    # --- Token count estimation ---
    sample_size = min(args.sample_for_token_count, len(train_docs))
    sample = random.sample(train_docs, sample_size)

    print(f"\nTokenizing a random sample of {sample_size:,} training docs "
          f"to estimate total token count ...")
    sample_chars = 0
    sample_tokens = 0
    for doc in sample:
        text = doc["text"]
        sample_chars += len(text)
        sample_tokens += len(tokenizer.encode(text, add_special_tokens=False))

    total_train_chars = sum(len(d["text"]) for d in train_docs)
    chars_per_token = sample_chars / sample_tokens if sample_tokens else float("nan")
    estimated_total_tokens = total_train_chars / chars_per_token if chars_per_token else 0

    print(f"\nSample: {sample_chars:,} chars -> {sample_tokens:,} tokens "
          f"({chars_per_token:.3f} chars/token)")
    print(f"Total train corpus: {total_train_chars:,} characters")
    print(f"Estimated total training tokens: ~{estimated_total_tokens:,.0f}")

    target = 50_000_000
    if estimated_total_tokens >= target:
        print(f"\nThis meets the {target:,}-token Stage 4 target "
              f"({estimated_total_tokens / target:.1f}x).")
    else:
        print(f"\nThis is BELOW the {target:,}-token target "
              f"({estimated_total_tokens / target:.1%} of target) -- "
              f"consider raising --max-chars in download_data.py and re-running "
              f"the pipeline, or relaxing filter_data.py thresholds.")

    # Type breakdown for a quick sanity check on register diversity
    type_counts = {}
    for doc in train_docs:
        t = doc.get("type", "unknown")
        type_counts[t] = type_counts.get(t, 0) + 1
    print("\nDocument type breakdown (train):", type_counts)


if __name__ == "__main__":
    main()
