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
STATS_OUT = PROJECT_ROOT / "evaluations" / "corpus_stats" / "prepare_cpt_stats.json"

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
    parser.add_argument(
        "--exact-token-count", action="store_true",
        help="Tokenize every train and validation document for exact statistics."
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

    # --- Token count measurement ---
    sample_size = len(train_docs) if args.exact_token_count else min(args.sample_for_token_count, len(train_docs))
    sample = train_docs if args.exact_token_count else random.sample(train_docs, sample_size)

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
    estimated_total_tokens = sample_tokens if args.exact_token_count else total_train_chars / chars_per_token if chars_per_token else 0

    print(f"\nSample: {sample_chars:,} chars -> {sample_tokens:,} tokens "
          f"({chars_per_token:.3f} chars/token)")
    print(f"Total train corpus: {total_train_chars:,} characters")
    label = "Exact total" if args.exact_token_count else "Estimated total"
    print(f"{label} training tokens: ~{estimated_total_tokens:,.0f}")

    val_chars = sum(len(doc["text"]) for doc in val_docs)
    val_tokens = sum(
        len(tokenizer.encode(doc["text"], add_special_tokens=False))
        for doc in val_docs
    )
    source_counts = {}
    for doc in train_docs + val_docs:
        source = doc.get("source", "unknown")
        source_counts[source] = source_counts.get(source, 0) + 1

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
    stats = {
        "model": args.model,
        "source_counts": source_counts,
        "train_documents": len(train_docs),
        "validation_documents": len(val_docs),
        "train_characters": total_train_chars,
        "validation_characters": val_chars,
        "train_tokens": int(estimated_total_tokens),
        "validation_tokens": val_tokens,
        "train_characters_per_token": sample_chars / sample_tokens if sample_tokens else 0,
        "train_tokens_per_character": sample_tokens / sample_chars if sample_chars else 0,
        "exact_token_count": args.exact_token_count,
        "document_type_counts_train": type_counts,
        "seed": args.seed,
    }
    STATS_OUT.parent.mkdir(parents=True, exist_ok=True)
    STATS_OUT.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Corpus statistics: {STATS_OUT}")


if __name__ == "__main__":
    main()
