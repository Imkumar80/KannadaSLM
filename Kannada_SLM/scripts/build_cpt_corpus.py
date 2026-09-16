"""
Stage 4.6 - Select an exact token budget for the M1 CPT corpus.

prepare_cpt.py measures how many tokens the full filtered/deduped corpus
contains, but doesn't act on that number. This script does: it shuffles the
existing train split, tokenizes documents cumulatively with the real
tokenizer, and stops as soon as --target-tokens is reached -- giving us a
precisely-sized, controlled corpus for the M1 experiment rather than
"however much happened to survive filtering."

Run this AFTER prepare_cpt.py.

Usage:
    python scripts/build_cpt_corpus.py
    python scripts/build_cpt_corpus.py --target-tokens 50000000
"""

import argparse
import json
import random
from pathlib import Path

from transformers import AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TRAIN_IN = PROJECT_ROOT / "data" / "final" / "train.jsonl"
VAL_IN = PROJECT_ROOT / "data" / "final" / "validation.jsonl"
TRAIN_OUT = PROJECT_ROOT / "data" / "final" / "train_50M.jsonl"
VAL_OUT = PROJECT_ROOT / "data" / "final" / "validation_50M.jsonl"

DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B"


def select_by_token_budget(docs, tokenizer, target_tokens, label):
    random.shuffle(docs)
    selected = []
    total_tokens = 0
    for doc in docs:
        n_tokens = len(tokenizer.encode(doc["text"], add_special_tokens=False))
        selected.append(doc)
        total_tokens += n_tokens
        if total_tokens >= target_tokens:
            break
    print(f"{label}: selected {len(selected):,} docs, {total_tokens:,} tokens "
          f"(target was {target_tokens:,})")
    if total_tokens < target_tokens:
        print(f"  WARNING: ran out of documents before reaching the target. "
              f"Only {total_tokens:,} tokens available -- go back to "
              f"download_data.py and raise --max-chars.")
    return selected, total_tokens


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--target-tokens", type=int, default=50_000_000)
    parser.add_argument(
        "--target-val-tokens", type=int, default=1_000_000,
        help="Validation is for tracking CPT loss, not a big benchmark -- keep it small."
    )
    parser.add_argument(
        "--train-output", default=str(TRAIN_OUT),
        help="Output JSONL path for the selected training documents."
    )
    parser.add_argument(
        "--validation-output", default=str(VAL_OUT),
        help="Output JSONL path for the selected validation documents."
    )
    parser.add_argument(
        "--include-train-file",
        help=("Optional JSONL corpus to preserve at the beginning of the new "
              "training set. Its documents are included exactly once before "
              "new documents are sampled."),
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)

    print(f"Loading tokenizer: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    print(f"Reading {TRAIN_IN} ...")
    with open(TRAIN_IN, "r", encoding="utf-8") as f:
        train_docs = [json.loads(line) for line in f]
    print(f"Reading {VAL_IN} ...")
    with open(VAL_IN, "r", encoding="utf-8") as f:
        val_docs = [json.loads(line) for line in f]

    print(f"\nAvailable: {len(train_docs):,} train docs, {len(val_docs):,} val docs")

    selected_train = []
    selected_ids = set()
    train_tokens = 0
    if args.include_train_file:
        include_path = Path(args.include_train_file)
        if not include_path.exists():
            raise FileNotFoundError(f"Included training file does not exist: {include_path}")
        print(f"Reading preserved training subset {include_path} ...")
        with open(include_path, "r", encoding="utf-8") as f:
            for line in f:
                doc = json.loads(line)
                doc_id = doc["doc_id"]
                if doc_id not in selected_ids:
                    selected_train.append(doc)
                    selected_ids.add(doc_id)
                    train_tokens += len(tokenizer.encode(doc["text"], add_special_tokens=False))
        if train_tokens > args.target_tokens:
            raise ValueError(
                f"Included subset has {train_tokens:,} tokens, exceeding the "
                f"{args.target_tokens:,}-token target."
            )
        print(f"Preserved: {len(selected_train):,} docs, {train_tokens:,} tokens")

    random.shuffle(train_docs)
    for doc in train_docs:
        if doc["doc_id"] in selected_ids:
            continue
        selected_train.append(doc)
        selected_ids.add(doc["doc_id"])
        train_tokens += len(tokenizer.encode(doc["text"], add_special_tokens=False))
        if train_tokens >= args.target_tokens:
            break
    print(f"Train: selected {len(selected_train):,} docs, {train_tokens:,} tokens "
          f"(target was {args.target_tokens:,})")
    selected_val, val_tokens = select_by_token_budget(
        val_docs, tokenizer, args.target_val_tokens, "Validation"
    )

    train_out = Path(args.train_output)
    validation_out = Path(args.validation_output)
    train_out.parent.mkdir(parents=True, exist_ok=True)
    validation_out.parent.mkdir(parents=True, exist_ok=True)
    with open(train_out, "w", encoding="utf-8") as f:
        for doc in selected_train:
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")
    with open(validation_out, "w", encoding="utf-8") as f:
        for doc in selected_val:
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")

    print(f"\nFinal CPT corpus:")
    print(f"  Train: {train_out} ({train_tokens:,} tokens)")
    print(f"  Validation: {validation_out} ({val_tokens:,} tokens)")
    print(f"\nThis is the exact, controlled dataset to use for both the "
          f"M1 (original tokenizer) and M1-T (extended tokenizer) CPT runs "
          f"-- same documents, same token budget, only the tokenizer differs.")


if __name__ == "__main__":
    main()
