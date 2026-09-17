"""
Stage 4.1 - Download raw Kannada data.

Streams ai4bharat/sangraha (verified/kan split, CC-BY-4.0) and writes it to
a local JSONL file, one document per line: {"doc_id", "source", "type", "text"}.

We stop once we've collected --max-chars characters. This is intentionally
generous relative to the 50M+ token target -- a lot of this raw data will
be dropped in cleaning/dedup/filtering, so we want headroom.

Usage:
    python scripts/download_data.py
    python scripts/download_data.py --max-chars 800000000
"""

import argparse
import json
from pathlib import Path

from datasets import load_dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = PROJECT_ROOT / "data" / "raw" / "sangraha_kan.jsonl"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--max-chars", type=int, default=800_000_000,
        help="Stop after collecting roughly this many raw characters."
    )
    parser.add_argument(
        "--dataset", default="ai4bharat/sangraha",
        help="HF dataset repo."
    )
    parser.add_argument(
        "--data-dir", default="verified/kan",
        help="Sangraha subset/language, e.g. verified/kan, unverified/kan."
    )
    args = parser.parse_args()

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    print(f"Streaming {args.dataset} ({args.data_dir}) ...")
    loaded = load_dataset(args.dataset, data_dir=args.data_dir, streaming=True)
    # data_dir already narrows to one subset/language; this returns a dict
    # with a single split (conventionally "train") -- grab whichever key exists.
    if hasattr(loaded, "keys"):
        split_name = next(iter(loaded.keys()))
        ds = loaded[split_name]
        print(f"Using split: {split_name}")
    else:
        ds = loaded

    n_chars = 0
    n_docs = 0
    type_counts = {}

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        for example in ds:
            text = (example.get("text") or "").strip()
            if not text:
                continue
            doc = {
                "doc_id": example.get("doc_id", ""),
                "source": "sangraha",
                "type": example.get("type", "unknown"),
                "text": text,
            }
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")

            n_chars += len(text)
            n_docs += 1
            type_counts[doc["type"]] = type_counts.get(doc["type"], 0) + 1

            if n_docs % 50_000 == 0:
                print(f"  ... {n_docs:,} docs, {n_chars:,} chars so far")

            if n_chars >= args.max_chars:
                break

    print(f"\nCollected {n_docs:,} documents, {n_chars:,} characters -> {OUT_PATH}")
    print("Type breakdown:", type_counts)


if __name__ == "__main__":
    main()
