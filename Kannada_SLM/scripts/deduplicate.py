"""
Stage 4.3 - Deduplication.

Two passes, targeting the two duplicate patterns that actually matter here:

1. EXACT DOCUMENT DEDUP: drop documents whose full text (hash) we've seen
   before. Cheap, catches straightforward re-scrapes/mirrors.

2. LINE-LEVEL BOILERPLATE REMOVAL: the Sangraha sample showed the *same*
   sidebar text (e.g. "Don't Miss! - News ... - Technology ... - Finance...")
   repeated verbatim across many unrelated articles. This isn't duplicate
   documents, it's duplicate *lines within otherwise-unique documents* --
   classic site-template boilerplate. We count how many distinct documents
   each line appears in; any line appearing in more than --boilerplate-threshold
   documents is treated as template noise and stripped out (not the whole
   document, just that line). Documents that become too short after this are
   dropped by the next stage's length filter, not here.

This is a two-pass streaming approach (count first, then filter) so it stays
memory-reasonable even on large corpora.

Usage:
    python scripts/deduplicate.py
    python scripts/deduplicate.py --boilerplate-threshold 50
"""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
IN_PATH = PROJECT_ROOT / "data" / "cleaned" / "sangraha_kan.jsonl"
OUT_PATH = PROJECT_ROOT / "data" / "deduped" / "sangraha_kan.jsonl"


def doc_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=str(IN_PATH))
    parser.add_argument("--output", default=str(OUT_PATH))
    parser.add_argument(
        "--boilerplate-threshold", type=int, default=25,
        help="A line appearing in more than this many distinct documents "
             "is treated as site-template boilerplate and stripped."
    )
    parser.add_argument(
        "--min-line-len", type=int, default=20,
        help="Only lines at least this long are eligible for boilerplate "
             "detection (short lines like single words are too likely to "
             "collide by chance)."
    )
    args = parser.parse_args()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # --- Pass 1: count line frequency (in how many distinct docs each line appears) ---
    print("Pass 1/2: counting line frequencies across documents ...")
    line_doc_counts = Counter()
    n_docs = 0
    with open(args.input, "r", encoding="utf-8") as f:
        for line in f:
            doc = json.loads(line)
            n_docs += 1
            seen_lines_this_doc = set()
            for text_line in doc["text"].split("\n"):
                text_line = text_line.strip()
                if len(text_line) < args.min_line_len:
                    continue
                seen_lines_this_doc.add(text_line)
            for text_line in seen_lines_this_doc:
                line_doc_counts[text_line] += 1
            if n_docs % 100_000 == 0:
                print(f"  ... counted {n_docs:,} docs")

    boilerplate_lines = {
        line for line, count in line_doc_counts.items()
        if count > args.boilerplate_threshold
    }
    print(f"Identified {len(boilerplate_lines):,} boilerplate lines "
          f"(appearing in >{args.boilerplate_threshold} documents).")

    # --- Pass 2: exact-doc dedup + boilerplate line stripping ---
    print("\nPass 2/2: removing exact duplicates and boilerplate lines ...")
    seen_hashes = set()
    n_in, n_out, n_exact_dupes, n_dropped_empty = 0, 0, 0, 0

    with open(args.input, "r", encoding="utf-8") as fin, \
         open(out_path, "w", encoding="utf-8") as fout:
        for line in fin:
            n_in += 1
            doc = json.loads(line)

            h = doc_hash(doc["text"])
            if h in seen_hashes:
                n_exact_dupes += 1
                continue
            seen_hashes.add(h)

            kept_lines = [
                text_line for text_line in doc["text"].split("\n")
                if text_line.strip() not in boilerplate_lines
            ]
            new_text = "\n".join(kept_lines).strip()

            if not new_text:
                n_dropped_empty += 1
                continue

            doc["text"] = new_text
            fout.write(json.dumps(doc, ensure_ascii=False) + "\n")
            n_out += 1

            if n_in % 100_000 == 0:
                print(f"  ... processed {n_in:,} docs")

    print(f"\nRead {n_in:,} docs")
    print(f"  - {n_exact_dupes:,} exact duplicates removed")
    print(f"  - {n_dropped_empty:,} became empty after boilerplate stripping, dropped")
    print(f"  - {n_out:,} docs written -> {out_path}")


if __name__ == "__main__":
    main()
