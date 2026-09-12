"""
Stage 4.4 - Quality and length filtering.

The Sangraha schema itself admits document length ranges from 1 to 291,000
characters -- this stage enforces sane bounds and drops documents that
aren't actually predominantly Kannada (garbled OCR, stray English-only
pages that slipped through language tagging, etc).

Filters applied, per doc Section 19's quality_score idea (kept simple and
transparent rather than a black-box score):
  - min_chars / max_chars length bounds
  - minimum Kannada-script character ratio (catches non-Kannada or badly
    garbled OCR pages)
  - minimum "unique word ratio" (catches degenerate repeated-word spam)

Usage:
    python scripts/filter_data.py
    python scripts/filter_data.py --min-chars 200 --min-kannada-ratio 0.6
"""

import argparse
import json
import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
IN_PATH = PROJECT_ROOT / "data" / "deduped" / "sangraha_kan.jsonl"
OUT_PATH = PROJECT_ROOT / "data" / "final" / "filtered.jsonl"
STATS_PATH = PROJECT_ROOT / "evaluations" / "corpus_stats" / "filter_stats.json"

KANNADA_RE = re.compile(r"[\u0C80-\u0CFF]")
NON_SPACE_RE = re.compile(r"\S")


def kannada_ratio(text: str) -> float:
    non_space_chars = NON_SPACE_RE.findall(text)
    if not non_space_chars:
        return 0.0
    kannada_chars = KANNADA_RE.findall(text)
    return len(kannada_chars) / len(non_space_chars)


def unique_word_ratio(text: str) -> float:
    words = text.split()
    if not words:
        return 0.0
    return len(set(words)) / len(words)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=str(IN_PATH))
    parser.add_argument("--output", default=str(OUT_PATH))
    parser.add_argument("--min-chars", type=int, default=200,
                         help="Drop documents shorter than this.")
    parser.add_argument("--max-chars", type=int, default=100_000,
                         help="Drop pathologically long documents.")
    parser.add_argument("--min-kannada-ratio", type=float, default=0.6,
                         help="Minimum fraction of non-space characters that must be Kannada script.")
    parser.add_argument("--min-unique-word-ratio", type=float, default=0.3,
                         help="Minimum fraction of unique words (catches repetition spam).")
    args = parser.parse_args()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n_in = 0
    drop_reasons = {"too_short": 0, "too_long": 0, "low_kannada_ratio": 0, "repetitive": 0}
    n_out = 0
    input_chars = 0
    output_chars = 0
    input_kannada_chars = 0
    output_kannada_chars = 0
    source_counts = {}

    with open(args.input, "r", encoding="utf-8") as fin, \
         open(out_path, "w", encoding="utf-8") as fout:
        for line in fin:
            n_in += 1
            doc = json.loads(line)
            text = doc["text"]
            n_chars = len(text)
            n_kannada = len(KANNADA_RE.findall(text))
            input_chars += n_chars
            input_kannada_chars += n_kannada

            if n_chars < args.min_chars:
                drop_reasons["too_short"] += 1
                continue
            if n_chars > args.max_chars:
                drop_reasons["too_long"] += 1
                continue
            if kannada_ratio(text) < args.min_kannada_ratio:
                drop_reasons["low_kannada_ratio"] += 1
                continue
            if unique_word_ratio(text) < args.min_unique_word_ratio:
                drop_reasons["repetitive"] += 1
                continue

            fout.write(json.dumps(doc, ensure_ascii=False) + "\n")
            n_out += 1
            output_chars += n_chars
            output_kannada_chars += n_kannada
            source = doc.get("source", "unknown")
            source_counts[source] = source_counts.get(source, 0) + 1

            if n_in % 100_000 == 0:
                print(f"  ... processed {n_in:,} docs")

    print(f"\nRead {n_in:,} docs, kept {n_out:,} ({n_out / n_in:.1%})")
    print("Drop reasons:", drop_reasons)
    print(f"Output: {out_path}")
    stats = {
        "source": "sangraha",
        "input_documents": n_in,
        "output_documents": n_out,
        "input_characters": input_chars,
        "output_characters": output_chars,
        "input_kannada_characters": input_kannada_chars,
        "output_kannada_characters": output_kannada_chars,
        "input_kannada_ratio": input_kannada_chars / input_chars if input_chars else 0,
        "output_kannada_ratio": output_kannada_chars / output_chars if output_chars else 0,
        "drop_reasons": drop_reasons,
        "source_counts": source_counts,
    }
    STATS_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATS_PATH.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Statistics: {STATS_PATH}")


if __name__ == "__main__":
    main()
