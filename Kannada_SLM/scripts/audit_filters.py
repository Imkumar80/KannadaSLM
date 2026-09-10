"""
Diagnostic - audit filter thresholds before committing to them.

filter_data.py's --min-kannada-ratio and --min-unique-word-ratio defaults
(0.6 / 0.3) were guesses, not measurements. This script runs a single pass
over the DEDUPED (pre-filter) corpus and reports, for a grid of candidate
thresholds, how many documents would survive -- so we can pick thresholds
based on actual data instead of intuition. It writes nothing; it's purely
informational.

Usage:
    python scripts/audit_filters.py
    python scripts/audit_filters.py --kannada-ratios 0.3,0.4,0.5,0.6,0.7
"""

import argparse
import json
import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
IN_PATH = PROJECT_ROOT / "data" / "deduped" / "sangraha_kan.jsonl"

KANNADA_RE = re.compile(r"[\u0C80-\u0CFF]")
NON_SPACE_RE = re.compile(r"\S")


def kannada_ratio(text: str) -> float:
    non_space_chars = NON_SPACE_RE.findall(text)
    if not non_space_chars:
        return 0.0
    return len(KANNADA_RE.findall(text)) / len(non_space_chars)


def unique_word_ratio(text: str) -> float:
    words = text.split()
    if not words:
        return 0.0
    return len(set(words)) / len(words)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=str(IN_PATH))
    parser.add_argument("--kannada-ratios", default="0.3,0.4,0.5,0.6,0.7",
                         help="Comma-separated candidate thresholds.")
    parser.add_argument("--word-ratios", default="0.2,0.3,0.4",
                         help="Comma-separated candidate thresholds.")
    parser.add_argument("--min-chars", type=int, default=200)
    parser.add_argument("--max-chars", type=int, default=100_000)
    parser.add_argument("--show-examples", type=int, default=3,
                         help="Print this many example docs that pass length "
                              "filtering but sit just below the highest "
                              "Kannada-ratio threshold, for manual inspection.")
    args = parser.parse_args()

    kannada_thresholds = [float(x) for x in args.kannada_ratios.split(",")]
    word_thresholds = [float(x) for x in args.word_ratios.split(",")]

    n_total = 0
    n_length_ok = 0
    kr_counts = {t: 0 for t in kannada_thresholds}
    wr_counts = {t: 0 for t in word_thresholds}
    borderline_examples = []

    print(f"Reading {args.input} ...")
    with open(args.input, "r", encoding="utf-8") as f:
        for line in f:
            doc = json.loads(line)
            text = doc["text"]
            n_total += 1
            n_chars = len(text)

            if n_chars < args.min_chars or n_chars > args.max_chars:
                continue
            n_length_ok += 1

            kr = kannada_ratio(text)
            wr = unique_word_ratio(text)

            for t in kannada_thresholds:
                if kr >= t:
                    kr_counts[t] += 1
            for t in word_thresholds:
                if wr >= t:
                    wr_counts[t] += 1

            # Collect examples that are Kannada-dominant but not overwhelmingly
            # so (likely legitimate code-mixed text, per the review's example)
            if 0.5 <= kr < max(kannada_thresholds) and len(borderline_examples) < args.show_examples:
                borderline_examples.append((round(kr, 2), text[:200]))

            if n_total % 200_000 == 0:
                print(f"  ... scanned {n_total:,} docs")

    print(f"\nTotal docs in deduped corpus: {n_total:,}")
    print(f"Pass length filter ({args.min_chars}-{args.max_chars} chars): "
          f"{n_length_ok:,} ({n_length_ok / n_total:.1%})\n")

    print("Kannada-ratio threshold -> docs surviving (of length-OK docs):")
    for t in kannada_thresholds:
        pct = kr_counts[t] / n_length_ok if n_length_ok else 0
        print(f"  >= {t:.2f}: {kr_counts[t]:,} ({pct:.1%})")

    print("\nUnique-word-ratio threshold -> docs surviving (of length-OK docs):")
    for t in word_thresholds:
        pct = wr_counts[t] / n_length_ok if n_length_ok else 0
        print(f"  >= {t:.2f}: {wr_counts[t]:,} ({pct:.1%})")

    if borderline_examples:
        print(f"\n{len(borderline_examples)} borderline example(s) "
              f"(kannada_ratio between 0.5 and {max(kannada_thresholds)}) "
              f"-- inspect whether these are legitimate code-mixed text "
              f"or actually low quality:")
        for kr, snippet in borderline_examples:
            print(f"\n  [kannada_ratio={kr}] {snippet}...")


if __name__ == "__main__":
    main()
