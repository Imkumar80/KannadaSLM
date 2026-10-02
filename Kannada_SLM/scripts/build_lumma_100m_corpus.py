"""
Build a fresh 100M-character Lumma CPT corpus with ZERO overlap with train_10m.jsonl.

Steps:
  1. Load doc_ids from train_10m.jsonl (the 3,517 docs already used)
  2. Load source pool from data/final/train.jsonl (376K docs)
  3. Exclude all 10M doc_ids from the pool
  4. Shuffle remaining docs (seed=42) and select until 100M char budget
  5. Validate zero overlap
  6. Save to data/cpt/train_100m_fresh.jsonl
  7. Save corpus stats JSON

Usage:
    python scripts/build_lumma_100m_corpus.py
    python scripts/build_lumma_100m_corpus.py --target-chars 100000000
"""

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_FINAL = PROJECT_ROOT / "data" / "final" / "train.jsonl"
TRAIN_10M = PROJECT_ROOT / "data" / "cpt" / "train_10m.jsonl"
OUTPUT = PROJECT_ROOT / "data" / "cpt" / "train_100m_fresh.jsonl"
STATS_DIR = PROJECT_ROOT / "evaluations" / "corpus_stats"

DEFAULT_TARGET_CHARS = 100_000_000  # 100M characters


def load_doc_ids(path: Path) -> set:
    """Load all doc_ids from a JSONL file."""
    ids = set()
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            doc = json.loads(line)
            ids.add(doc["doc_id"])
    return ids


def main():
    parser = argparse.ArgumentParser(
        description="Build fresh 100M-char corpus excluding 10M training data"
    )
    parser.add_argument(
        "--target-chars", type=int, default=DEFAULT_TARGET_CHARS,
        help="Target character budget (default: 100M)"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output", type=str, default=str(OUTPUT),
        help="Output JSONL path"
    )
    args = parser.parse_args()

    # Fix Windows terminal encoding
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    print("=" * 60)
    print("  Build Fresh 100M Corpus (No 10M Overlap)")
    print("=" * 60)

    # Step 1: Load excluded doc_ids
    print(f"\n>> Loading excluded doc_ids from {TRAIN_10M} ...")
    excluded_ids = load_doc_ids(TRAIN_10M)
    print(f"   Excluded doc_ids: {len(excluded_ids):,}")

    # Step 2: Load source pool
    print(f"\n>> Loading source pool from {DATA_FINAL} ...")
    print("   (This may take a minute for 376K docs...)")
    source_docs = []
    skipped_overlap = 0
    with open(DATA_FINAL, "r", encoding="utf-8") as f:
        for line in f:
            doc = json.loads(line)
            if doc["doc_id"] in excluded_ids:
                skipped_overlap += 1
                continue
            source_docs.append(doc)

    print(f"   Total source docs: {len(source_docs) + skipped_overlap:,}")
    print(f"   Skipped (overlap with 10M): {skipped_overlap:,}")
    print(f"   Available (fresh): {len(source_docs):,}")

    # Step 3: Shuffle
    print(f"\n>> Shuffling with seed={args.seed} ...")
    random.seed(args.seed)
    random.shuffle(source_docs)

    # Step 4: Select docs up to character budget
    print(f">> Selecting docs up to {args.target_chars:,} characters ...")
    selected = []
    total_chars = 0
    source_counts = Counter()

    for doc in source_docs:
        text = doc.get("text", "")
        doc_chars = len(text)
        if doc_chars == 0:
            continue
        selected.append(doc)
        total_chars += doc_chars
        source_counts[doc.get("source", "unknown")] += 1
        if total_chars >= args.target_chars:
            break

    print(f"   Selected: {len(selected):,} docs")
    print(f"   Total characters: {total_chars:,}")
    print(f"   Target was: {args.target_chars:,}")

    if total_chars < args.target_chars:
        print(f"   WARNING: Only {total_chars:,} chars available, "
              f"short of {args.target_chars:,} target!")

    # Step 5: Validate zero overlap
    print(f"\n>> Validating zero overlap with 10M data ...")
    selected_ids = {doc["doc_id"] for doc in selected}
    overlap = selected_ids & excluded_ids
    if overlap:
        print(f"   FATAL: Found {len(overlap)} overlapping doc_ids!")
        print(f"   First 5: {list(overlap)[:5]}")
        sys.exit(1)
    else:
        print(f"   PASSED: Zero overlap confirmed.")

    # Step 6: Save
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"\n>> Saving to {output_path} ...")
    with open(output_path, "w", encoding="utf-8") as f:
        for doc in selected:
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")

    file_size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"   File size: {file_size_mb:.1f} MB")

    # Step 7: Save corpus stats
    STATS_DIR.mkdir(parents=True, exist_ok=True)
    stats = {
        "corpus_name": "train_100m_fresh",
        "target_chars": args.target_chars,
        "actual_chars": total_chars,
        "num_docs": len(selected),
        "excluded_10m_docs": len(excluded_ids),
        "overlap_with_10m": len(overlap),
        "seed": args.seed,
        "source_distribution": dict(source_counts),
        "file_size_mb": round(file_size_mb, 2),
        "avg_chars_per_doc": round(total_chars / max(len(selected), 1), 1),
        "source_file": str(DATA_FINAL),
        "output_file": str(output_path),
    }

    stats_path = STATS_DIR / "lumma_100m_fresh_corpus_stats.json"
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(f"   Stats saved to {stats_path}")

    # Summary
    print(f"\n{'=' * 60}")
    print(f"  CORPUS READY")
    print(f"{'=' * 60}")
    print(f"  Docs:       {len(selected):,}")
    print(f"  Characters: {total_chars:,}")
    print(f"  File:       {output_path}")
    print(f"  Overlap:    ZERO (verified)")
    print(f"  Sources:")
    for src, count in sorted(source_counts.items(), key=lambda x: -x[1]):
        print(f"    {src}: {count:,} docs")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
