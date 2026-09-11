"""
Stage 4.2 - Clean & normalize raw text.

Applies conservative, reversible cleanup per the doc's Section 18:
  - Unicode NFC normalization
  - strip zero-width characters
  - collapse repeated whitespace
  - collapse repeated punctuation runs (e.g. "...." -> "...")
  - strip stray leftover HTML entities/tags (rare in Sangraha but cheap to check)

Deliberately conservative: we do NOT touch actual Kannada linguistic content,
only formatting noise, per the doc's warning not to destroy meaningful
Kannada information at this stage.

Usage:
    python scripts/clean_data.py
"""

import argparse
import json
import re
import unicodedata
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
IN_PATH = PROJECT_ROOT / "data" / "raw" / "sangraha_kan.jsonl"
OUT_PATH = PROJECT_ROOT / "data" / "cleaned" / "sangraha_kan.jsonl"

ZERO_WIDTH_RE = re.compile(r"[\u200B-\u200D\uFEFF\u00AD]")
HTML_TAG_RE = re.compile(r"<[^>]+>")
HTML_ENTITY_RE = re.compile(r"&[a-zA-Z#0-9]+;")
MULTI_WHITESPACE_RE = re.compile(r"[ \t]{2,}")
MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
REPEATED_PUNCT_RE = re.compile(r"([.!?।,\-_=~*])\1{2,}")


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = ZERO_WIDTH_RE.sub("", text)
    text = HTML_TAG_RE.sub(" ", text)
    text = HTML_ENTITY_RE.sub(" ", text)
    text = REPEATED_PUNCT_RE.sub(r"\1\1", text)  # collapse runs to max 2
    text = MULTI_WHITESPACE_RE.sub(" ", text)
    text = MULTI_NEWLINE_RE.sub("\n\n", text)
    text = text.strip()
    return text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=str(IN_PATH))
    parser.add_argument("--output", default=str(OUT_PATH))
    args = parser.parse_args()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n_in, n_out, n_empty_after_clean = 0, 0, 0
    with open(args.input, "r", encoding="utf-8") as fin, \
         open(out_path, "w", encoding="utf-8") as fout:
        for line in fin:
            n_in += 1
            doc = json.loads(line)
            cleaned = clean_text(doc["text"])
            if not cleaned:
                n_empty_after_clean += 1
                continue
            doc["text"] = cleaned
            fout.write(json.dumps(doc, ensure_ascii=False) + "\n")
            n_out += 1
            if n_in % 100_000 == 0:
                print(f"  ... processed {n_in:,} docs")

    print(f"\nRead {n_in:,} docs, wrote {n_out:,} cleaned docs "
          f"({n_empty_after_clean:,} became empty and were dropped).")
    print(f"Output: {out_path}")


if __name__ == "__main__":
    main()
