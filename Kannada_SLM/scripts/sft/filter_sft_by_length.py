"""Drop SFT examples whose full conversation does not fit in --max-length tokens.

Why: train_sft.py truncates to --max-length. If a long prompt eats the whole
window, the assistant answer is cut off (strict masking crashes on zero
trainable tokens) or, worse, only partly fits and the model silently trains on
answers with no ending. Filtering by real token counts removes both cases.

Reads train_*.jsonl / val_*.jsonl from --input-dir and writes the kept rows to
--output-dir under the same file names. Use a DIFFERENT directory: train_sft.py
loads every train_*.jsonl in its data dir, so writing next to the originals
would load the data twice.

Assumes the ChatML layout used by the collator:
    <|im_start|>role\ncontent<|im_end|>\n
If the collator adds a system prompt or BOS/EOS, raise --reserve to cover it.

Example:
    python scripts/sft/filter_sft_by_length.py \
        --tokenizer-path checkpoints/M1-100M \
        --input-dir data/sft/final --output-dir data/sft/final_len \
        --max-length 2048
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

LOG = logging.getLogger("filter_sft_by_length")


def render(messages: list[dict]) -> str:
    return "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)


def count_tokens(tokenizer, texts: list[str], chunk: int = 1000) -> list[int]:
    counts: list[int] = []
    for i in range(0, len(texts), chunk):
        enc = tokenizer(texts[i:i + chunk], add_special_tokens=False)["input_ids"]
        counts.extend(len(ids) for ids in enc)
    return counts


def percentile(sorted_vals: list[int], p: float) -> int:
    if not sorted_vals:
        return 0
    return sorted_vals[min(len(sorted_vals) - 1, int(len(sorted_vals) * p))]


def process_file(tokenizer, path: Path, out_dir: Path, limit: int) -> dict:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    totals = count_tokens(tokenizer, [render(r["messages"]) for r in rows])
    kept = [r for r, n in zip(rows, totals) if n <= limit]

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / path.name, "w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    s = sorted(totals)
    stats = {
        "file": path.name,
        "rows": len(rows),
        "kept": len(kept),
        "dropped": len(rows) - len(kept),
        "tokens_p50": percentile(s, 0.50),
        "tokens_p90": percentile(s, 0.90),
        "tokens_p99": percentile(s, 0.99),
        "tokens_max": s[-1] if s else 0,
    }
    LOG.info("%s", stats)
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer-path", required=True)
    ap.add_argument("--input-dir", default="data/sft/final")
    ap.add_argument("--output-dir", default="data/sft/final_len")
    ap.add_argument("--max-length", type=int, default=1024,
                    help="must match --max-length passed to train_sft.py")
    ap.add_argument("--reserve", type=int, default=8,
                    help="tokens kept free for BOS/EOS/template overhead")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

    from transformers import AutoTokenizer

    in_dir, out_dir = Path(args.input_dir), Path(args.output_dir)
    if in_dir.resolve() == out_dir.resolve():
        raise SystemExit("--output-dir must differ from --input-dir")

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path, trust_remote_code=True)
    # Same special tokens train_sft.py adds, so each counts as one token.
    tokenizer.add_special_tokens({"additional_special_tokens": ["<|im_start|>", "<|im_end|>"]})

    files = sorted(list(in_dir.glob("train_*.jsonl")) + list(in_dir.glob("val_*.jsonl")))
    if not files:
        raise SystemExit(f"No train_*.jsonl / val_*.jsonl in {in_dir}")

    limit = args.max_length - args.reserve
    all_stats = [process_file(tokenizer, p, out_dir, limit) for p in files]

    with open(out_dir / "LENGTH_FILTER_REPORT.json", "w", encoding="utf-8") as f:
        json.dump({"max_length": args.max_length, "reserve": args.reserve, "files": all_stats},
                  f, indent=2)

    for s in all_stats:
        if s["rows"] and s["dropped"] / s["rows"] > 0.10:
            LOG.warning("%s: dropped %.0f%% of rows; consider a larger --max-length.",
                        s["file"], 100 * s["dropped"] / s["rows"])


if __name__ == "__main__":
    main()
