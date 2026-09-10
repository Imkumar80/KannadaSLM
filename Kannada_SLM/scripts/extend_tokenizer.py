"""
Stage 3.5 - Extend Qwen's tokenizer with Kannada-aware tokens.

Mines genuinely-Kannada multi-character tokens out of the standalone
tokenizer trained by scripts/train_kannada_tokenizer.py, adds the most
useful ones to Qwen's original tokenizer, resizes the model's embedding
matrix, and initializes each new row as the MEAN of the embeddings the
ORIGINAL tokenizer would have used to represent that same string (its
byte-fallback decomposition). This gives every new token a sane starting
point instead of random noise, before any training happens.

Run scripts/train_kannada_tokenizer.py first.

Usage:
    python scripts/extend_tokenizer.py
    python scripts/extend_tokenizer.py --num-new-tokens 8000
"""

import argparse
import re
from pathlib import Path

import torch
from tokenizers import ByteLevelBPETokenizer
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
KANNADA_TOKENIZER_DIR = PROJECT_ROOT / "models" / "kannada_tokenizer"
OUT_DIR = PROJECT_ROOT / "models" / "vocab_extended"

DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B"

# Kannada Unicode block
KANNADA_RANGE = re.compile(r"[\u0C80-\u0CFF]")


def load_kannada_candidates(min_len: int):
    """Load the standalone Kannada tokenizer and return decoded token strings,
    ordered roughly by frequency (ascending training id, after the initial
    256-byte alphabet)."""
    vocab_file = str(KANNADA_TOKENIZER_DIR / "vocab.json")
    merges_file = str(KANNADA_TOKENIZER_DIR / "merges.txt")
    kn_tok = ByteLevelBPETokenizer(vocab_file, merges_file)

    vocab = kn_tok.get_vocab()  # token_string -> id (byte-level encoded strings)
    ordered = sorted(vocab.items(), key=lambda kv: kv[1])

    candidates = []
    for _, token_id in ordered:
        decoded = kn_tok.decode([token_id])
        if len(decoded) < min_len:
            continue
        if not KANNADA_RANGE.search(decoded):
            continue
        candidates.append(decoded)

    return candidates


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--num-new-tokens", type=int, default=8000)
    parser.add_argument(
        "--min-token-len", type=int, default=2,
        help="Minimum decoded character length to count as a real merge, not a raw byte."
    )
    args = parser.parse_args()

    print(f"Loading base tokenizer/model: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    original_tokenizer = AutoTokenizer.from_pretrained(args.model)  # untouched copy
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)

    old_vocab_size = len(tokenizer)
    print(f"Original vocab size: {old_vocab_size}")

    print("\nMining Kannada-aware candidate tokens from the standalone tokenizer ...")
    candidates = load_kannada_candidates(args.min_token_len)
    print(
        f"Found {len(candidates)} Kannada-script candidate tokens "
        f"(length >= {args.min_token_len} chars)."
    )

    existing_vocab = set(tokenizer.get_vocab().keys())
    seen = set()
    new_tokens = []
    for tok in candidates:
        if tok in existing_vocab or tok in seen:
            continue
        seen.add(tok)
        new_tokens.append(tok)
        if len(new_tokens) >= args.num_new_tokens:
            break

    print(f"Selected {len(new_tokens)} genuinely new tokens to add.")
    print("Examples:", new_tokens[:10])

    if not new_tokens:
        print("No new tokens found -- check that train_kannada_tokenizer.py ran "
              "successfully and produced models/kannada_tokenizer/.")
        return

    # --- Decompose each new token using the ORIGINAL (untouched) tokenizer,
    #     purely for embedding initialization. ---
    decompositions = {
        tok: original_tokenizer.encode(tok, add_special_tokens=False)
        for tok in new_tokens
    }

    # --- Add tokens and resize model ---
    num_added = tokenizer.add_tokens(new_tokens)
    print(f"\ntokenizer.add_tokens() added {num_added} tokens.")
    model.resize_token_embeddings(len(tokenizer))

    input_embeddings = model.get_input_embeddings().weight.data
    tied = bool(getattr(model.config, "tie_word_embeddings", False))
    output_embeddings = None
    if not tied:
        output_embeddings = model.get_output_embeddings().weight.data
    print(f"tie_word_embeddings: {tied}")

    print(
        "Initializing new embedding rows as the mean of each token's "
        "original byte-fallback decomposition ..."
    )
    skipped = 0
    with torch.no_grad():
        for tok in new_tokens:
            new_id = tokenizer.convert_tokens_to_ids(tok)
            old_ids = decompositions[tok]
            if not old_ids:
                skipped += 1
                continue
            mean_vec = input_embeddings[old_ids].mean(dim=0)
            input_embeddings[new_id] = mean_vec
            if output_embeddings is not None:
                mean_out = output_embeddings[old_ids].mean(dim=0)
                output_embeddings[new_id] = mean_out

    if skipped:
        print(f"(Skipped {skipped} tokens with empty decompositions -- left at default init.)")

    print(
        f"\nNew vocab size: {len(tokenizer)} "
        f"(was {old_vocab_size}, +{len(tokenizer) - old_vocab_size})"
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(str(OUT_DIR))
    model.save_pretrained(str(OUT_DIR))
    print(f"Saved extended tokenizer + model to {OUT_DIR}")

    # --- Quick before/after sanity check ---
    sample = "ಕರ್ನಾಟಕದ ರಾಜಧಾನಿ ಬೆಂಗಳೂರು."
    old_ids = original_tokenizer.encode(sample, add_special_tokens=False)
    new_ids = tokenizer.encode(sample, add_special_tokens=False)
    print(f"\nSanity check on: {sample}")
    print(f"  Old tokenizer: {len(old_ids)} tokens")
    print(f"  New tokenizer: {len(new_ids)} tokens")
    print(f"  New tokens used: {tokenizer.convert_ids_to_tokens(new_ids)}")


if __name__ == "__main__":
    main()
