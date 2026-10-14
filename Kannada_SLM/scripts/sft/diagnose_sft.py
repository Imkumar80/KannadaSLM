"""
KannadaSLM — SFT Diagnostic Script
==================================

Checks:
1. Saved tokenizer and model vocabulary sizes
2. ChatML special-token registration and token IDs
3. Assistant-header matching inside a complete conversation
4. Encode/decode round-trip
5. Assistant-only label masking using the project collator
6. Basic saved-model configuration

Run from the repository root:
    python scripts/sft/diagnose_sft.py

Optional:
    python scripts/sft/diagnose_sft.py --model-path checkpoints/M1-100M-SFT/final
"""

from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

import torch
from transformers import AutoConfig, AutoTokenizer


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-path",
        default="checkpoints/M1-100M-SFT/final",
        help="Path to the saved SFT model and tokenizer",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=512,
        help="Maximum sequence length used for collator testing",
    )
    return parser.parse_args()


def section(title: str):
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def find_subsequences(sequence: list[int], pattern: list[int]) -> list[int]:
    if not pattern:
        return []

    return [
        i
        for i in range(len(sequence) - len(pattern) + 1)
        if sequence[i:i + len(pattern)] == pattern
    ]


def main():
    args = parse_args()
    model_path = Path(args.model_path)

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model path does not exist: {model_path.resolve()}"
        )

    section("1. Load saved tokenizer and model configuration")

    tokenizer = AutoTokenizer.from_pretrained(
        str(model_path),
        trust_remote_code=True,
    )
    config = AutoConfig.from_pretrained(
        str(model_path),
        trust_remote_code=True,
    )

    print("Model path:", model_path.resolve())
    print("Model type:", getattr(config, "model_type", None))
    print("Config vocabulary size:", getattr(config, "vocab_size", None))
    print("Tokenizer vocabulary size:", len(tokenizer))
    print("Tokenizer base vocabulary size:", tokenizer.vocab_size)
    print("EOS token:", repr(tokenizer.eos_token))
    print("EOS token ID:", tokenizer.eos_token_id)
    print("PAD token:", repr(tokenizer.pad_token))
    print("PAD token ID:", tokenizer.pad_token_id)
    print("BOS token:", repr(tokenizer.bos_token))
    print("BOS token ID:", tokenizer.bos_token_id)

    config_vocab_size = getattr(config, "vocab_size", None)

    if config_vocab_size is not None:
        if config_vocab_size != len(tokenizer):
            print(
                "WARNING: config.vocab_size != len(tokenizer). "
                "Investigate embedding sizes and saved tokenizer files."
            )
        else:
            print("PASS: config vocabulary size matches tokenizer length.")

    section("2. Inspect ChatML special tokens")

    special_tokens = ["<|im_start|>", "<|im_end|>"]

    for token in special_tokens:
        token_ids = tokenizer.encode(token, add_special_tokens=False)
        token_id = (
            token_ids[0]
            if len(token_ids) == 1
            else None
        )

        print(f"\nToken: {token}")
        print("Encoded IDs:", token_ids)
        print("Number of IDs:", len(token_ids))
        print("Registered as special:", token in tokenizer.all_special_tokens)

        if token_id is not None:
            print("Decoded token:", repr(tokenizer.convert_ids_to_tokens(token_id)))

        if len(token_ids) == 1 and token in tokenizer.all_special_tokens:
            print("PASS: registered as one special token.")
        else:
            print(
                "WARNING: token is not represented as one registered "
                "special token. Check the original tokenizer and training setup."
            )

    section("3. Check assistant-header token matching")

    header = "<|im_start|>assistant\n"
    header_ids = tokenizer.encode(header, add_special_tokens=False)

    print("Header:", repr(header))
    print("Header IDs:", header_ids)
    print("Header length:", len(header_ids))

    sample = (
        "<|im_start|>user\n"
        "ನಮಸ್ಕಾರ"
        "<|im_end|>\n"
        "<|im_start|>assistant\n"
        "ನಮಸ್ಕಾರ! ನಾನು ಸಹಾಯ ಮಾಡಬಹುದು."
        "<|im_end|>\n"
    )

    input_ids = tokenizer.encode(sample, add_special_tokens=False)
    header_positions = find_subsequences(input_ids, header_ids)

    print("Full sample token count:", len(input_ids))
    print("Assistant header positions:", header_positions)
    print(
        "Decoded full sample:",
        repr(tokenizer.decode(input_ids, skip_special_tokens=False)),
    )

    if header_positions:
        print("PASS: assistant header found in the encoded conversation.")
    else:
        print(
            "FAIL: assistant header could not be found. "
            "This may break assistant-only masking."
        )

    section("4. Check end-of-turn token matching")

    end_ids = tokenizer.encode(
        "<|im_end|>",
        add_special_tokens=False,
    )
    end_positions = find_subsequences(input_ids, end_ids)

    print("End-turn IDs:", end_ids)
    print("End-turn positions:", end_positions)

    if end_positions:
        print("PASS: end-of-turn token sequence found.")
    else:
        print("FAIL: end-of-turn token sequence not found.")

    section("5. Check encode/decode round-trip")

    decoded = tokenizer.decode(
        input_ids,
        skip_special_tokens=False,
    )

    print("Original:", repr(sample))
    print("Decoded: ", repr(decoded))

    if decoded == sample:
        print("PASS: exact round-trip.")
    else:
        print(
            "NOTE: decoded text differs from the original. "
            "Inspect whitespace and special-token handling."
        )

    section("6. Test project ChatML collator")

    collator_path = Path("scripts/sft/collator.py")

    if not collator_path.exists():
        print(f"SKIP: {collator_path} not found.")
        print("Run this script from the repository root.")
    else:
        # The import below assumes the project's scripts/sft directory
        # is importable when the script is run from the repository root.
        sys.path.insert(0, str(collator_path.parent.resolve()))

        try:
            from collator import ChatMLDataCollator

            collator = ChatMLDataCollator(
                tokenizer=tokenizer,
                max_length=args.max_length,
                strict=True,
            )

            messages = [
                {"role": "user", "content": "ನಮಸ್ಕಾರ"},
                {
                    "role": "assistant",
                    "content": "ನಮಸ್ಕಾರ! ನಾನು ಸಹಾಯ ಮಾಡಬಹುದು.",
                },
            ]

            batch = collator([{"messages": messages}])
            ids = batch["input_ids"][0]
            labels = batch["labels"][0]
            attention_mask = batch["attention_mask"][0]

            trainable = labels != -100
            trainable_ids = labels[trainable].tolist()

            print("Input tensor shape:", tuple(batch["input_ids"].shape))
            print("Attention-mask sum:", int(attention_mask.sum()))
            print("Trainable token count:", int(trainable.sum()))
            print(
                "Decoded trainable tokens:",
                repr(
                    tokenizer.decode(
                        trainable_ids,
                        skip_special_tokens=False,
                    )
                ),
            )

            print("\nFull token-by-token label inspection:")
            for token_id, label_id, attended in zip(
                ids.tolist(),
                labels.tolist(),
                attention_mask.tolist(),
            ):
                if not attended:
                    continue

                token_text = tokenizer.convert_ids_to_tokens(token_id)
                status = "TRAIN" if label_id != -100 else "MASK "
                print(
                    f"{status} | id={token_id:<8} "
                    f"token={token_text!r} "
                    f"label={label_id}"
                )

            if int(trainable.sum()) == 0:
                print("FAIL: no trainable assistant tokens.")
            else:
                print(
                    "\nPASS: collator generated trainable tokens. "
                    "Manually verify that only assistant content and "
                    "the intended end marker are trained."
                )

        except Exception as exc:
            print("FAIL: collator diagnostic raised an exception.")
            print(type(exc).__name__ + ":", exc)
            traceback.print_exc()

    section("7. Diagnostic complete")

    print(
        "These checks can reveal tokenization and masking problems, "
        "but they do not prove that SFT improved model quality."
    )
    print(
        "Next compare the Base, CPT, and SFT checkpoints on the same "
        "held-out Kannada prompts."
    )


if __name__ == "__main__":
    main()
