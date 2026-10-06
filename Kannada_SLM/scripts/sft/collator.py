"""
scripts/sft/collator.py

Robust, version-safe replacement for TRL's DataCollatorForCompletionOnlyLM.

WHY THIS EXISTS
----------------
The offset-mapping approach (tokenize the full concatenated string once, then
map character spans -> token spans) is the most common source of silent
"all labels == -100" bugs. It fails whenever:

  1. A BPE/byte-level merge spans the boundary between the prompt and the
     assistant segment (e.g. the token right after "<|im_start|>assistant\n"
     merges with the first character of the content), which shifts the
     offsets by a few characters and causes the boundary check
     `tok_start >= a_start` to silently exclude or include the wrong tokens.
  2. `return_offsets_mapping=True` is silently unsupported or behaves
     differently for a "slow" (non-Rust) tokenizer, degrading without error.
  3. Any whitespace/normalization difference between how you *constructed*
     the string and how the tokenizer *re-derives* offsets from it.

This collator sidesteps all of that by never reasoning about character
offsets at all. Instead it:

  - Tokenizes the whole chat *once* (so real BPE merges are respected --
    we never independently tokenize role headers and content and then
    naively concatenate token-id lists, which is its own silent-bug source
    because joint tokenization can merge across a boundary that independent
    tokenization would not).
  - Finds assistant spans by searching for the actual token-ID subsequence
    of the role header (e.g. the ids for "<|im_start|>assistant\n") inside
    the realized `input_ids`, then masks forward until the next end-of-turn
    token id.
  - Raises/warns loudly instead of failing silently if a conversation
    produces zero unmasked assistant tokens -- which is exactly the bug
    class this script is designed to prevent.

Compatible with any `transformers` version; does not depend on TRL.
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass, field
from typing import Any

import torch
from transformers import PreTrainedTokenizerBase

logger = logging.getLogger(__name__)


def _find_all_subsequences(haystack: list[int], needle: list[int]) -> list[int]:
    """Return start indices of every occurrence of `needle` inside `haystack`."""
    if not needle:
        return []
    n, m = len(haystack), len(needle)
    hits = []
    for i in range(n - m + 1):
        if haystack[i : i + m] == needle:
            hits.append(i)
    return hits


@dataclass
class ChatMLDataCollator:
    """
    Masks everything except assistant-turn tokens with -100, using token-ID
    matching instead of character-offset matching.

    Expects each example to have a "messages" key: a list of
    {"role": ..., "content": ...} dicts, exactly like the Hugging Face chat
    format. Roles are expected to be "system" / "user" / "assistant".

    Set `remove_unused_columns=False` in TrainingArguments when using this
    collator -- the Trainer will otherwise drop the "messages" column
    *before* it reaches here, because it isn't a model forward-signature
    argument, and you'll get a cryptic KeyError instead of a masking bug.
    """

    tokenizer: PreTrainedTokenizerBase
    max_length: int = 512
    assistant_role_header: str = "<|im_start|>assistant\n"
    end_turn_token: str = "<|im_end|>"
    # If True, a conversation that yields zero unmasked (trainable) tokens
    # raises instead of silently being skipped. Keep True during development;
    # you can flip to False once you trust your data pipeline, to avoid a
    # single malformed row crashing a long training run.
    strict: bool = True

    # populated in __post_init__, not passed by the caller
    _header_ids: list[int] = field(init=False, repr=False)
    _end_turn_id_seq: list[int] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.tokenizer.pad_token_id is None:
            if self.tokenizer.eos_token is not None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
                logger.warning(
                    "tokenizer.pad_token was None; set pad_token = eos_token (%s).",
                    self.tokenizer.eos_token,
                )
            else:
                raise ValueError(
                    "Tokenizer has no pad_token and no eos_token to fall back to. "
                    "Set tokenizer.pad_token explicitly before training."
                )

        # Token ids for the assistant role header, exactly as they'd appear
        # mid-sequence. add_special_tokens=False is important: we don't want
        # a BOS token injected into the middle of our search pattern.
        self._header_ids = self.tokenizer.encode(
            self.assistant_role_header, add_special_tokens=False
        )
        if not self._header_ids:
            raise ValueError(
                f"assistant_role_header {self.assistant_role_header!r} tokenized "
                "to an empty id sequence -- check the template string."
            )

        self._end_turn_id_seq = self.tokenizer.encode(
            self.end_turn_token, add_special_tokens=False
        )
        if not self._end_turn_id_seq:
            raise ValueError(
                f"end_turn_token {self.end_turn_token!r} tokenized to an empty "
                "id sequence -- check the template string."
            )

        # Warn (don't fail) if these aren't single-token sequences: the
        # subsequence search below still works correctly either way, this
        # is purely informational so you know your special tokens aren't
        # registered as atomic vocab entries.
        if len(self._end_turn_id_seq) > 1:
            warnings.warn(
                f"{self.end_turn_token!r} tokenizes to {len(self._end_turn_id_seq)} "
                "tokens, not 1. This is fine (subsequence search handles it), "
                "but usually indicates the token wasn't added to the tokenizer's "
                "special-tokens vocab. Double check tokenizer.add_special_tokens()."
            )

    def _build_example(self, messages: list[dict[str, str]]) -> dict[str, list[int]]:
        full_text = "".join(
            f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages
        )

        encoding = self.tokenizer(
            full_text,
            truncation=True,
            max_length=self.max_length,
            padding=False,
            return_attention_mask=True,
        )
        input_ids: list[int] = encoding["input_ids"]
        labels = [-100] * len(input_ids)

        header_starts = _find_all_subsequences(input_ids, self._header_ids)
        n_unmasked = 0

        for h_start in header_starts:
            content_start = h_start + len(self._header_ids)

            # Find the first end-turn token sequence at or after content_start.
            end_pos = None
            e_len = len(self._end_turn_id_seq)
            for i in range(content_start, len(input_ids) - e_len + 1):
                if input_ids[i : i + e_len] == self._end_turn_id_seq:
                    end_pos = i + e_len  # include the end-turn token itself
                    break

            if end_pos is None:
                # Truncation cut off the closing tag -- mask through the end
                # of the (truncated) sequence rather than dropping the turn.
                end_pos = len(input_ids)

            for idx in range(content_start, end_pos):
                labels[idx] = input_ids[idx]
                n_unmasked += 1

        if n_unmasked == 0:
            msg = (
                "A conversation produced ZERO unmasked assistant tokens -- "
                "this example would silently contribute no gradient signal. "
                f"messages={messages!r}"
            )
            if self.strict:
                raise ValueError(msg)
            else:
                warnings.warn(msg)

        return {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": encoding["attention_mask"],
        }

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        built = [self._build_example(f["messages"]) for f in features]

        pad_id = self.tokenizer.pad_token_id
        batch_input_ids = [torch.tensor(b["input_ids"], dtype=torch.long) for b in built]
        batch_labels = [torch.tensor(b["labels"], dtype=torch.long) for b in built]
        batch_attn = [torch.tensor(b["attention_mask"], dtype=torch.long) for b in built]

        input_ids = torch.nn.utils.rnn.pad_sequence(
            batch_input_ids, batch_first=True, padding_value=pad_id
        )
        labels = torch.nn.utils.rnn.pad_sequence(
            batch_labels, batch_first=True, padding_value=-100
        )
        attention_mask = torch.nn.utils.rnn.pad_sequence(
            batch_attn, batch_first=True, padding_value=0
        )

        return {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": attention_mask,
        }


def sanity_check(collator: ChatMLDataCollator, example_messages: list[dict[str, str]]) -> None:
    """
    Dev-time helper: builds one example, decodes the unmasked (label != -100)
    span, and prints it next to the original assistant content so you can
    visually confirm the masking boundary is exactly right before you launch
    a real run. Call this once per dataset schema change.
    """
    batch = collator([{"messages": example_messages}])
    input_ids = batch["input_ids"][0].tolist()
    labels = batch["labels"][0].tolist()

    unmasked_ids = [tid for tid, lab in zip(input_ids, labels) if lab != -100]
    decoded = collator.tokenizer.decode(unmasked_ids, skip_special_tokens=False)

    assistant_turns = [m["content"] for m in example_messages if m["role"] == "assistant"]

    print("=" * 60)
    print("DECODED UNMASKED (trainable) SPAN:")
    print(decoded)
    print("-" * 60)
    print("EXPECTED ASSISTANT CONTENT(S):")
    for t in assistant_turns:
        print(t)
    print("=" * 60)
