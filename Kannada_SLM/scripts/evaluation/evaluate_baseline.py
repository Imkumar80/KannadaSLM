"""Evaluate a model checkpoint on the Kannada Eval v1 test battery.

Generates text for each prompt, computes automated quality and
efficiency metrics, and saves results as JSON.

Metrics:
  - Response length (characters, words)
  - Tokens per word (on the prompt — tokenizer efficiency)
  - Tokens per character (on the prompt)
  - Characters per token (on the prompt)
  - Kannada character ratio in generated output
  - N-gram repetition rate in generated output
  - Generation latency (seconds) and speed (tokens/second)
  - GPU memory allocated during generation (GB)

Usage:
    python scripts/evaluation/evaluate_baseline.py \\
        --model FrontiersMind/Lumma-0.6B-Base \\
        --label lumma-base \\
        --output evaluations/lumma/baseline_base_eval.json

    python scripts/evaluation/evaluate_baseline.py \\
        --model checkpoints/lumma/M1-Lumma-10M \\
        --label lumma-10m \\
        --output evaluations/lumma/m1_lumma_10m_eval.json
"""

import argparse
import json
import re
import time
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Allow running from project root or from scripts/evaluation/
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_battery import TEST_BATTERY


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
KANNADA_RE = re.compile(r"[\u0C80-\u0CFF]")
WORD_RE = re.compile(r"\S+")


def resolve_path(path_str):
    """Resolve a path relative to PROJECT_ROOT if not absolute."""
    p = Path(path_str)
    if p.is_absolute():
        return p
    return PROJECT_ROOT / p


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate a model on Kannada Eval v1"
    )
    parser.add_argument(
        "--model", required=True,
        help="HuggingFace model name or local checkpoint path"
    )
    parser.add_argument(
        "--label", default="model",
        help="Human-readable label for this evaluation run"
    )
    parser.add_argument(
        "--output", default=None,
        help="Output JSON path (default: evaluations/<label>_eval.json)"
    )
    parser.add_argument("--max-new-tokens", type=int, default=150)
    parser.add_argument(
        "--trust-remote-code", action="store_true",
        help="Pass trust_remote_code=True to AutoModel/AutoTokenizer"
    )
    return parser.parse_args()


def load_model(model_path, trust_remote_code, device):
    """Load model and tokenizer."""
    tokenizer = AutoTokenizer.from_pretrained(
        model_path, trust_remote_code=trust_remote_code
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
        trust_remote_code=trust_remote_code,
    )
    model.to(device)
    model.eval()
    return model, tokenizer


def generate(model, tokenizer, prompt, max_new_tokens, device):
    """Generate text and measure latency."""
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    input_len = inputs["input_ids"].shape[1]

    torch.cuda.reset_peak_memory_stats() if device == "cuda" else None

    start = time.time()
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=1.0,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
    elapsed = time.time() - start

    generated_ids = output_ids[0][input_len:]
    text = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

    peak_mem_gb = (
        torch.cuda.max_memory_allocated() / (1024 ** 3)
        if device == "cuda"
        else None
    )

    return {
        "text": text,
        "input_tokens": input_len,
        "output_tokens": len(generated_ids),
        "latency_seconds": round(elapsed, 4),
        "tokens_per_second": (
            round(len(generated_ids) / elapsed, 2) if elapsed > 0 else 0
        ),
        "peak_memory_gb": round(peak_mem_gb, 3) if peak_mem_gb else None,
    }


def run_multiturn(model, tokenizer, turns, max_new_tokens, device):
    """Run multi-turn conversation by concatenating context."""
    history = ""
    results = []
    for turn in turns:
        prompt = history + turn
        gen = generate(model, tokenizer, prompt, max_new_tokens, device)
        results.append({"turn": turn, **gen})
        history = prompt + " " + gen["text"] + " "
    return results


def compute_text_metrics(text):
    """Compute quality metrics on generated text."""
    chars = len(text)
    words = WORD_RE.findall(text)
    word_count = len(words)
    kannada_chars = len(KANNADA_RE.findall(text))
    kannada_ratio = kannada_chars / chars if chars > 0 else 0.0

    # Bigram repetition rate
    if len(words) >= 2:
        bigrams = [f"{words[i]} {words[i+1]}" for i in range(len(words) - 1)]
        bigram_counts = Counter(bigrams)
        repeated = sum(c - 1 for c in bigram_counts.values() if c > 1)
        repetition_rate = repeated / len(bigrams)
    else:
        repetition_rate = 0.0

    return {
        "char_count": chars,
        "word_count": word_count,
        "kannada_char_count": kannada_chars,
        "kannada_char_ratio": round(kannada_ratio, 4),
        "bigram_repetition_rate": round(repetition_rate, 4),
    }


def compute_tokenizer_metrics(tokenizer, text):
    """Compute tokenizer efficiency metrics on a text sample.

    Reports:
      - tokens_per_word: number of tokens / number of whitespace-delimited words
      - tokens_per_character: number of tokens / number of characters
      - characters_per_token: number of characters / number of tokens
    """
    tokens = tokenizer.tokenize(text)
    num_tokens = len(tokens)
    words = WORD_RE.findall(text)
    num_words = len(words)
    num_chars = len(text)

    return {
        "num_tokens": num_tokens,
        "num_words": num_words,
        "num_characters": num_chars,
        "tokens_per_word": round(num_tokens / num_words, 4) if num_words > 0 else None,
        "tokens_per_character": round(num_tokens / num_chars, 4) if num_chars > 0 else None,
        "characters_per_token": round(num_chars / num_tokens, 4) if num_tokens > 0 else None,
    }


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Resolve model path
    model_path = args.model
    resolved = Path(model_path)
    if not resolved.is_absolute():
        candidate = PROJECT_ROOT / resolved
        if candidate.exists():
            model_path = str(candidate)

    print(f"Loading model: {model_path}")
    print(f"Device: {device}")
    model, tokenizer = load_model(model_path, args.trust_remote_code, device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {total_params:,}")

    # --- Run evaluation ---
    results = {
        "metadata": {
            "model": args.model,
            "label": args.label,
            "max_new_tokens": args.max_new_tokens,
            "device": device,
            "total_parameters": total_params,
            "trust_remote_code": args.trust_remote_code,
        },
        "categories": {},
    }

    for category, prompts in TEST_BATTERY.items():
        print(f"\n--- {category} ---")
        category_results = []

        for prompt_item in prompts:
            # Multi-turn
            if isinstance(prompt_item, list):
                mt_results = run_multiturn(
                    model, tokenizer, prompt_item, args.max_new_tokens, device
                )
                for r in mt_results:
                    r["text_metrics"] = compute_text_metrics(r["text"])
                    r["tokenizer_metrics"] = compute_tokenizer_metrics(
                        tokenizer, r["turn"]
                    )
                    print(f"  Turn: {r['turn'][:40]}...")
                    print(f"    → {r['text'][:80]}...")
                category_results.append({"type": "multi_turn", "turns": mt_results})

            # Single-turn
            else:
                gen = generate(
                    model, tokenizer, prompt_item, args.max_new_tokens, device
                )
                gen["text_metrics"] = compute_text_metrics(gen["text"])
                gen["tokenizer_metrics"] = compute_tokenizer_metrics(
                    tokenizer, prompt_item
                )
                print(f"  Prompt: {prompt_item[:50]}...")
                print(f"    → {gen['text'][:80]}...")
                print(
                    f"    Latency: {gen['latency_seconds']}s, "
                    f"Speed: {gen['tokens_per_second']} tok/s, "
                    f"KN ratio: {gen['text_metrics']['kannada_char_ratio']}"
                )
                category_results.append({"type": "single_turn", **gen})

        results["categories"][category] = category_results

    # --- Aggregate tokenizer efficiency ---
    all_tok_metrics = []
    for cat_results in results["categories"].values():
        for item in cat_results:
            if item["type"] == "single_turn":
                all_tok_metrics.append(item["tokenizer_metrics"])
            elif item["type"] == "multi_turn":
                for turn in item["turns"]:
                    all_tok_metrics.append(turn["tokenizer_metrics"])

    valid_tpw = [m["tokens_per_word"] for m in all_tok_metrics if m["tokens_per_word"]]
    valid_tpc = [m["tokens_per_character"] for m in all_tok_metrics if m["tokens_per_character"]]
    valid_cpt = [m["characters_per_token"] for m in all_tok_metrics if m["characters_per_token"]]

    results["tokenizer_summary"] = {
        "mean_tokens_per_word": round(sum(valid_tpw) / len(valid_tpw), 4) if valid_tpw else None,
        "mean_tokens_per_character": round(sum(valid_tpc) / len(valid_tpc), 4) if valid_tpc else None,
        "mean_characters_per_token": round(sum(valid_cpt) / len(valid_cpt), 4) if valid_cpt else None,
        "num_prompts_measured": len(all_tok_metrics),
    }

    # --- Save ---
    if args.output:
        output_path = resolve_path(args.output)
    else:
        output_path = PROJECT_ROOT / "evaluations" / f"{args.label}_eval.json"

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
