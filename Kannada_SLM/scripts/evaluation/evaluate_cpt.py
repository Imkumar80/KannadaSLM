"""Compute cross-entropy loss and perplexity on validation_fixed.jsonl.

Uses a fixed held-out validation corpus so that loss comparisons are
directly meaningful across all models and checkpoints:

    Qwen Base       → validation_fixed
    Qwen 10M        → validation_fixed
    Qwen 100M       → validation_fixed
    Lumma Base      → validation_fixed
    Lumma 10M       → validation_fixed

Usage:
    python scripts/evaluation/evaluate_cpt.py \\
        --model FrontiersMind/Lumma-0.6B-Base \\
        --label lumma-base \\
        --output evaluations/lumma/baseline_base_loss.json

    python scripts/evaluation/evaluate_cpt.py \\
        --model checkpoints/lumma/M1-Lumma-10M \\
        --label lumma-10m \\
        --output evaluations/lumma/m1_lumma_10m_loss.json
"""

import argparse
import json
import math
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_VALIDATION = PROJECT_ROOT / "data" / "cpt" / "validation_fixed.jsonl"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compute validation loss and perplexity"
    )
    parser.add_argument(
        "--model", required=True,
        help="HuggingFace model name or local checkpoint path"
    )
    parser.add_argument("--label", default="model")
    parser.add_argument(
        "--validation-file", default=str(DEFAULT_VALIDATION),
        help="Path to the fixed validation JSONL"
    )
    parser.add_argument(
        "--output", default=None,
        help="Output JSON path"
    )
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument(
        "--trust-remote-code", action="store_true",
        help="Pass trust_remote_code=True"
    )
    return parser.parse_args()


def resolve_path(path_str):
    p = Path(path_str)
    if p.is_absolute():
        return p
    return PROJECT_ROOT / p


def load_validation_texts(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line)["text"] for line in f]


def compute_validation_loss(model, tokenizer, texts, device, max_length=1024):
    """Compute mean cross-entropy loss and perplexity over validation texts."""
    losses = []
    total_tokens = 0

    with torch.no_grad():
        for text in texts:
            token_ids = tokenizer.encode(text, add_special_tokens=False)
            for start in range(0, len(token_ids) - 1, max_length):
                chunk = token_ids[start : start + max_length]
                if len(chunk) < 2:
                    continue
                inputs = torch.tensor([chunk], device=device)
                result = model(input_ids=inputs, labels=inputs)
                loss_val = float(result.loss.detach().cpu())
                losses.append(loss_val)
                total_tokens += len(chunk)

    mean_loss = sum(losses) / len(losses) if losses else float("inf")
    return {
        "loss": round(mean_loss, 6),
        "perplexity": round(math.exp(mean_loss), 4) if mean_loss < 100 else float("inf"),
        "num_chunks": len(losses),
        "total_tokens_evaluated": total_tokens,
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

    val_path = resolve_path(args.validation_file)
    if not val_path.exists():
        raise FileNotFoundError(f"Validation file not found: {val_path}")

    print(f"Model:      {model_path}")
    print(f"Validation: {val_path}")
    print(f"Device:     {device}")

    tokenizer = AutoTokenizer.from_pretrained(
        model_path, trust_remote_code=args.trust_remote_code
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
        trust_remote_code=args.trust_remote_code,
    )
    model.to(device)
    model.eval()

    texts = load_validation_texts(val_path)
    print(f"Validation docs: {len(texts)}")

    start = time.time()
    metrics = compute_validation_loss(
        model, tokenizer, texts, device, args.max_length
    )
    elapsed = time.time() - start

    results = {
        "model": args.model,
        "label": args.label,
        "validation_file": str(val_path),
        "max_length": args.max_length,
        "device": device,
        "evaluation_time_seconds": round(elapsed, 2),
        **metrics,
    }

    print(f"\nLoss: {metrics['loss']}")
    print(f"Perplexity: {metrics['perplexity']}")
    print(f"Chunks evaluated: {metrics['num_chunks']}")
    print(f"Total tokens: {metrics['total_tokens_evaluated']}")
    print(f"Time: {elapsed:.1f}s")

    if args.output:
        output_path = resolve_path(args.output)
    else:
        output_path = PROJECT_ROOT / "evaluations" / f"{args.label}_loss.json"

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"Saved to {output_path}")


if __name__ == "__main__":
    main()
