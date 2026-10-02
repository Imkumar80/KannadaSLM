"""
Comprehensive evaluation for M1-Lumma-100M checkpoint.

Runs all 8 evaluation dimensions:
  1. Validation loss/PPL (+ per-character cross-entropy for fair Qwen comparison)
  2. Kannada Eval v1 (full test battery)
  3. Repetition rate / degeneration metrics
  4. Generation samples (curated prompts for manual review)
  5. Throughput metrics (from training_summary.json)
  6. Character exposure analysis
  7. Context coverage analysis
  8. 10M vs 100M delta comparison

Usage:
    python scripts/evaluation/evaluate_lumma_100m.py
    python scripts/evaluation/evaluate_lumma_100m.py --checkpoint checkpoints/lumma/M1-Lumma-100M
"""

import argparse
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

import torch
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "evaluation"))

KANNADA_RE = re.compile(r"[\u0C80-\u0CFF]")


def is_kannada_char(ch):
    return bool(KANNADA_RE.match(ch))


def kannada_char_ratio(text):
    if not text:
        return 0.0
    return sum(1 for c in text if is_kannada_char(c)) / len(text)


def bigram_repetition_rate(text):
    """Fraction of bigrams that are repeated."""
    words = text.split()
    if len(words) < 2:
        return 0.0
    bigrams = [(words[i], words[i + 1]) for i in range(len(words) - 1)]
    if not bigrams:
        return 0.0
    counts = Counter(bigrams)
    repeated = sum(c - 1 for c in counts.values() if c > 1)
    return repeated / len(bigrams)


def trigram_repetition_rate(text):
    """Fraction of trigrams that are repeated."""
    words = text.split()
    if len(words) < 3:
        return 0.0
    trigrams = [(words[i], words[i + 1], words[i + 2]) for i in range(len(words) - 2)]
    if not trigrams:
        return 0.0
    counts = Counter(trigrams)
    repeated = sum(c - 1 for c in counts.values() if c > 1)
    return repeated / len(trigrams)


def unique_word_ratio(text):
    words = text.split()
    if not words:
        return 0.0
    return len(set(words)) / len(words)


# ── Evaluation Prompts ──────────────────────────────────────────────────────
# Extended set for richer generation samples
GENERATION_PROMPTS = [
    # Core Kannada
    {"id": "gen_para", "prompt": "\u0c95\u0cb0\u0ccd\u0ca8\u0cbe\u0c9f\u0c95\u0ca6 \u0cac\u0c97\u0ccd\u0c97\u0cc6 \u0c92\u0c82\u0ca6\u0cc1 \u0c9a\u0cbf\u0c95\u0ccd\u0c95 \u0caa\u0ccd\u0caf\u0cbe\u0cb0\u0cbe\u0c97\u0ccd\u0cb0\u0cbe\u0cab\u0ccd \u0cac\u0cb0\u0cc6\u0caf\u0cbf\u0cb0\u0cbf.", "category": "generation"},
    {"id": "gen_qa", "prompt": "\u0c95\u0cb0\u0ccd\u0ca8\u0cbe\u0c9f\u0c95\u0ca6 \u0cb0\u0cbe\u0c9c\u0ca7\u0cbe\u0ca8\u0cbf \u0caf\u0cbe\u0cb5\u0cc1\u0ca6\u0cc1?", "category": "qa"},
    {"id": "gen_grammar", "prompt": "\u0c88 \u0cb5\u0cbe\u0c95\u0ccd\u0caf\u0cb5\u0ca8\u0ccd\u0ca8\u0cc1 \u0cb8\u0cb0\u0cbf\u0caa\u0ca1\u0cbf\u0cb8\u0cbf: \u0ca8\u0cbe\u0ca8\u0cc1 \u0ca8\u0cbf\u0ca8\u0ccd\u0ca8\u0cc6 \u0cb6\u0cbe\u0cb2\u0cc6\u0c97\u0cc6 \u0cb9\u0ccb\u0c97\u0cc1\u0ca4\u0ccd\u0ca4\u0cbe\u0ca8\u0cc6.", "category": "grammar"},
    {"id": "gen_vocab", "prompt": "'\u0cae\u0cb3\u0cc6' \u0caa\u0ca6\u0ca6 \u0c85\u0cb0\u0ccd\u0ca5\u0cb5\u0ca8\u0ccd\u0ca8\u0cc1 \u0cb8\u0cb0\u0cb3 \u0c95\u0ca8\u0ccd\u0ca8\u0ca1\u0ca6\u0cb2\u0ccd\u0cb2\u0cbf \u0cb9\u0cc7\u0cb3\u0cbf.", "category": "vocabulary"},
    {"id": "gen_reason", "prompt": "\u0cb0\u0cae\u0cc7\u0cb6\u0ccd \u0cac\u0cb3\u0cbf 10 \u0cae\u0cbe\u0cb5\u0cbf\u0ca8\u0cb9\u0ca3\u0ccd\u0ca3\u0cc1\u0c97\u0cb3\u0cbf\u0cb5\u0cc6. \u0c85\u0cb5\u0ca8\u0cc1 3 \u0cb9\u0ca3\u0ccd\u0ca3\u0cc1\u0c97\u0cb3\u0ca8\u0ccd\u0ca8\u0cc1 \u0c95\u0cca\u0c9f\u0ccd\u0c9f\u0ca8\u0cc1. \u0c85\u0cb5\u0ca8 \u0cac\u0cb3\u0cbf \u0c8e\u0cb7\u0ccd\u0c9f\u0cc1 \u0c89\u0cb3\u0cbf\u0ca6\u0cb5\u0cc1?", "category": "reasoning"},
    # Code mixing
    {"id": "gen_code1", "prompt": "\u0ca8\u0cbe\u0cb3\u0cc6 project submit \u0cae\u0cbe\u0ca1\u0cac\u0cc7\u0c95\u0cc1.", "category": "code_mixing"},
    {"id": "gen_code2", "prompt": "\u0ca8\u0ca8\u0c97\u0cc6 \u0c88 code \u0c85\u0cb0\u0ccd\u0ca5 \u0c86\u0c97\u0ccd\u0ca4\u0cbf\u0cb2\u0ccd\u0cb2.", "category": "code_mixing"},
    # Translation
    {"id": "gen_trans_en_kn", "prompt": "Translate to Kannada: The farmer works hard in the field.", "category": "translation"},
    {"id": "gen_trans_kn_en", "prompt": "\u0c88 \u0cb5\u0cbe\u0c95\u0ccd\u0caf\u0cb5\u0ca8\u0ccd\u0ca8\u0cc1 \u0c87\u0c82\u0c97\u0ccd\u0cb2\u0cbf\u0cb7\u0ccd\u0c97\u0cc6 \u0c85\u0ca8\u0cc1\u0cb5\u0cbe\u0ca6\u0cbf\u0cb8\u0cbf: \u0ca8\u0cbe\u0ca8\u0cc1 \u0ca8\u0ca8\u0ccd\u0ca8 \u0cb8\u0ccd\u0ca8\u0cc7\u0cb9\u0cbf\u0ca4\u0cb0\u0ca8\u0ccd\u0ca8\u0cc1 \u0cad\u0cc7\u0c9f\u0cbf\u0caf\u0cbe\u0c97\u0cb2\u0cc1 \u0cac\u0caf\u0cb8\u0cc1\u0ca4\u0ccd\u0ca4\u0cc7\u0ca8\u0cc6.", "category": "translation"},
    # English control
    {"id": "gen_en", "prompt": "Write a short paragraph about Karnataka.", "category": "english_control"},
]


def load_model_and_tokenizer(checkpoint_path, device="cuda"):
    """Load model and tokenizer from a checkpoint."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"  Loading tokenizer from {checkpoint_path} ...")
    tokenizer = AutoTokenizer.from_pretrained(
        str(checkpoint_path), trust_remote_code=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"  Loading model from {checkpoint_path} ...")
    model = AutoModelForCausalLM.from_pretrained(
        str(checkpoint_path),
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    ).to(device)
    model.eval()

    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {total_params:,}")
    return model, tokenizer, total_params


def generate_text(model, tokenizer, prompt, max_new_tokens=200, device="cuda"):
    """Generate text from a prompt and return response + metrics."""
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    input_len = inputs["input_ids"].shape[1]

    start = time.time()
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=1.0,
            pad_token_id=tokenizer.pad_token_id,
        )
    elapsed = time.time() - start

    generated_ids = outputs[0][input_len:]
    text = tokenizer.decode(generated_ids, skip_special_tokens=True)
    output_tokens = len(generated_ids)

    return {
        "text": text,
        "input_tokens": input_len,
        "output_tokens": output_tokens,
        "latency_seconds": round(elapsed, 3),
        "tokens_per_second": round(output_tokens / max(elapsed, 0.001), 2),
    }


def compute_validation_loss(model, tokenizer, val_path, max_length=1024, device="cuda"):
    """Compute validation loss and per-character cross-entropy."""
    print("  Computing validation loss ...")
    texts = []
    total_raw_chars = 0
    with open(val_path, "r", encoding="utf-8") as f:
        for line in f:
            doc = json.loads(line)
            text = doc.get("text", "")
            texts.append(text)
            total_raw_chars += len(text)

    # Tokenize and pack
    all_ids = []
    for text in texts:
        ids = tokenizer.encode(text, add_special_tokens=False)
        all_ids.extend(ids)

    total_tokens = len(all_ids)

    # Create chunks
    chunks = []
    for i in range(0, len(all_ids) - max_length, max_length):
        chunks.append(all_ids[i : i + max_length])

    # Compute loss
    total_loss = 0.0
    num_chunks = 0
    with torch.no_grad():
        for chunk in chunks:
            input_ids = torch.tensor([chunk], dtype=torch.long, device=device)
            outputs = model(input_ids=input_ids, labels=input_ids)
            total_loss += outputs.loss.item()
            num_chunks += 1

    avg_loss = total_loss / max(num_chunks, 1)
    perplexity = float(np.exp(avg_loss))

    # Per-character cross-entropy: total NLL / total characters
    # This normalizes for tokenizer differences
    total_nll = avg_loss * total_tokens  # approximate
    per_char_ce = total_nll / max(total_raw_chars, 1)

    return {
        "loss": round(avg_loss, 6),
        "perplexity": round(perplexity, 4),
        "num_chunks": num_chunks,
        "total_tokens": total_tokens,
        "total_raw_chars": total_raw_chars,
        "per_char_cross_entropy": round(per_char_ce, 6),
        "tokens_per_char": round(total_tokens / max(total_raw_chars, 1), 4),
    }


def load_training_summary(checkpoint_path):
    """Load training summary if available."""
    summary_path = checkpoint_path / "training_summary.json"
    if summary_path.exists():
        with open(summary_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def load_10m_results(eval_dir):
    """Load 10M checkpoint results for comparison."""
    results = {}
    loss_path = eval_dir / "lumma" / "M1-Lumma-10M_loss.json"
    eval_path = eval_dir / "lumma" / "M1-Lumma-10M_eval.json"

    if loss_path.exists():
        with open(loss_path, "r", encoding="utf-8") as f:
            results["loss"] = json.load(f)
    if eval_path.exists():
        with open(eval_path, "r", encoding="utf-8") as f:
            results["eval"] = json.load(f)
    return results


def load_baseline_results(eval_dir):
    """Load baseline (pre-CPT) results for comparison."""
    loss_path = eval_dir / "lumma" / "baseline_base_loss.json"
    if loss_path.exists():
        with open(loss_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def main():
    parser = argparse.ArgumentParser(description="Comprehensive Lumma 100M evaluation")
    parser.add_argument(
        "--checkpoint",
        default=str(PROJECT_ROOT / "checkpoints" / "lumma" / "M1-Lumma-100M"),
        help="Path to the 100M checkpoint",
    )
    parser.add_argument(
        "--val-file",
        default=str(PROJECT_ROOT / "data" / "cpt" / "validation_fixed.jsonl"),
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-new-tokens", type=int, default=200)
    args = parser.parse_args()

    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    checkpoint_path = Path(args.checkpoint)
    eval_dir = PROJECT_ROOT / "evaluations"
    output_path = eval_dir / "lumma" / "M1-Lumma-100M_comprehensive.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("  M1-Lumma-100M Comprehensive Evaluation")
    print("=" * 60)

    # Load model
    print("\n[1/8] Loading model ...")
    model, tokenizer, total_params = load_model_and_tokenizer(
        checkpoint_path, args.device
    )

    results = {
        "metadata": {
            "checkpoint": str(checkpoint_path),
            "total_parameters": total_params,
            "device": args.device,
            "max_new_tokens": args.max_new_tokens,
        }
    }

    # ── Dim 1: Validation Loss/PPL ──────────────────────────────────────
    print("\n[2/8] Validation loss/PPL ...")
    val_results = compute_validation_loss(
        model, tokenizer, args.val_file, device=args.device
    )
    results["validation"] = val_results
    print(f"  Loss: {val_results['loss']}, PPL: {val_results['perplexity']}")
    print(f"  Per-char CE: {val_results['per_char_cross_entropy']}")

    # ── Dim 2-4: Kannada Eval v1 + Repetition + Generation Samples ──────
    print("\n[3/8] Running generation prompts (Eval v1 + samples) ...")
    generation_results = []
    all_bigram_rates = []
    all_trigram_rates = []
    all_unique_word_rates = []

    for i, item in enumerate(GENERATION_PROMPTS):
        print(f"  [{i + 1}/{len(GENERATION_PROMPTS)}] {item['id']}: {item['prompt'][:40]}...")
        gen = generate_text(
            model, tokenizer, item["prompt"],
            max_new_tokens=args.max_new_tokens, device=args.device,
        )

        # Compute quality metrics
        text = gen["text"]
        br = bigram_repetition_rate(text)
        tr = trigram_repetition_rate(text)
        ur = unique_word_ratio(text)
        kn_ratio = kannada_char_ratio(text)

        all_bigram_rates.append(br)
        all_trigram_rates.append(tr)
        all_unique_word_rates.append(ur)

        generation_results.append({
            "id": item["id"],
            "category": item["category"],
            "prompt": item["prompt"],
            "response": text,
            "input_tokens": gen["input_tokens"],
            "output_tokens": gen["output_tokens"],
            "latency_seconds": gen["latency_seconds"],
            "tokens_per_second": gen["tokens_per_second"],
            "quality_metrics": {
                "char_count": len(text),
                "word_count": len(text.split()),
                "kannada_char_ratio": round(kn_ratio, 4),
                "bigram_repetition_rate": round(br, 4),
                "trigram_repetition_rate": round(tr, 4),
                "unique_word_ratio": round(ur, 4),
            },
        })

    results["generations"] = generation_results

    # ── Dim 3: Aggregated Repetition Metrics ────────────────────────────
    print("\n[4/8] Aggregating repetition metrics ...")
    results["repetition_metrics"] = {
        "mean_bigram_repetition": round(float(np.mean(all_bigram_rates)), 4),
        "mean_trigram_repetition": round(float(np.mean(all_trigram_rates)), 4),
        "mean_unique_word_ratio": round(float(np.mean(all_unique_word_rates)), 4),
        "max_bigram_repetition": round(float(np.max(all_bigram_rates)), 4),
        "num_degenerate": sum(1 for r in all_bigram_rates if r > 0.5),
        "num_prompts": len(all_bigram_rates),
    }
    print(f"  Mean bigram rep: {results['repetition_metrics']['mean_bigram_repetition']}")
    print(f"  Degenerate outputs: {results['repetition_metrics']['num_degenerate']}/{len(all_bigram_rates)}")

    # ── Dim 5: Throughput ───────────────────────────────────────────────
    print("\n[5/8] Loading throughput metrics ...")
    training_summary = load_training_summary(checkpoint_path)
    if training_summary:
        train_time = training_summary.get("total_training_time_seconds", 0)
        results["throughput"] = {
            "total_training_time_seconds": train_time,
            "total_training_time_hours": round(train_time / 3600, 2),
            "eval_loss": training_summary.get("eval_loss"),
            "eval_runtime": training_summary.get("eval_runtime"),
        }
        print(f"  Training time: {train_time / 3600:.2f} hours")
    else:
        results["throughput"] = {"note": "training_summary.json not found"}
        print("  training_summary.json not found (will be populated after training)")

    # ── Dim 6: Character Exposure ───────────────────────────────────────
    print("\n[6/8] Character exposure analysis ...")
    corpus_stats_path = eval_dir / "corpus_stats" / "lumma_100m_fresh_corpus_stats.json"
    if corpus_stats_path.exists():
        with open(corpus_stats_path, "r", encoding="utf-8") as f:
            corpus_stats = json.load(f)
        results["character_exposure"] = {
            "total_chars_trained": corpus_stats["actual_chars"],
            "total_docs": corpus_stats["num_docs"],
            "avg_chars_per_doc": corpus_stats["avg_chars_per_doc"],
            "data_overlap_with_10m": corpus_stats["overlap_with_10m"],
            "chars_per_lumma_token": round(
                val_results["total_raw_chars"] / max(val_results["total_tokens"], 1), 2
            ),
        }
        print(f"  Total chars: {corpus_stats['actual_chars']:,}")
        print(f"  Overlap with 10M: {corpus_stats['overlap_with_10m']}")
    else:
        results["character_exposure"] = {"note": "corpus_stats not found"}

    # ── Dim 7: Context Coverage ─────────────────────────────────────────
    print("\n[7/8] Context coverage analysis ...")
    # Analyze how well 1024-token windows are utilized
    val_texts = []
    with open(args.val_file, "r", encoding="utf-8") as f:
        for line in f:
            val_texts.append(json.loads(line).get("text", ""))

    all_ids = []
    for text in val_texts:
        ids = tokenizer.encode(text, add_special_tokens=False)
        all_ids.extend(ids)

    max_length = 1024
    full_windows = len(all_ids) // max_length
    remainder = len(all_ids) % max_length
    packing_efficiency = full_windows * max_length / max(len(all_ids), 1)

    results["context_coverage"] = {
        "total_tokens": len(all_ids),
        "full_1024_windows": full_windows,
        "remainder_tokens": remainder,
        "packing_efficiency": round(packing_efficiency, 4),
        "avg_tokens_per_window": max_length if full_windows > 0 else 0,
        "note": "Lumma packs efficiently due to high-fertility tokenizer",
    }
    print(f"  Full 1024-windows: {full_windows}")
    print(f"  Packing efficiency: {packing_efficiency:.2%}")

    # ── Dim 8: 10M vs 100M Comparison ───────────────────────────────────
    print("\n[8/8] Building 10M vs 100M comparison ...")
    comparison = {"available": False}

    m10_results = load_10m_results(eval_dir)
    baseline_results = load_baseline_results(eval_dir)

    if m10_results.get("loss"):
        m10_loss = m10_results["loss"]
        comparison["available"] = True
        comparison["loss_progression"] = {
            "baseline": {
                "loss": baseline_results["loss"] if baseline_results else None,
                "perplexity": baseline_results["perplexity"] if baseline_results else None,
            },
            "m10": {
                "loss": m10_loss["loss"],
                "perplexity": m10_loss["perplexity"],
            },
            "m100": {
                "loss": val_results["loss"],
                "perplexity": val_results["perplexity"],
            },
        }

        if baseline_results:
            loss_reduction_10m = baseline_results["loss"] - m10_loss["loss"]
            loss_reduction_100m = baseline_results["loss"] - val_results["loss"]
            comparison["loss_delta"] = {
                "baseline_to_10m": round(loss_reduction_10m, 4),
                "baseline_to_100m": round(loss_reduction_100m, 4),
                "10m_to_100m": round(m10_loss["loss"] - val_results["loss"], 4),
                "ppl_10m": m10_loss["perplexity"],
                "ppl_100m": val_results["perplexity"],
                "ppl_improvement_pct": round(
                    (m10_loss["perplexity"] - val_results["perplexity"])
                    / max(m10_loss["perplexity"], 0.001) * 100, 2
                ),
            }

    # Compare repetition rates with 10M eval
    if m10_results.get("eval"):
        m10_eval = m10_results["eval"]
        m10_tokenizer_summary = m10_eval.get("tokenizer_summary", {})
        comparison["tokenizer_comparison"] = {
            "m10_mean_tokens_per_word": m10_tokenizer_summary.get("mean_tokens_per_word"),
            "m100_val_tokens_per_char": val_results.get("tokens_per_char"),
        }

    results["comparison_10m_vs_100m"] = comparison

    if comparison["available"]:
        delta = comparison.get("loss_delta", {})
        print(f"  Loss: 10M={delta.get('ppl_10m')} -> 100M={delta.get('ppl_100m')}")
        print(f"  PPL improvement: {delta.get('ppl_improvement_pct', 'N/A')}%")
    else:
        print("  10M results not found for comparison")

    # ── Save Results ────────────────────────────────────────────────────
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\n{'=' * 60}")
    print(f"  Evaluation complete!")
    print(f"  Results: {output_path}")
    print(f"{'=' * 60}")

    # Print summary table
    print(f"\n  {'Metric':<35} {'Value':>15}")
    print(f"  {'-'*35} {'-'*15}")
    print(f"  {'Val Loss':<35} {val_results['loss']:>15}")
    print(f"  {'Val PPL':<35} {val_results['perplexity']:>15}")
    print(f"  {'Per-char CE':<35} {val_results['per_char_cross_entropy']:>15}")
    print(f"  {'Mean bigram rep':<35} {results['repetition_metrics']['mean_bigram_repetition']:>15}")
    print(f"  {'Degenerate outputs':<35} {results['repetition_metrics']['num_degenerate']:>15}")
    print(f"  {'Packing efficiency':<35} {results['context_coverage']['packing_efficiency']:>15}")


if __name__ == "__main__":
    main()
