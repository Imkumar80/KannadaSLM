"""
Re-evaluates all checkpoints systematically on the NEW frozen validation set
(validation_large_fixed.jsonl) to produce a definitive scaling law curve.
"""
import argparse
import json
import numpy as np
import torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

def compute_validation_loss(model, tokenizer, val_path, max_length=1024, device="cuda"):
    print(f"  Computing validation loss on {val_path} ...")
    texts = []
    total_raw_chars = 0
    with open(val_path, "r", encoding="utf-8") as f:
        for line in f:
            doc = json.loads(line)
            text = doc.get("text", "")
            texts.append(text)
            total_raw_chars += len(text)

    all_ids = []
    for text in texts:
        ids = tokenizer.encode(text, add_special_tokens=False)
        all_ids.extend(ids)

    total_tokens = len(all_ids)

    chunks = []
    for i in range(0, len(all_ids) - max_length, max_length):
        chunks.append(all_ids[i : i + max_length])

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
    total_nll = avg_loss * total_tokens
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

def main():
    val_file = PROJECT_ROOT / "data" / "cpt" / "validation_large_fixed.jsonl"
    out_file = PROJECT_ROOT / "evaluations" / "lumma" / "scaling_law_eval.json"
    
    checkpoints = {
        "Base (0)": "FrontiersMind/Lumma-0.6B-Base",
        "10M (LR=2e-5)": str(PROJECT_ROOT / "checkpoints" / "lumma" / "M1-Lumma-10M"),
        "10M (LR=1e-5)": str(PROJECT_ROOT / "checkpoints" / "lumma" / "M1-Lumma-10M-LR1e5"),
        "10M (LR=5e-6)": str(PROJECT_ROOT / "checkpoints" / "lumma" / "M1-Lumma-10M-LR5e6"),
        "26.7M (LR=2e-5)": str(PROJECT_ROOT / "checkpoints" / "lumma" / "M1-Lumma-100M"),
    }
    
    results = {}
    
    for name, path in checkpoints.items():
        print("=" * 60)
        print(f"Evaluating: {name}")
        print("=" * 60)
        
        try:
            tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
                
            model = AutoModelForCausalLM.from_pretrained(
                path, torch_dtype=torch.bfloat16, trust_remote_code=True
            ).cuda().eval()
            
            val_results = compute_validation_loss(model, tokenizer, val_file)
            print(f"Loss: {val_results['loss']:.4f} | PPL: {val_results['perplexity']:.4f}")
            
            results[name] = val_results
            
            del model
            del tokenizer
            torch.cuda.empty_cache()
            
        except Exception as e:
            print(f"Failed to evaluate {name}: {e}")
            results[name] = {"error": str(e)}

    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\nSaved scaling law results to {out_file}")

if __name__ == "__main__":
    main()
