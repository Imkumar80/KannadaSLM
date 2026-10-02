"""
Generate and save sample outputs for manual inspection to diagnose repetition collapse.
Saves the full prompt, output, tokens generated, repetition metrics, and exact generation config.
"""
import argparse
import json
import os
import time
from pathlib import Path
from collections import Counter

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

# Standard evaluation prompts covering different categories
PROMPTS = [
    {"id": "gen_para", "prompt": "\u0c95\u0cb0\u0ccd\u0ca8\u0cbe\u0c9f\u0c95\u0ca6 \u0cac\u0c97\u0ccd\u0c97\u0cc6 \u0c92\u0c82\u0ca6\u0cc1 \u0c9a\u0cbf\u0c95\u0ccd\u0c95 \u0caa\u0ccd\u0caf\u0cbe\u0cb0\u0cbe\u0c97\u0ccd\u0cb0\u0cbe\u0cab\u0ccd \u0cac\u0cb0\u0cc6\u0caf\u0cbf\u0cb0\u0cbf.", "category": "generation"},
    {"id": "gen_qa", "prompt": "\u0c95\u0cb0\u0ccd\u0ca8\u0cbe\u0c9f\u0c95\u0ca6 \u0cb0\u0cbe\u0c9c\u0ca7\u0cbe\u0ca8\u0cbf \u0caf\u0cbe\u0cb5\u0cc1\u0ca6\u0cc1?", "category": "qa"},
    {"id": "gen_grammar", "prompt": "\u0c88 \u0cb5\u0cbe\u0c95\u0ccd\u0caf\u0cb5\u0ca8\u0ccd\u0ca8\u0cc1 \u0cb8\u0cb0\u0cbf\u0caa\u0ca1\u0cbf\u0cb8\u0cbf: \u0ca8\u0cbe\u0ca8\u0cc1 \u0ca8\u0cbf\u0ca8\u0ccd\u0ca8\u0cc6 \u0cb6\u0cbe\u0cb2\u0cc6\u0c97\u0cc6 \u0cb9\u0ccb\u0c97\u0cc1\u0ca4\u0ccd\u0ca4\u0cbe\u0ca8\u0cc6.", "category": "grammar"},
    {"id": "gen_vocab", "prompt": "'\u0cae\u0cb3\u0cc6' \u0caa\u0ca6\u0ca6 \u0c85\u0cb0\u0ccd\u0ca5\u0cb5\u0ca8\u0ccd\u0ca8\u0cc1 \u0cb8\u0cb0\u0cb3 \u0c95\u0ca8\u0ccd\u0ca8\u0ca1\u0ca6\u0cb2\u0ccd\u0cb2\u0cbf \u0cb9\u0cc7\u0cb3\u0cbf.", "category": "vocabulary"},
    {"id": "gen_reason", "prompt": "\u0cb0\u0cae\u0cc7\u0cb6\u0ccd \u0cac\u0cb3\u0cbf 10 \u0cae\u0cbe\u0cb5\u0cbf\u0ca8\u0cb9\u0ca3\u0ccd\u0ca3\u0cc1\u0c97\u0cb3\u0cbf\u0cb5\u0cc6. \u0c85\u0cb5\u0ca8\u0cc1 3 \u0cb9\u0ca3\u0ccd\u0ca3\u0cc1\u0c97\u0cb3\u0ca8\u0ccd\u0ca8\u0cc1 \u0c95\u0cca\u0c9f\u0ccd\u0c9f\u0ca8\u0cc1. \u0c85\u0cb5\u0ca8 \u0cac\u0cb3\u0cbf \u0c8e\u0cb7\u0ccd\u0c9f\u0cc1 \u0c89\u0cb3\u0cbf\u0ca6\u0cb5\u0cc1?", "category": "reasoning"},
    {"id": "gen_code1", "prompt": "\u0ca8\u0cbe\u0cb3\u0cc6 project submit \u0cae\u0cbe\u0ca1\u0cac\u0cc7\u0c95\u0cc1.", "category": "code_mixing"},
    {"id": "gen_trans_en_kn", "prompt": "Translate to Kannada: The farmer works hard in the field.", "category": "translation"},
    {"id": "gen_en", "prompt": "Write a short paragraph about Karnataka.", "category": "english_control"},
]

def bigram_repetition_rate(text):
    words = text.split()
    if len(words) < 2: return 0.0
    bigrams = [(words[i], words[i+1]) for i in range(len(words)-1)]
    counts = Counter(bigrams)
    repeated = sum(c - 1 for c in counts.values() if c > 1)
    return repeated / len(bigrams)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Path or name of model")
    parser.add_argument("--out", required=True, help="Output JSON file path")
    
    # Decoding args (default to what we used during Eval v1: greedy, max_new=200)
    parser.add_argument("--do_sample", action="store_true")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--repetition_penalty", type=float, default=1.0)
    parser.add_argument("--max_new_tokens", type=int, default=200)
    
    args = parser.parse_args()
    
    print(f"Loading {args.model} ...")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, trust_remote_code=True
    ).cuda().eval()
    
    results = []
    
    gen_config = {
        "max_new_tokens": args.max_new_tokens,
        "do_sample": args.do_sample,
        "temperature": args.temperature if args.do_sample else None,
        "top_p": args.top_p if args.do_sample else None,
        "repetition_penalty": args.repetition_penalty,
    }
    
    print(f"Configuration: {gen_config}")
    
    for item in PROMPTS:
        inputs = tokenizer(item["prompt"], return_tensors="pt").to("cuda")
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=args.do_sample,
                temperature=args.temperature,
                top_p=args.top_p,
                repetition_penalty=args.repetition_penalty,
                pad_token_id=tokenizer.pad_token_id,
            )
            
        generated_ids = outputs[0][inputs["input_ids"].shape[1]:]
        text = tokenizer.decode(generated_ids, skip_special_tokens=True)
        
        # Check termination (did it hit EOS, or just max length?)
        hit_eos = (outputs[0][-1].item() == tokenizer.eos_token_id)
        
        rep_rate = bigram_repetition_rate(text)
        degenerate = rep_rate > 0.5 or not hit_eos
        
        res = {
            "id": item["id"],
            "prompt": item["prompt"],
            "output": text,
            "tokens_generated": len(generated_ids),
            "hit_eos": hit_eos,
            "metrics": {
                "bigram_repetition_rate": round(rep_rate, 4),
            },
            "is_degenerate": degenerate
        }
        results.append(res)
        print(f"[{item['id']}] Rep: {rep_rate:.2f} | Hit EOS: {hit_eos} | Degenerate: {degenerate}")
        
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    
    output_data = {
        "model": args.model,
        "generation_config": gen_config,
        "results": results
    }
    
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)
        
    print(f"Saved to {out_path}")

if __name__ == "__main__":
    main()
