"""
Calculate exact token counts for a corpus using a specific tokenizer.
This script gives us the precise token volume of the '100M character' corpus.
"""
import json
import argparse
from pathlib import Path
from transformers import AutoTokenizer

def count_tokens(file_path, model_name, max_context=12288):
    print(f"Loading tokenizer: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    
    stats = {
        "documents": 0,
        "characters": 0,
        "words": 0,
        "tokens": 0,
        "over_context_docs": 0,
        "discarded_tokens": 0
    }
    
    print(f"Processing: {file_path}")
    with open(file_path, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i > 0 and i % 5000 == 0:
                print(f"  Processed {i} documents...")
                
            doc = json.loads(line)
            text = doc.get("text", "")
            
            chars = len(text)
            words = len(text.split())
            
            # Encode without special tokens first to see raw length
            token_ids = tokenizer.encode(text, add_special_tokens=False)
            num_tokens = len(token_ids)
            
            stats["documents"] += 1
            stats["characters"] += chars
            stats["words"] += words
            
            if num_tokens > max_context:
                stats["over_context_docs"] += 1
                stats["discarded_tokens"] += (num_tokens - max_context)
                # Cap at max context for actual training representation
                stats["tokens"] += max_context
            else:
                stats["tokens"] += num_tokens

    # Calculations
    stats["tokens_per_word"] = round(stats["tokens"] / max(stats["words"], 1), 4)
    stats["tokens_per_character"] = round(stats["tokens"] / max(stats["characters"], 1), 4)
    
    # Assuming packed into 1024 chunks during training
    full_chunks = stats["tokens"] // 1024
    packing_efficiency = (full_chunks * 1024) / max(stats["tokens"], 1)
    stats["packing_efficiency"] = round(packing_efficiency, 4)
    
    print("\n" + "="*50)
    print("TOKENIZATION STATISTICS")
    print("="*50)
    for k, v in stats.items():
        if isinstance(v, float):
            print(f"{k}: {v}")
        else:
            print(f"{k}: {v:,}")
    print("="*50)
    
    return stats

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", default="data/cpt/train_100m_fresh.jsonl")
    parser.add_argument("--model", default="FrontiersMind/Lumma-0.6B-Base")
    args = parser.parse_args()
    
    count_tokens(args.file, args.model)
