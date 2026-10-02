"""
Build a robust, fixed validation corpus.
Target: 2,500 documents from the start of data/final/validation.jsonl.
Verifies no overlap with data/final/train.jsonl (doc_ids).
Saves to data/cpt/validation_large_fixed.jsonl
"""
import json
import os
from pathlib import Path

def main():
    root = Path(__file__).resolve().parent.parent
    final_val_path = root / "data" / "final" / "validation.jsonl"
    final_train_path = root / "data" / "final" / "train.jsonl"
    out_path = root / "data" / "cpt" / "validation_large_fixed.jsonl"
    
    # 1. Load train doc IDs to ensure strict separation
    train_ids = set()
    print("Loading train document IDs to verify zero overlap...")
    with open(final_train_path, "r", encoding="utf-8") as f:
        for line in f:
            doc = json.loads(line)
            if "id" in doc:
                train_ids.add(doc["id"])
            elif "doc_id" in doc:
                train_ids.add(doc["doc_id"])
    print(f"Loaded {len(train_ids):,} train IDs.")
    
    # 2. Select validation docs
    val_docs = []
    target_docs = 2500
    
    print(f"Reading from {final_val_path}...")
    with open(final_val_path, "r", encoding="utf-8") as f:
        for line in f:
            doc = json.loads(line)
            doc_id = doc.get("id", doc.get("doc_id"))
            
            if doc_id in train_ids:
                print(f"Warning: Validation doc {doc_id} found in train set. Skipping.")
                continue
                
            val_docs.append(doc)
            if len(val_docs) >= target_docs:
                break
                
    # 3. Save fixed validation set
    print(f"Saving {len(val_docs)} documents to {out_path}...")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for doc in val_docs:
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")
            
    print("Done! Fixed validation corpus is ready.")

if __name__ == "__main__":
    main()
