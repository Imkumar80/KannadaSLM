"""
Comprehensive Data Audit for CPT Corpus
Calculates length statistics, language ratios, and structural repetitions in the training corpus
to detect potential causes of generative collapse.
"""
import json
import argparse
import numpy as np
from pathlib import Path
from collections import Counter
import re

def is_kannada(char):
    return '\u0c80' <= char <= '\u0cff'

def is_english(char):
    return '\u0041' <= char <= '\u005a' or '\u0061' <= char <= '\u007a'

def calculate_doc_repetition(text):
    words = text.split()
    if len(words) < 2: return 0.0
    bigrams = [(words[i], words[i+1]) for i in range(len(words)-1)]
    counts = Counter(bigrams)
    repeated = sum(c - 1 for c in counts.values() if c > 1)
    return repeated / len(bigrams)

def audit_corpus(file_path):
    print(f"Auditing {file_path}...")
    
    lengths = []
    kannada_ratios = []
    english_ratios = []
    repetitions = []
    
    total_chars = 0
    total_kn_chars = 0
    total_en_chars = 0
    
    with open(file_path, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i > 0 and i % 5000 == 0:
                print(f"  Processed {i} documents...")
                
            doc = json.loads(line)
            text = doc.get("text", "")
            
            char_count = len(text)
            if char_count == 0: continue
            
            kn_count = sum(1 for c in text if is_kannada(c))
            en_count = sum(1 for c in text if is_english(c))
            
            lengths.append(char_count)
            kannada_ratios.append(kn_count / char_count)
            english_ratios.append(en_count / char_count)
            repetitions.append(calculate_doc_repetition(text))
            
            total_chars += char_count
            total_kn_chars += kn_count
            total_en_chars += en_count
            
    print("\n" + "="*50)
    print(f"DATA AUDIT RESULTS: {Path(file_path).name}")
    print("="*50)
    print(f"Total Documents: {len(lengths):,}")
    print(f"Total Characters: {total_chars:,}")
    
    lengths = np.array(lengths)
    print("\n[ Document Lengths (Chars) ]")
    print(f"  Min:    {np.min(lengths):,}")
    print(f"  Mean:   {np.mean(lengths):,.1f}")
    print(f"  Median: {np.median(lengths):,.1f}")
    print(f"  p95:    {np.percentile(lengths, 95):,.1f}")
    print(f"  Max:    {np.max(lengths):,}")
    
    print("\n[ Character Distribution (Corpus Level) ]")
    print(f"  Kannada: {total_kn_chars/total_chars:.2%}")
    print(f"  English: {total_en_chars/total_chars:.2%}")
    print(f"  Other (Punct/Num): {1 - (total_kn_chars+total_en_chars)/total_chars:.2%}")
    
    reps = np.array(repetitions)
    print("\n[ Structural Repetition (Bigram) ]")
    print(f"  Mean Repetition Rate: {np.mean(reps):.4f}")
    print(f"  p95 Repetition Rate:  {np.percentile(reps, 95):.4f}")
    print(f"  Max Repetition Rate:  {np.max(reps):.4f}")
    print("="*50)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", default="data/cpt/train_10m.jsonl")
    args = parser.parse_args()
    audit_corpus(args.file)
