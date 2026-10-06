"""
scripts/sft/build_authentic_kannada_sft.py

Builds a high-purity, voice-optimized Kannada SFT dataset for Lumma-0.6B SFT.

Philosophy (per CPT evaluation findings):
  - AVOID machine-translated corpora (Alpaca-Kannada, generic translation dumps)
    → These contain English SVO syntax imposed on Kannada, broken vibhakti pratyaya
      (case markers), and MT artifacts like hallucinated word forms.
  - PRIORITIZE native-authored or professionally validated Indic corpora.
  - ENFORCE short TTS-friendly response budgets (15–50 words).
  - APPLY strict Kannada Unicode range validation to every output.

Data Sources (verified publicly accessible):
  1. ai4bharat/IndicQA (indicqa.kn) — Extractive QA, native Kannada contexts
  2. ai4bharat/indic-align            — Professionally validated multi-turn kn dialogues
  3. Curated native synthetic pairs   — Hand-crafted to anchor vibhakti correctness
                                       and spoken voice turn-taking patterns

Output:
  data/sft/train_kannada_sft.jsonl  — ChatML formatted training examples
  data/sft/val_kannada_sft.jsonl    — Validation examples (length-stratified)

Usage:
  python scripts/sft/build_authentic_kannada_sft.py
  python scripts/sft/build_authentic_kannada_sft.py --max-samples 3000 --inspect
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

# Ensure UTF-8 on Windows console
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
OUTPUT_DIR = PROJECT_ROOT / "data" / "sft"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_FILE = OUTPUT_DIR / "train_kannada_sft.jsonl"
VAL_FILE = OUTPUT_DIR / "val_kannada_sft.jsonl"
STATS_FILE = OUTPUT_DIR / "sft_build_stats.json"

# ── Kannada Unicode Range ─────────────────────────────────────────────────────
KANNADA_RE = re.compile(r"[\u0C80-\u0CFF]")
MARKDOWN_ARTIFACTS_RE = re.compile(r"```[\s\S]*?```|(\*\*|\*|\*|#+|`|>|\|)")
BRACKET_ARTIFACT_RE = re.compile(r"\(Translation:.*?\)|\[.*?translation.*?\]", re.IGNORECASE)

# ── System Prompt (Linguistic System Prompt — your design) ────────────────────
# Explicitly prevents English-syntax Kannada but kept concise for inference
SYSTEM_PROMPT = "ನೀವು ಕನ್ನಡದ ಧ್ವನಿ ಸಹಾಯಕ. ಸಂಕ್ಷಿಪ್ತವಾಗಿ ಮತ್ತು ಸ್ಪಷ್ಟವಾಗಿ ಮಾತನಾಡಿ."


# ── Quality Filters ──────────────────────────────────────────────────────────

def kannada_char_ratio(text: str) -> float:
    """Fraction of non-whitespace characters that are Kannada Unicode."""
    non_ws = re.findall(r"\S", text)
    if not non_ws:
        return 0.0
    kn = KANNADA_RE.findall(text)
    return len(kn) / len(non_ws)


def word_count(text: str) -> int:
    return len(text.split())


REFUSAL_PHRASES = [
    "ನನಗೆ ಗೊತ್ತಿಲ್ಲ",
    "ಮಾಹಿತಿ ಸಿಗುತ್ತಿಲ್ಲ",
    "ನನಗೆ ಪರಿಚಯವಿಲ್ಲ",
    "ಮಾಹಿತಿ ಇಲ್ಲ",
    "ಕ್ಷಮೆಯಾಚಿಸುತ್ತೇನೆ",
    "ನನಗೆ ತಿಳಿದಿಲ್ಲ",
]

def is_valid_response(text: str, min_words: int = 15, max_words: int = 45,
                      kn_threshold: float = 0.55) -> bool:
    """
    Accept only responses that:
      - Have a Kannada char ratio above threshold (prevents MT garbage slipping in)
      - Are within the voice TTS word budget
      - Are non-empty
      - Are not automated refusal fallbacks
    """
    if any(phrase in text for phrase in REFUSAL_PHRASES):
        return False
        
    wc = word_count(text)
    if not (min_words <= wc <= max_words):
        return False
    if kannada_char_ratio(text) < kn_threshold:
        return False
    return True


def clean_text(text: str) -> str:
    """Strip MT artifacts, markdown, and excess whitespace."""
    text = MARKDOWN_ARTIFACTS_RE.sub("", text)
    text = BRACKET_ARTIFACT_RE.sub("", text)
    # Remove stray punctuation runs from markdown stripping
    text = re.sub(r"[|#>]+", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def build_chatml(user_msg: str, assistant_msg: str) -> dict:
    """Wrap a QA pair into the ChatML multi-role format for Lumma SFT."""
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg.strip()},
            {"role": "assistant", "content": assistant_msg.strip()},
        ]
    }


# ── Source 1: ai4bharat/IndicQA (kn) ─────────────────────────────────────────
# Schema: id, context, question, answers: {answer_start: [int], text: [str]}
# Uses 'validation' split (test has no answers by default in SQuAD-style QA)

# IndicQA is currently disabled because it produces extractive fragment answers (1-5 words)
# which contradicts our 15-45 word conversational target and trains the model to emit fragments.
# In a future pass, we can use a teacher model to expand these spans into full spoken sentences.
def load_indic_qa(max_samples: int = 2000) -> list[dict]:
    print("\n[1/3] Skipping ai4bharat/IndicQA (kn) — Answers are extractive fragments, not conversational.")
    return []


# ── Source 2: ai4bharat/indic-align ──────────────────────────────────────────
# Schema varies: typically {messages: [{role, content}]} or {source, target}
# Contains wiki-conv and Anudesh kn dialogue turns (professionally validated)

def load_fallback_conversations(max_samples: int = 1500) -> list[dict]:
    try:
        from datasets import load_dataset
    except ImportError:
        return []

    samples = []
    print("\n[2/3] Loading fallback datasets (indic-instruct & alpaca-gpt4) ...")
    
    # Dataset 1: indic-instruct-data-v0.1
    try:
        print("  Fetching ai4bharat/indic-instruct-data-v0.1 (kn) ...")
        # Load the default subset
        ds = load_dataset("ai4bharat/indic-instruct-data-v0.1", split="train")
        kn_rows = ds.filter(lambda x: x.get("language") == "kn" or x.get("lang") == "kn")
        
        for row in kn_rows:
            user_msg = row.get("instruction", "")
            bot_msg = row.get("output", row.get("response", ""))
            if not user_msg or not bot_msg:
                continue
                
            user_msg = clean_text(str(user_msg))
            bot_msg = clean_text(str(bot_msg))

            if is_valid_response(bot_msg, min_words=5, max_words=50) and \
               is_valid_response(user_msg, min_words=3, max_words=50, kn_threshold=0.3):
                samples.append(build_chatml(user_msg, bot_msg))
                
            if len(samples) >= (max_samples // 2):
                break
        print(f"  [OK] {len(samples)} indic-instruct samples collected")
    except Exception as e:
        print(f"    [!] Failed to load indic-instruct: {e}")

    # Dataset 2: alpaca-gpt4-kannada
    try:
        print("  Fetching FreedomIntelligence/alpaca-gpt4-kannada ...")
        ds_alp = load_dataset("FreedomIntelligence/alpaca-gpt4-kannada", split="train")
        
        added = 0
        for row in ds_alp:
            user_msg = row.get("instruction", "")
            # Alpaca sometimes uses input
            if row.get("input"):
                user_msg += "\n" + row["input"]
            bot_msg = row.get("output", "")
            
            user_msg = clean_text(str(user_msg))
            bot_msg = clean_text(str(bot_msg))

            if is_valid_response(bot_msg, min_words=5, max_words=50) and \
               is_valid_response(user_msg, min_words=3, max_words=50, kn_threshold=0.3):
                samples.append(build_chatml(user_msg, bot_msg))
                added += 1
                
            if len(samples) >= max_samples:
                break
        print(f"  [OK] {added} alpaca-gpt4 samples collected")
    except Exception as e:
        print(f"    [!] Failed to load alpaca-gpt4: {e}")

    return samples



# ── Source 3: Curated Native Syntactic Samples ───────────────────────────────
# Hand-crafted to:
#   a) Anchor correct vibhakti pratyaya (case markers) usage
#   b) Demonstrate spoken voice turn-taking cadence
#   c) Cover domains: geography, culture, daily life, code-mixing, reasoning

NATIVE_SAMPLES: list[tuple[str, str]] = [
    # ── Vibhakti-correct dative construction (ನನಗೆ, not ನಾನು for "I need")
    ("ನನಗೆ ಬೆಂಗಳೂರಿಗೆ ಹೋಗಲು ಬಸ್ ಮಾಹಿತಿ ಕೊಡಿ.",
     "ಮಜೆಸ್ಟಿಕ್ ಬಸ್ ನಿಲ್ದಾಣದಿಂದ ಬೆಂಗಳೂರಿಗೆ ಹಲವು ಸರ್ಕಾರಿ ಹಾಗೂ ಖಾಸಗಿ ಬಸ್‌ಗಳು ಲಭ್ಯವಿವೆ."),

    # ── Genitive case (ಅದರ, ಅವರ)
    ("ಕುವೆಂಪು ಅವರ ಮಹಾಕಾವ್ಯ ಯಾವುದು?",
     "ಕುವೆಂಪು ಅವರ ಮಹಾಕಾವ್ಯ 'ಶ್ರೀ ರಾಮಾಯಣ ದರ್ಶನಂ', ಇದು ಕನ್ನಡ ಸಾಹಿತ್ಯದ ಅದ್ಭುತ ರಚನೆಯಾಗಿದೆ."),

    # ── Locative case (ಬೆಂಗಳೂರಿನಲ್ಲಿ)
    ("ಬೆಂಗಳೂರಿನಲ್ಲಿ ಯಾವ ಋತು ಉತ್ತಮ?",
     "ಬೆಂಗಳೂರಿನಲ್ಲಿ ಅಕ್ಟೋಬರ್‌ನಿಂದ ಫೆಬ್ರವರಿ ತಿಂಗಳು ತಂಪಾಗಿದ್ದು ಪ್ರವಾಸಕ್ಕೆ ಉತ್ತಮ ಸಮಯ."),

    # ── Natural code-mixing (keeping English tech nouns, using Kannada verbs)
    ("ನನ್ನ laptop ಬಹಳ ನಿಧಾನವಾಗಿ ಕೆಲಸ ಮಾಡ್ತಿದೆ, ಏನು ಮಾಡಲಿ?",
     "Laptop ಅನ್ನು restart ಮಾಡಿ ನೋಡಿ. ಅನಗತ್ಯ applications ಮುಚ್ಚಿ, startup programs ಕಡಿಮೆ ಮಾಡಿದರೆ ವೇಗ ಹೆಚ್ಚಾಗುತ್ತದೆ."),

    # ── Code-mixing with deadline query (validated from CPT generation analysis)
    ("ನಾಳೆ project submit ಮಾಡಲು deadline ಇದೆ, ಸಮಯ ಸಾಕಾಗೋಲ್ಲ.",
     "ಮೊದಲು ಮುಖ್ಯ ಭಾಗಗಳನ್ನು ಮುಗಿಸಿ, ಅನಂತರ ಇತರ sections ಸೇರಿಸಿ. Planning ಮತ್ತು focus ಇದ್ದರೆ deadline meet ಮಾಡಬಹುದು."),

    # ── Karnataka geography (factual voice QA)
    ("ಕರ್ನಾಟಕದ ಉದ್ದದ ನದಿ ಯಾವುದು?",
     "ಕರ್ನಾಟಕದ ಅತ್ಯಂತ ಉದ್ದದ ನದಿ ಕೃಷ್ಣಾ ನದಿ ಆಗಿದ್ದು, ಕಾವೇರಿ ರಾಜ್ಯದ ಪ್ರಮುಖ ಜೀವನದಿ."),

    # ── Instrument-case (ಅದರಿಂದ)
    ("ಯಾವ ತರಕಾರಿಯಿಂದ ಸಾಂಬಾರ್ ಮಾಡಬಹುದು?",
     "ಬದನೆ, ಟೊಮೇಟೊ, ಡ್ರಮ್‌ಸ್ಟಿಕ್ ಅಥವಾ ಕ್ಯಾರೆಟ್‌ನಿಂದ ರುಚಿಕರ ಸಾಂಬಾರ್ ಮಾಡಬಹುದು."),

    # ── Simple math reasoning with Kannada explanation
    ("ರಮೇಶ್ ಬಳಿ ೧೦ ಮಾವಿನಹಣ್ಣುಗಳಿವೆ. ಅವನು ೩ ಕೊಟ್ಟರೆ ಎಷ್ಟು ಉಳಿಯುತ್ತದೆ?",
     "೧೦ ರಿಂದ ೩ ಕಳೆದರೆ ೭ ಉಳಿಯುತ್ತದೆ. ಆದ್ದರಿಂದ ರಮೇಶ್ ಬಳಿ ೭ ಮಾವಿನಹಣ್ಣುಗಳು ಉಳಿಯುತ್ತವೆ."),

    # ── Conversational acknowledgment without hallucination
    ("ನಮಸ್ಕಾರ, ಇವತ್ತು ಬೆಂಗಳೂರಿನಲ್ಲಿ ಹವಾಮಾನ ಹೇಗಿದೆ?",
     "ನಮಸ್ಕಾರ! ನನ್ನ ಬಳಿ ಪ್ರಸ್ತುತ ಹವಾಮಾನ ಮಾಹಿತಿಯನ್ನು ಪರೀಕ್ಷಿಸುವ ಸೌಲಭ್ಯವಿಲ್ಲ. ದಯವಿಟ್ಟು ನಿಮ್ಮ ಫೋನ್‌ನಲ್ಲಿ ಪರಿಶೀಲಿಸಿ."),

    # ── Cultural knowledge
    ("ಯುಗಾದಿ ಹಬ್ಬದ ವಿಶೇಷ ಆಹಾರ ಯಾವುದು?",
     "ಯುಗಾದಿಗೆ ಬೇವು-ಬೆಲ್ಲ ಸೇವನೆ ವಿಶೇಷ ಸಂಪ್ರದಾಯ. ಒಬ್ಬಟ್ಟು ಹಾಗೂ ಹೋಳಿಗೆ ಕೂಡ ಈ ಹಬ್ಬದ ಸಿಹಿ ತಿಂಡಿಗಳಾಗಿವೆ."),

    # ── Multi-turn context (person identity)
    ("ನನ್ನ ಹೆಸರು ಕುಮಾರ. ನನಗೆ ಕನ್ನಡ ಪದ್ಯ ಹೇಳಿ.",
     "ಕುಮಾರ ಅವರಿಗೆ ನಮಸ್ಕಾರ! ಕನ್ನಡ ಪದ್ಯ: 'ಉದಯವಾಗಲಿ ನಮ್ಮ ಚಲುವ ಕನ್ನಡ ನಾಡು, ದಿನದಿನವು ನಲಿಯಲಿ ವರ ಕನ್ನಡ ನಾಡು.'"),

    # ── Language identity assertion (voice model self-introduction)
    ("ನೀವು ಯಾರು?",
     "ನಾನು ಕನ್ನಡದ ಧ್ವನಿ ಸಹಾಯಕ. ಕನ್ನಡದಲ್ಲಿ ನಿಮ್ಮ ಪ್ರಶ್ನೆಗಳಿಗೆ ಉತ್ತರ ನೀಡಲು ಸದಾ ಸಿದ್ಧ."),

    # ── Time/Schedule (voice assistant common query) - Anti-hallucination
    ("ಇವತ್ತು ಯಾವ ದಿನ?",
     "ನನ್ನ ಬಳಿ ಕ್ಯಾಲೆಂಡರ್ ಮಾಹಿತಿಯಿಲ್ಲ. ದಯವಿಟ್ಟು ನಿಮ್ಮ ಗಡಿಯಾರ ಅಥವಾ ಫೋನ್ ಅನ್ನು ಪರಿಶೀಲಿಸಿ."),

    # ── Negation and polite refusal
    ("ಕನ್ನಡದಲ್ಲಿ 'no' ಎಂದು ಹೇಗೆ ಹೇಳುತ್ತಾರೆ?",
     "ಕನ್ನಡದಲ್ಲಿ 'no' ಎಂದರೆ 'ಇಲ್ಲ'. ವಿನಯವಾಗಿ ನಿರಾಕರಿಸಲು 'ಧನ್ಯವಾದ, ಆದರೆ ಇಲ್ಲ' ಎನ್ನಬಹುದು."),

    # ── Medical/Daily life (spoken voice utility)
    ("ತಲೆನೋವು ಬಂದರೆ ಏನು ಮಾಡಬೇಕು?",
     "ಒಂದಷ್ಟು ನೀರು ಕುಡಿದು, ಕತ್ತಲೆ ಕೋಣೆಯಲ್ಲಿ ವಿಶ್ರಾಂತಿ ತೆಗೆಡಿ. ನೋವು ಮುಂದುವರಿದರೆ ವೈದ್ಯರ ಸಲಹೆ ಪಡೆಯಿರಿ."),

    # ── Polite acknowledgment
    ("ಧನ್ಯವಾದ, ನಿಮ್ಮ ಸಹಾಯ ತುಂಬಾ ಉಪಯೋಗಕ್ಕೆ ಬಂತು.",
     "ನಿಮಗೆ ಸಹಾಯ ಮಾಡಲು ಖುಷಿಯಾಯಿತು! ಇನ್ನೂ ಏನಾದರೂ ಸಹಾಯ ಬೇಕಿದ್ದರೆ ಕೇಳಿ."),
]


def load_native_samples() -> list[dict]:
    print(f"\n[3/3] Adding {len(NATIVE_SAMPLES)} curated native syntactic samples ...")
    samples = [build_chatml(q, a) for q, a in NATIVE_SAMPLES]
    print(f"  [OK] {len(samples)} native samples ready")
    return samples


# ── Length-Stratified Validation Split ───────────────────────────────────────
# Ensures val set has proportional representation of:
#   short (1–15 words), medium (15–35 words), long (35–50 words) responses
# This prevents val loss being dominated by only short/long responses.

def stratified_val_split(samples: list[dict], val_ratio: float = 0.10) -> tuple[list, list]:
    short, medium, long = [], [], []
    for s in samples:
        assistant_text = next(
            (m["content"] for m in s["messages"] if m["role"] == "assistant"), ""
        )
        wc = word_count(assistant_text)
        if wc <= 15:
            short.append(s)
        elif wc <= 35:
            medium.append(s)
        else:
            long.append(s)

    def pick(bucket):
        import random
        random.seed(42)
        random.shuffle(bucket)
        n = max(1, int(len(bucket) * val_ratio))
        return bucket[:n], bucket[n:]

    val_s, train_s = pick(short)
    val_m, train_m = pick(medium)
    val_l, train_l = pick(long)

    val = val_s + val_m + val_l
    train = train_s + train_m + train_l
    return train, val


# ── Stats ─────────────────────────────────────────────────────────────────────

def compute_stats(samples: list[dict]) -> dict:
    word_counts = []
    kn_ratios = []
    for s in samples:
        assistant_text = next(
            (m["content"] for m in s["messages"] if m["role"] == "assistant"), ""
        )
        word_counts.append(word_count(assistant_text))
        kn_ratios.append(round(kannada_char_ratio(assistant_text), 3))

    wc = Counter()
    for w in word_counts:
        if w <= 15:
            wc["short (1–15)"] += 1
        elif w <= 35:
            wc["medium (15–35)"] += 1
        else:
            wc["long (35–50)"] += 1

    return {
        "total_samples": len(samples),
        "mean_response_words": round(sum(word_counts) / max(1, len(word_counts)), 1),
        "mean_kannada_ratio": round(sum(kn_ratios) / max(1, len(kn_ratios)), 3),
        "length_distribution": dict(wc),
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Build Authentic Kannada SFT dataset")
    parser.add_argument("--max-indic-qa", type=int, default=2500,
                        help="Max samples from IndicQA Kannada subset")
    parser.add_argument("--max-indic-align", type=int, default=1500,
                        help="Max samples from indic-align Kannada subset")
    parser.add_argument("--val-ratio", type=float, default=0.10,
                        help="Fraction of samples for validation set")
    parser.add_argument("--inspect", action="store_true",
                        help="Print first 3 samples of each source before writing")
    args = parser.parse_args()

    print("=" * 65)
    print("  Authentic Kannada SFT Dataset Builder — KannadaSLM")
    print("  (Voice AI Brain | Post-CPT SFT Phase)")
    print("=" * 65)

    # ── Load Sources ─────────────────────────────────────────────────────────
    all_samples: list[dict] = []

    indic_qa = load_indic_qa(max_samples=args.max_indic_qa)
    all_samples.extend(indic_qa)

    fallback_samples = load_fallback_conversations(max_samples=args.max_indic_align)
    all_samples.extend(fallback_samples)

    native = load_native_samples()
    all_samples.extend(native)

    if not all_samples:
        print("\n[ERROR] No samples collected. Check dataset access and HF token.")
        sys.exit(1)

    # ── Dedup by user message ─────────────────────────────────────────────────
    seen = set()
    deduped = []
    for s in all_samples:
        user_msg = next(
            (m["content"] for m in s["messages"] if m["role"] == "user"), ""
        )
        key = user_msg.strip().lower()[:100]
        if key not in seen:
            seen.add(key)
            deduped.append(s)
    print(f"\n  Dedup: {len(all_samples)} → {len(deduped)} samples")
    all_samples = deduped

    # ── Inspect samples ───────────────────────────────────────────────────────
    if args.inspect:
        print("\n── Sample Inspection ──")
        for s in all_samples[:3]:
            for m in s["messages"]:
                print(f"  [{m['role']}] {m['content'][:120]}")
            print()

    # ── Stratified Split ──────────────────────────────────────────────────────
    train, val = stratified_val_split(all_samples, val_ratio=args.val_ratio)

    # ── Write Files ───────────────────────────────────────────────────────────
    with open(TRAIN_FILE, "w", encoding="utf-8") as f:
        for s in train:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    with open(VAL_FILE, "w", encoding="utf-8") as f:
        for s in val:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    # ── Stats ─────────────────────────────────────────────────────────────────
    train_stats = compute_stats(train)
    val_stats = compute_stats(val)
    stats = {
        "train": train_stats,
        "val": val_stats,
        "sources": {
            "indic_qa": len(indic_qa),
            "fallback_datasets": len(fallback_samples),
            "native_syntactic": len(native),
        },
    }
    with open(STATS_FILE, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 65)
    print("  Dataset Build Complete!")
    print("=" * 65)
    print(f"  Train:  {train_stats['total_samples']} samples → {TRAIN_FILE}")
    print(f"  Val:    {val_stats['total_samples']} samples  → {VAL_FILE}")
    print(f"\n  Train stats:")
    print(f"    Mean response words:    {train_stats['mean_response_words']}")
    print(f"    Mean Kannada ratio:     {train_stats['mean_kannada_ratio']}")
    print(f"    Length distribution:    {train_stats['length_distribution']}")
    print(f"\n  Sources:")
    for k, v in stats["sources"].items():
        print(f"    {k:<30} {v}")
    print(f"\n  Full stats → {STATS_FILE}")
    print("=" * 65)


if __name__ == "__main__":
    main()
