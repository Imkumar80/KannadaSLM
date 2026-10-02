"""
Tokenizer Deep-Dive: Lumma vs Qwen on Kannada Text
====================================================
Analyses:
1. Token-level decomposition of sample Kannada words/sentences
2. Fertility comparison (tokens-per-word, tokens-per-char) on the validation set
3. UNK / byte-fallback detection
4. Kannada Unicode coverage in the vocabulary
5. Validation set total-token count comparison (explains the 19k vs 101k gap)

Produces:
- tokenizer_deep_dive_results.json  (full numeric results)
- 5 PNG visualisation charts in evaluations/visualization/
"""

import json
import os
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

# ── Paths ───────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[2]  # Kannada_SLM/
VIS_DIR = ROOT / "evaluations" / "visualization"
VIS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_PATH = ROOT / "evaluations" / "tokenizer_deep_dive_results.json"
VAL_FILE = ROOT / "data" / "cpt" / "validation_fixed.jsonl"

# ── Helpers ─────────────────────────────────────────────────────────────────
KANNADA_RE = re.compile(r"[\u0C80-\u0CFF]")

def is_kannada_char(ch: str) -> bool:
    return bool(KANNADA_RE.match(ch))

def kannada_char_ratio(text: str) -> float:
    if not text:
        return 0.0
    return sum(1 for c in text if is_kannada_char(c)) / len(text)

def load_validation_texts(path: Path, max_lines: int = 200) -> list[str]:
    texts = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= max_lines:
                break
            obj = json.loads(line)
            texts.append(obj.get("text", ""))
    return texts

# ── Sample words & sentences for token-level inspection ─────────────────────
SAMPLE_WORDS = [
    ("ಕರ್ನಾಟಕ",        "Karnataka"),
    ("ಬೆಂಗಳೂರು",       "Bengaluru"),
    ("ವಿಶ್ವವಿದ್ಯಾಲಯ",  "Vishvavidyalaya"),
    ("ಸಂವಿಧಾನ",        "Samvidhana"),
    ("ಪ್ರಜಾಪ್ರಭುತ್ವ",  "Prajaprabhtva"),
    ("ಮಾಹಿತಿ",         "Mahiti"),
    ("ಶಿಕ್ಷಣ",         "Shikshana"),
    ("ತಂತ್ರಜ್ಞಾನ",     "Tantra-jnana"),
    ("ಅಭಿವೃದ್ಧಿ",      "Abhivruddhi"),
    ("ಹಣ್ಣು",          "Hannu"),
]

SAMPLE_SENTENCES = [
    ("ಕರ್ನಾಟಕದ ರಾಜಧಾನಿ ಬೆಂಗಳೂರು.",  "Capital of Karnataka is Bengaluru"),
    ("ನಾನು ಶಾಲೆಗೆ ಹೋಗುತ್ತೇನೆ.",       "I go to school"),
    ("ಈ ಪುಸ್ತಕ ತುಂಬಾ ಚೆನ್ನಾಗಿದೆ.",    "This book is very good"),
    ("ರಮೇಶ್ ಬಳಿ 10 ಮಾವಿನಹಣ್ಣುಗಳಿವೆ.", "Ramesh has 10 mangoes"),
    ("ಕನ್ನಡ ನಾಡಿನ ಭಾಷೆ ಕನ್ನಡ.",       "Kannada is the land's language"),
]


def analyse_tokenizer(tokenizer, name: str, texts: list[str]) -> dict:
    """Run all analyses for one tokenizer."""
    results = {"name": name, "vocab_size": tokenizer.vocab_size}

    # ── 1. Kannada Unicode coverage in vocabulary ─────────────────────────
    # BPE tokenizers may store Kannada as raw unicode OR as UTF-8 byte
    # sequences (GPT-style). We try decoding each token to check.
    vocab = tokenizer.get_vocab()
    kn_tokens = []
    byte_tokens = []
    for tok_str, tok_id in vocab.items():
        # Strip SentencePiece/GPT prefix markers
        cleaned = tok_str.replace("\u2581", "").replace("\u0120", "")
        # Method 1: direct Kannada chars in the token string
        has_kn = any(is_kannada_char(c) for c in cleaned)
        # Method 2: try decoding GPT-style byte-encoded tokens
        if not has_kn and cleaned:
            try:
                decoded_bytes = cleaned.encode("latin-1").decode("utf-8", errors="ignore")
                has_kn = any(is_kannada_char(c) for c in decoded_bytes)
            except (UnicodeDecodeError, UnicodeEncodeError):
                pass
        if has_kn:
            kn_tokens.append(tok_str)
        if cleaned.startswith("<0x") or cleaned.startswith("\\x"):
            byte_tokens.append(tok_str)

    results["kannada_vocab_tokens"] = len(kn_tokens)
    results["kannada_vocab_fraction"] = round(len(kn_tokens) / len(vocab), 6)
    results["byte_fallback_tokens"] = len(byte_tokens)
    results["sample_kannada_tokens"] = kn_tokens[:30]

    # ── 2. UNK detection ──────────────────────────────────────────────────
    unk_id = tokenizer.unk_token_id
    results["unk_token_id"] = unk_id
    unk_count = 0
    total_tokens_all = 0
    for text in texts:
        ids = tokenizer.encode(text, add_special_tokens=False)
        total_tokens_all += len(ids)
        if unk_id is not None:
            unk_count += ids.count(unk_id)
    results["total_tokens_on_val"] = total_tokens_all
    results["unk_tokens_on_val"] = unk_count
    results["unk_rate"] = round(unk_count / max(total_tokens_all, 1), 6)

    # ── 3. Word-level fertility on sample words ───────────────────────────
    word_fertility = []
    for w, label in SAMPLE_WORDS:
        ids = tokenizer.encode(w, add_special_tokens=False)
        toks = tokenizer.convert_ids_to_tokens(ids)
        word_fertility.append({
            "word": w,
            "label": label,
            "num_tokens": len(ids),
            "tokens": toks,
            "tokens_per_char": round(len(ids) / max(len(w), 1), 4),
        })
    results["word_fertility"] = word_fertility

    # ── 4. Sentence-level decomposition ───────────────────────────────────
    sentence_analysis = []
    for s, label in SAMPLE_SENTENCES:
        ids = tokenizer.encode(s, add_special_tokens=False)
        toks = tokenizer.convert_ids_to_tokens(ids)
        words = s.split()
        sentence_analysis.append({
            "sentence": s,
            "label": label,
            "num_words": len(words),
            "num_tokens": len(ids),
            "tokens_per_word": round(len(ids) / max(len(words), 1), 4),
            "tokens": toks,
        })
    results["sentence_analysis"] = sentence_analysis

    # ── 5. Validation-set-wide fertility stats ────────────────────────────
    tok_per_word_list = []
    tok_per_char_list = []
    char_per_tok_list = []
    for text in texts:
        if not text.strip():
            continue
        ids = tokenizer.encode(text, add_special_tokens=False)
        n_tok = len(ids)
        n_words = len(text.split())
        n_chars = len(text)
        if n_words > 0:
            tok_per_word_list.append(n_tok / n_words)
        if n_chars > 0:
            tok_per_char_list.append(n_tok / n_chars)
            char_per_tok_list.append(n_chars / max(n_tok, 1))

    results["val_fertility"] = {
        "mean_tokens_per_word": round(float(np.mean(tok_per_word_list)), 4),
        "median_tokens_per_word": round(float(np.median(tok_per_word_list)), 4),
        "std_tokens_per_word": round(float(np.std(tok_per_word_list)), 4),
        "mean_tokens_per_char": round(float(np.mean(tok_per_char_list)), 4),
        "mean_chars_per_token": round(float(np.mean(char_per_tok_list)), 4),
    }
    # store raw for plotting
    results["_tok_per_word_raw"] = tok_per_word_list
    results["_tok_per_char_raw"] = tok_per_char_list

    return results


# ── Visualisation ───────────────────────────────────────────────────────────
LUMMA_COLOR = "#6C5CE7"
QWEN_COLOR  = "#00B894"
BG_COLOR    = "#1A1A2E"
CARD_COLOR  = "#16213E"
TEXT_COLOR  = "#E0E0E0"
GRID_COLOR  = "#2A2A4A"


def setup_style():
    plt.rcParams.update({
        "figure.facecolor": BG_COLOR,
        "axes.facecolor": CARD_COLOR,
        "axes.edgecolor": GRID_COLOR,
        "axes.labelcolor": TEXT_COLOR,
        "axes.grid": True,
        "grid.color": GRID_COLOR,
        "grid.alpha": 0.4,
        "xtick.color": TEXT_COLOR,
        "ytick.color": TEXT_COLOR,
        "text.color": TEXT_COLOR,
        "font.size": 11,
        "font.family": "sans-serif",
    })


def plot_word_fertility(lumma_res, qwen_res, vis_dir):
    """Bar chart: tokens-per-word for each sample Kannada word."""
    setup_style()
    labels = [w["label"] for w in lumma_res["word_fertility"]]
    lumma_vals = [w["num_tokens"] for w in lumma_res["word_fertility"]]
    qwen_vals = [w["num_tokens"] for w in qwen_res["word_fertility"]]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(14, 6))
    bars1 = ax.bar(x - width/2, lumma_vals, width, label=f'Lumma ({lumma_res["vocab_size"]//1000}K vocab)',
                   color=LUMMA_COLOR, edgecolor="white", linewidth=0.5, zorder=3)
    bars2 = ax.bar(x + width/2, qwen_vals, width, label=f'Qwen ({qwen_res["vocab_size"]//1000}K vocab)',
                   color=QWEN_COLOR, edgecolor="white", linewidth=0.5, zorder=3)

    # Value labels
    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.15,
                str(int(bar.get_height())), ha='center', va='bottom',
                fontsize=10, fontweight='bold', color=LUMMA_COLOR)
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.15,
                str(int(bar.get_height())), ha='center', va='bottom',
                fontsize=10, fontweight='bold', color=QWEN_COLOR)

    ax.set_xlabel("Kannada Word (Romanized)", fontsize=13, fontweight='bold')
    ax.set_ylabel("Number of Tokens", fontsize=13, fontweight='bold')
    ax.set_title("Token Count per Kannada Word -- Lumma vs Qwen", fontsize=15, fontweight='bold', pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10, rotation=20, ha='right')
    ax.legend(fontsize=11, loc='upper left', framealpha=0.7)
    ax.yaxis.set_major_locator(mticker.MaxNLocator(integer=True))

    plt.tight_layout()
    path = vis_dir / "tokenizer_word_fertility.png"
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  [OK] Saved {path.name}")
    return str(path)


def plot_sentence_fertility(lumma_res, qwen_res, vis_dir):
    """Horizontal bar chart: tokens per sentence."""
    setup_style()
    labels = [s["label"] for s in lumma_res["sentence_analysis"]]
    lumma_vals = [s["num_tokens"] for s in lumma_res["sentence_analysis"]]
    qwen_vals = [s["num_tokens"] for s in qwen_res["sentence_analysis"]]

    y = np.arange(len(labels))
    height = 0.35

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.barh(y - height/2, lumma_vals, height, label='Lumma', color=LUMMA_COLOR,
            edgecolor="white", linewidth=0.5, zorder=3)
    ax.barh(y + height/2, qwen_vals, height, label='Qwen', color=QWEN_COLOR,
            edgecolor="white", linewidth=0.5, zorder=3)

    # Ratio annotations
    for i in range(len(labels)):
        ratio = qwen_vals[i] / max(lumma_vals[i], 1)
        ax.text(max(lumma_vals[i], qwen_vals[i]) + 1, y[i],
                f"{ratio:.1f}x", ha='left', va='center', fontsize=9,
                color="#FFD93D", fontweight='bold')

    ax.set_xlabel("Number of Tokens", fontsize=13, fontweight='bold')
    ax.set_title("Sentence Tokenization -- Lumma vs Qwen", fontsize=15, fontweight='bold', pad=15)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    ax.legend(fontsize=11, loc='lower right', framealpha=0.7)
    ax.invert_yaxis()

    plt.tight_layout()
    path = vis_dir / "tokenizer_sentence_fertility.png"
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  [OK] Saved {path.name}")
    return str(path)


def plot_fertility_distribution(lumma_res, qwen_res, vis_dir):
    """Overlapped histogram of tokens-per-word across the validation set."""
    setup_style()
    fig, ax = plt.subplots(figsize=(10, 6))

    bins = np.linspace(0, max(
        max(lumma_res["_tok_per_word_raw"], default=1),
        max(qwen_res["_tok_per_word_raw"], default=1)
    ) * 1.05, 40)

    ax.hist(lumma_res["_tok_per_word_raw"], bins=bins, alpha=0.65, label='Lumma',
            color=LUMMA_COLOR, edgecolor="white", linewidth=0.5, zorder=3)
    ax.hist(qwen_res["_tok_per_word_raw"], bins=bins, alpha=0.65, label='Qwen',
            color=QWEN_COLOR, edgecolor="white", linewidth=0.5, zorder=3)

    # Mean lines
    lumma_mean = np.mean(lumma_res["_tok_per_word_raw"])
    qwen_mean = np.mean(qwen_res["_tok_per_word_raw"])
    ax.axvline(lumma_mean, color=LUMMA_COLOR, linestyle='--', linewidth=2,
               label=f'Lumma mean: {lumma_mean:.2f}')
    ax.axvline(qwen_mean, color=QWEN_COLOR, linestyle='--', linewidth=2,
               label=f'Qwen mean: {qwen_mean:.2f}')

    ax.set_xlabel("Tokens per Word (per validation document)", fontsize=13, fontweight='bold')
    ax.set_ylabel("Count", fontsize=13, fontweight='bold')
    ax.set_title("Fertility Distribution — Validation Set", fontsize=15, fontweight='bold', pad=15)
    ax.legend(fontsize=11, framealpha=0.7)

    plt.tight_layout()
    path = vis_dir / "tokenizer_fertility_distribution.png"
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  [OK] Saved {path.name}")
    return str(path)


def plot_vocab_coverage(lumma_res, qwen_res, vis_dir):
    """Pie/donut charts showing Kannada token share in each vocab."""
    setup_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    for ax, res, color, name in [
        (ax1, lumma_res, LUMMA_COLOR, "Lumma"),
        (ax2, qwen_res, QWEN_COLOR, "Qwen"),
    ]:
        kn = res["kannada_vocab_tokens"]
        other = res["vocab_size"] - kn
        wedges, texts, autotexts = ax.pie(
            [kn, other],
            labels=[f"Kannada\n({kn:,})", f"Other\n({other:,})"],
            colors=[color, "#555555"],
            autopct='%1.1f%%',
            startangle=90,
            pctdistance=0.75,
            wedgeprops=dict(width=0.4, edgecolor=BG_COLOR, linewidth=2),
        )
        for t in texts + autotexts:
            t.set_color(TEXT_COLOR)
            t.set_fontsize(10)
        ax.set_title(f"{name} ({res['vocab_size']//1000}K vocab)", fontsize=13, fontweight='bold')

    fig.suptitle("Kannada Token Coverage in Vocabulary", fontsize=15, fontweight='bold', y=1.02)
    plt.tight_layout()
    path = vis_dir / "tokenizer_vocab_coverage.png"
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  [OK] Saved {path.name}")
    return str(path)


def plot_summary_dashboard(lumma_res, qwen_res, vis_dir):
    """Summary comparison dashboard — key metrics side-by-side."""
    setup_style()
    fig, axes = plt.subplots(1, 4, figsize=(16, 5))

    metrics = [
        ("Vocab Size", lumma_res["vocab_size"], qwen_res["vocab_size"], ""),
        ("Kannada Tokens\nin Vocab", lumma_res["kannada_vocab_tokens"], qwen_res["kannada_vocab_tokens"], ""),
        ("Avg Tokens\nper Word", lumma_res["val_fertility"]["mean_tokens_per_word"],
         qwen_res["val_fertility"]["mean_tokens_per_word"], ""),
        ("Total Tokens\n(Validation Set)", lumma_res["total_tokens_on_val"],
         qwen_res["total_tokens_on_val"], ""),
    ]

    for ax, (label, lv, qv, unit) in zip(axes, metrics):
        x = [0, 1]
        vals = [lv, qv]
        colors = [LUMMA_COLOR, QWEN_COLOR]
        bars = ax.bar(x, vals, color=colors, edgecolor="white", linewidth=0.5, width=0.6, zorder=3)

        for bar, val in zip(bars, vals):
            if isinstance(val, float):
                txt = f"{val:.2f}"
            elif val >= 1000:
                txt = f"{val:,.0f}"
            else:
                txt = str(val)
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(vals)*0.02,
                    txt, ha='center', va='bottom', fontsize=10, fontweight='bold', color=TEXT_COLOR)

        ax.set_xticks(x)
        ax.set_xticklabels(["Lumma", "Qwen"], fontsize=10)
        ax.set_title(label, fontsize=11, fontweight='bold', pad=10)
        ax.set_ylim(0, max(vals) * 1.25)

    fig.suptitle("Tokenizer Deep-Dive -- Lumma vs Qwen Summary",
                 fontsize=15, fontweight='bold', y=1.03)
    plt.tight_layout()
    path = vis_dir / "tokenizer_summary_dashboard.png"
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  [OK] Saved {path.name}")
    return str(path)


# ── Main ────────────────────────────────────────────────────────────────────
def main():
    # Fix Windows terminal encoding
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    print("=" * 60)
    print("  Tokenizer Deep-Dive: Lumma vs Qwen on Kannada")
    print("=" * 60)

    # Load tokenizers
    from transformers import AutoTokenizer

    print("\n>> Loading Lumma tokenizer ...")
    lumma_tok = AutoTokenizer.from_pretrained(
        "FrontiersMind/Lumma-0.6B-Base", trust_remote_code=True
    )
    print(f"  Vocab size: {lumma_tok.vocab_size:,}")

    print(">> Loading Qwen tokenizer ...")
    qwen_tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B")
    print(f"  Vocab size: {qwen_tok.vocab_size:,}")

    # Load validation texts
    print(f"\n>> Loading validation data from {VAL_FILE} ...")
    val_texts = load_validation_texts(VAL_FILE, max_lines=200)
    print(f"  Loaded {len(val_texts)} documents")

    # Run analyses
    print("\n>> Analysing Lumma tokenizer ...")
    lumma_res = analyse_tokenizer(lumma_tok, "Lumma-0.6B", val_texts)

    print(">> Analysing Qwen tokenizer ...")
    qwen_res = analyse_tokenizer(qwen_tok, "Qwen2.5-1.5B", val_texts)

    # Print key findings
    print("\n" + "-" * 60)
    print("  KEY FINDINGS")
    print("-" * 60)
    print(f"  {'Metric':<35} {'Lumma':>10} {'Qwen':>10}")
    print(f"  {'-'*35} {'-'*10} {'-'*10}")
    print(f"  {'Vocab size':<35} {lumma_res['vocab_size']:>10,} {qwen_res['vocab_size']:>10,}")
    print(f"  {'Kannada tokens in vocab':<35} {lumma_res['kannada_vocab_tokens']:>10,} {qwen_res['kannada_vocab_tokens']:>10,}")
    print(f"  {'Kannada vocab fraction':<35} {lumma_res['kannada_vocab_fraction']:>10.4f} {qwen_res['kannada_vocab_fraction']:>10.4f}")
    print(f"  {'Byte-fallback tokens':<35} {lumma_res['byte_fallback_tokens']:>10,} {qwen_res['byte_fallback_tokens']:>10,}")
    print(f"  {'UNK rate on validation':<35} {lumma_res['unk_rate']:>10.4f} {qwen_res['unk_rate']:>10.4f}")
    print(f"  {'Total tokens (validation)':<35} {lumma_res['total_tokens_on_val']:>10,} {qwen_res['total_tokens_on_val']:>10,}")
    print(f"  {'Mean tokens/word (val)':<35} {lumma_res['val_fertility']['mean_tokens_per_word']:>10.2f} {qwen_res['val_fertility']['mean_tokens_per_word']:>10.2f}")
    print(f"  {'Mean chars/token (val)':<35} {lumma_res['val_fertility']['mean_chars_per_token']:>10.2f} {qwen_res['val_fertility']['mean_chars_per_token']:>10.2f}")

    print("\n  Word-level fertility (sample Kannada words):")
    print(f"  {'Word':<25} {'Lumma':>6} {'Qwen':>6} {'Ratio':>7}")
    for lw, qw in zip(lumma_res["word_fertility"], qwen_res["word_fertility"]):
        ratio = qw["num_tokens"] / max(lw["num_tokens"], 1)
        print(f"  {lw['word']:<25} {lw['num_tokens']:>6} {qw['num_tokens']:>6} {ratio:>6.1f}x")

    # Save JSON results (strip raw arrays for cleanliness)
    lumma_save = {k: v for k, v in lumma_res.items() if not k.startswith("_")}
    qwen_save = {k: v for k, v in qwen_res.items() if not k.startswith("_")}
    combined = {"lumma": lumma_save, "qwen": qwen_save}

    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(combined, f, ensure_ascii=False, indent=2)
    print(f"\n  [OK] Results saved to {RESULTS_PATH}")

    # Generate visualizations
    print("\n>> Generating visualizations ...")
    chart_paths = []
    chart_paths.append(plot_word_fertility(lumma_res, qwen_res, VIS_DIR))
    chart_paths.append(plot_sentence_fertility(lumma_res, qwen_res, VIS_DIR))
    chart_paths.append(plot_fertility_distribution(lumma_res, qwen_res, VIS_DIR))
    chart_paths.append(plot_vocab_coverage(lumma_res, qwen_res, VIS_DIR))
    chart_paths.append(plot_summary_dashboard(lumma_res, qwen_res, VIS_DIR))

    print(f"\n{'=' * 60}")
    print(f"  Done! {len(chart_paths)} charts saved to {VIS_DIR}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
