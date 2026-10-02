"""
Visualize Lumma scaling: Baseline -> 10M -> 100M CPT progression.

Generates 4 comparison charts:
  1. Loss/PPL progression (bar chart)
  2. Repetition rate comparison (10M vs 100M)
  3. Generation quality radar (by category)
  4. Summary dashboard

Usage:
    python scripts/evaluation/visualize_lumma_scaling.py
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
EVAL_DIR = PROJECT_ROOT / "evaluations"
VIS_DIR = EVAL_DIR / "visualization"
VIS_DIR.mkdir(parents=True, exist_ok=True)

# ── Colors ──────────────────────────────────────────────────────────────────
BG_COLOR = "#1A1A2E"
CARD_COLOR = "#16213E"
TEXT_COLOR = "#E0E0E0"
GRID_COLOR = "#2A2A4A"
BASE_COLOR = "#E74C3C"   # Red for baseline
M10_COLOR = "#F39C12"    # Orange for 10M
M100_COLOR = "#6C5CE7"   # Purple for 100M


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


def load_json(path):
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def plot_loss_progression(data, vis_dir):
    """Bar chart showing loss/PPL progression from baseline to 100M."""
    setup_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    stages = ["Baseline", "10M CPT", "100M CPT"]
    colors = [BASE_COLOR, M10_COLOR, M100_COLOR]

    progression = data.get("comparison_10m_vs_100m", {}).get("loss_progression", {})
    if not progression:
        print("  [SKIP] No loss progression data available")
        plt.close(fig)
        return None

    losses = [
        progression.get("baseline", {}).get("loss", 0),
        progression.get("m10", {}).get("loss", 0),
        progression.get("m100", {}).get("loss", 0),
    ]
    ppls = [
        progression.get("baseline", {}).get("perplexity", 0),
        progression.get("m10", {}).get("perplexity", 0),
        progression.get("m100", {}).get("perplexity", 0),
    ]

    # Loss chart
    bars = ax1.bar(stages, losses, color=colors, edgecolor="white", linewidth=0.5, zorder=3)
    for bar, val in zip(bars, losses):
        if val:
            ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05,
                     f"{val:.3f}", ha="center", va="bottom", fontsize=11,
                     fontweight="bold", color=TEXT_COLOR)
    ax1.set_ylabel("Validation Loss", fontsize=13, fontweight="bold")
    ax1.set_title("Loss Progression", fontsize=14, fontweight="bold")

    # PPL chart
    bars = ax2.bar(stages, ppls, color=colors, edgecolor="white", linewidth=0.5, zorder=3)
    for bar, val in zip(bars, ppls):
        if val:
            ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                     f"{val:.1f}", ha="center", va="bottom", fontsize=11,
                     fontweight="bold", color=TEXT_COLOR)
    ax2.set_ylabel("Perplexity", fontsize=13, fontweight="bold")
    ax2.set_title("Perplexity Progression", fontsize=14, fontweight="bold")

    fig.suptitle("Lumma CPT Scaling: Baseline -> 10M -> 100M",
                 fontsize=16, fontweight="bold", y=1.02)
    plt.tight_layout()
    path = vis_dir / "lumma_scaling_loss.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [OK] Saved {path.name}")
    return str(path)


def plot_repetition_comparison(m100_data, m10_eval, vis_dir):
    """Compare repetition rates between 10M and 100M."""
    setup_style()
    fig, ax = plt.subplots(figsize=(10, 6))

    # Get 100M repetition metrics
    m100_rep = m100_data.get("repetition_metrics", {})
    m100_bigram = m100_rep.get("mean_bigram_repetition", 0)
    m100_trigram = m100_rep.get("mean_trigram_repetition", 0)
    m100_unique = m100_rep.get("mean_unique_word_ratio", 0)

    # Get 10M repetition metrics from eval (compute from categories)
    m10_bigram = 0
    m10_unique = 0
    if m10_eval:
        categories = m10_eval.get("categories", {})
        rep_rates = []
        uniq_rates = []
        for cat_name, items in categories.items():
            for item in items:
                if isinstance(item, dict):
                    metrics = item.get("text_metrics", {})
                    if "bigram_repetition_rate" in metrics:
                        rep_rates.append(metrics["bigram_repetition_rate"])
                    proxy = item.get("proxy_metrics", {})
                    if "unique_word_ratio" in proxy:
                        uniq_rates.append(proxy["unique_word_ratio"])
        if rep_rates:
            m10_bigram = np.mean(rep_rates)
        if uniq_rates:
            m10_unique = np.mean(uniq_rates)

    metrics = ["Bigram Rep Rate\n(lower=better)", "Unique Word Ratio\n(higher=better)"]
    m10_vals = [m10_bigram, m10_unique]
    m100_vals = [m100_bigram, m100_unique]

    x = np.arange(len(metrics))
    width = 0.35

    ax.bar(x - width / 2, m10_vals, width, label="10M CPT", color=M10_COLOR,
           edgecolor="white", linewidth=0.5, zorder=3)
    ax.bar(x + width / 2, m100_vals, width, label="100M CPT", color=M100_COLOR,
           edgecolor="white", linewidth=0.5, zorder=3)

    for i, (v10, v100) in enumerate(zip(m10_vals, m100_vals)):
        ax.text(x[i] - width / 2, v10 + 0.01, f"{v10:.3f}", ha="center",
                fontsize=10, fontweight="bold", color=M10_COLOR)
        ax.text(x[i] + width / 2, v100 + 0.01, f"{v100:.3f}", ha="center",
                fontsize=10, fontweight="bold", color=M100_COLOR)

    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=11)
    ax.set_ylabel("Rate", fontsize=13, fontweight="bold")
    ax.set_title("Repetition / Diversity: 10M vs 100M CPT", fontsize=15, fontweight="bold", pad=15)
    ax.legend(fontsize=12, framealpha=0.7)
    ax.set_ylim(0, 1.1)

    plt.tight_layout()
    path = vis_dir / "lumma_scaling_repetition.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [OK] Saved {path.name}")
    return str(path)


def plot_generation_quality(m100_data, vis_dir):
    """Per-category generation quality metrics."""
    setup_style()
    fig, ax = plt.subplots(figsize=(12, 6))

    generations = m100_data.get("generations", [])
    if not generations:
        plt.close(fig)
        return None

    categories = {}
    for gen in generations:
        cat = gen["category"]
        if cat not in categories:
            categories[cat] = {"kn_ratio": [], "bigram_rep": [], "unique_word": []}
        qm = gen.get("quality_metrics", {})
        categories[cat]["kn_ratio"].append(qm.get("kannada_char_ratio", 0))
        categories[cat]["bigram_rep"].append(qm.get("bigram_repetition_rate", 0))
        categories[cat]["unique_word"].append(qm.get("unique_word_ratio", 0))

    cat_names = list(categories.keys())
    kn_ratios = [np.mean(categories[c]["kn_ratio"]) for c in cat_names]
    bigram_reps = [np.mean(categories[c]["bigram_rep"]) for c in cat_names]
    unique_words = [np.mean(categories[c]["unique_word"]) for c in cat_names]

    x = np.arange(len(cat_names))
    width = 0.25

    ax.bar(x - width, kn_ratios, width, label="Kannada Char Ratio", color="#6C5CE7",
           edgecolor="white", linewidth=0.5, zorder=3)
    ax.bar(x, unique_words, width, label="Unique Word Ratio", color="#00B894",
           edgecolor="white", linewidth=0.5, zorder=3)
    ax.bar(x + width, bigram_reps, width, label="Bigram Rep Rate", color="#E74C3C",
           edgecolor="white", linewidth=0.5, zorder=3)

    ax.set_xticks(x)
    ax.set_xticklabels(cat_names, fontsize=9, rotation=20, ha="right")
    ax.set_ylabel("Rate (0-1)", fontsize=13, fontweight="bold")
    ax.set_title("M1-Lumma-100M Generation Quality by Category",
                 fontsize=15, fontweight="bold", pad=15)
    ax.legend(fontsize=10, framealpha=0.7)
    ax.set_ylim(0, 1.1)

    plt.tight_layout()
    path = vis_dir / "lumma_100m_category_quality.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [OK] Saved {path.name}")
    return str(path)


def plot_summary_dashboard(m100_data, vis_dir):
    """4-panel summary dashboard."""
    setup_style()
    fig, axes = plt.subplots(1, 4, figsize=(16, 7))

    val = m100_data.get("validation", {})
    rep = m100_data.get("repetition_metrics", {})
    ctx = m100_data.get("context_coverage", {})
    exposure = m100_data.get("character_exposure", {})

    panels = [
        ("Validation\nLoss", val.get("loss", 0), M100_COLOR, ".3f"),
        ("Validation\nPerplexity", val.get("perplexity", 0), M100_COLOR, ".1f"),
        ("Mean Bigram\nRepetition Rate", rep.get("mean_bigram_repetition", 0), "#E74C3C", ".3f"),
        ("Characters\nTrained (M)", exposure.get("total_chars_trained", 0) / 1e6, "#00B894", ",.0f"),
    ]

    for ax, (label, value, color, fmt) in zip(axes, panels):
        bar = ax.bar([0], [value], color=color, edgecolor="white",
                     linewidth=0.5, width=0.4, zorder=3, alpha=0.85)

        # Format the value text
        txt = f"{value:{fmt}}"

        # Place value text inside the bar, centered vertically
        ax.text(0, value * 0.5, txt, ha="center", va="center",
                fontsize=16, fontweight="bold", color="white")

        # Remove x-axis ticks, add the metric label below
        ax.set_xticks([])
        ax.set_xlim(-0.8, 0.8)

        # Add generous headroom above bar
        ax.set_ylim(0, value * 1.3 if value > 0 else 1)

        # Title above with extra padding
        ax.set_title(label, fontsize=12, fontweight="bold", pad=18,
                     linespacing=1.3)

    fig.suptitle("M1-Lumma-100M -- Evaluation Summary",
                 fontsize=17, fontweight="bold", y=1.01)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    path = vis_dir / "lumma_100m_summary_dashboard.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [OK] Saved {path.name}")
    return str(path)


def main():
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    print("=" * 60)
    print("  Lumma Scaling Visualization")
    print("=" * 60)

    # Load data
    m100_path = EVAL_DIR / "lumma" / "M1-Lumma-100M_comprehensive.json"
    m10_eval_path = EVAL_DIR / "lumma" / "M1-Lumma-10M_eval.json"

    m100_data = load_json(m100_path)
    m10_eval = load_json(m10_eval_path)

    if not m100_data:
        print(f"  ERROR: {m100_path} not found. Run evaluate_lumma_100m.py first.")
        sys.exit(1)

    charts = []

    print("\n>> Generating charts ...")
    c = plot_loss_progression(m100_data, VIS_DIR)
    if c:
        charts.append(c)

    c = plot_repetition_comparison(m100_data, m10_eval, VIS_DIR)
    if c:
        charts.append(c)

    c = plot_generation_quality(m100_data, VIS_DIR)
    if c:
        charts.append(c)

    c = plot_summary_dashboard(m100_data, VIS_DIR)
    if c:
        charts.append(c)

    print(f"\n{'=' * 60}")
    print(f"  Done! {len(charts)} charts saved to {VIS_DIR}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
