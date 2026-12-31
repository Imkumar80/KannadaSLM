"""Regenerate the README figures. Every number is copied from a results file named next to it.

Run from the repository root:  python assets/readme/make_readme_figures.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent
BLUE = "#257de0"
GRAY, INK, INK2, GRID = "#b4b4b4", "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 11, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "figure.dpi": 150, "savefig.bbox": "tight", "savefig.facecolor": "white",
})


def save(fig, name):
    fig.savefig(OUT / name)
    plt.close(fig)
    print("wrote", OUT / name)


def hbars(ax, labels, values, fmt, color=BLUE, highlight=None):
    ys = range(len(labels))
    colors = [color if highlight is None or i == highlight else GRAY for i in ys]
    ax.barh(list(ys), values, color=colors, height=0.55, edgecolor="white", linewidth=2)
    ax.set_yticks(list(ys), labels)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    for y, v in zip(ys, values):
        ax.text(v, y, "  " + fmt.format(v), va="center", color=INK, fontsize=10)
    ax.set_xlim(0, max(values) * 1.22)


# 1. Tokenizer cost ---------------------------------------------------------------
# Left: Kannada_SLM/results/real_corpus_tokenizer_summary.csv (same 870,171-character Sangraha sample)
# Right: Kannada_SLM/evaluations/tokenizer_deep_dive_results.json (CPT validation set)
fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.2), gridspec_kw={"wspace": 0.55})
hbars(a, ["kannada-tokenizer", "Qwen2.5", "Rumik-oss-1"], [6.14, 11.01, 15.45], "{:.1f}", highlight=0)
a.set_title("Same 1M-char Sangraha sample")
a.set_xlabel("tokens per word (lower is cheaper)")
hbars(b, ["Lumma-0.6B", "Qwen2.5-1.5B"], [2.14, 11.08], "{:.2f}", highlight=0)
b.set_title("CPT validation set")
b.set_xlabel("tokens per word (lower is cheaper)")
fig.suptitle("Tokens per Kannada word", x=0.125, ha="left", y=1.06, fontweight="bold", color=INK)
save(fig, "tokenizer_fertility.png")

# 2. CPT: loss improves, generation gets worse ------------------------------------
# Kannada_SLM/evaluations/lumma_cpt_200m_v2/README.md
fig, axes = plt.subplots(1, 3, figsize=(11, 3.0), gridspec_kw={"wspace": 0.45})
panels = [("Held-out loss", [3.087, 2.761], "{:.3f}"),
          ("Empty answers, of 18", [5, 12], "{:.0f}"),
          ("Repeated bigrams", [0.487, 0.686], "{:.3f}")]
for ax, (title, vals, fmt) in zip(axes, panels):
    ax.bar([0, 1], vals, color=[GRAY, BLUE], width=0.55, edgecolor="white", linewidth=2)
    ax.set_xticks([0, 1], ["Base", "200M CPT"])
    ax.grid(axis="x", visible=False)
    ax.set_title(title, fontsize=11)
    for x, v in enumerate(vals):
        ax.text(x, v, fmt.format(v), ha="center", va="bottom", color=INK, fontsize=10)
    ax.set_ylim(0, max(vals) * 1.2)
fig.suptitle("Lumma 200M CPT vs base: loss improves, generation gets worse (lower is better in all three)", x=0.125, ha="left", y=1.06, fontweight="bold", color=INK, fontsize=11)
save(fig, "cpt_loss_vs_generation.png")

# 3. SFT data curation ----------------------------------------------------------------
# kumar2235/kannada-sft-instruction-pool: generation_report.json (validator rejections, 30K stage)
# and dataset_report.json (final pools)
reasons = [("Answer too short", 2946), ("Foreign script", 2418), ("Latin text in answer", 2055),
           ("Number not in passage", 1249), ("No final punctuation", 910), ("Truncated", 444),
           ("Not grounded in passage", 230), ("No Kannada", 160), ("Other", 244)]
pools = [("Behaviour", 11681), ("Grounded", 7958), ("Multi-turn", 6784), ("Code-mixed", 5163), ("Facts", 1302)]
fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 3.8), gridspec_kw={"wspace": 0.6, "width_ratios": [1.1, 1]})
hbars(a, [r[0] for r in reasons], [r[1] for r in reasons], "{:,}", color=GRAY)
a.set_title("Teacher answers rejected by automatic checks")
a.set_xlabel("rejected answers (10,656 of 44,409 generated)")
hbars(b, [p[0] for p in pools], [p[1] for p in pools], "{:,}")
b.set_title("Final pool: 32,888 conversations")
b.set_xlabel("conversations")
save(fig, "sft_data_curation.png")
