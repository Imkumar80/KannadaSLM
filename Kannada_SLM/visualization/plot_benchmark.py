"""Generate visual reports for the real-corpus tokenizer benchmark."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
OUTPUT = ROOT / "visualization" / "outputs"
SUMMARY = RESULTS / "real_corpus_tokenizer_summary.csv"
DOCUMENTS = RESULTS / "real_corpus_sentence_results.csv"
WORDS = RESULTS / "real_corpus_word_results.csv"

COLORS = {
    "kannada": "#0B6E4F",
    "qwen": "#D97706",
    "rumik": "#B42318",
}
ORDER = ["kannada", "qwen", "rumik"]
LABELS = {"kannada": "Kannada", "qwen": "Qwen", "rumik": "Rumik"}


def read_csv(path):
    with path.open("r", encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def style_axes(axis):
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.grid(axis="y", color="#D9E2E8", linewidth=0.8)
    axis.set_axisbelow(True)


def save_figure(figure, name):
    figure.tight_layout()
    figure.savefig(OUTPUT / f"{name}.png", dpi=220, bbox_inches="tight")
    figure.savefig(OUTPUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(figure)


def bar_chart(summary, field, title, ylabel, name, percent=False):
    values = [float(summary[tokenizer][field]) for tokenizer in ORDER]
    if percent:
        values = [value * 100 for value in values]

    figure, axis = plt.subplots(figsize=(8.5, 5.2))
    bars = axis.bar(
        [LABELS[tokenizer] for tokenizer in ORDER],
        values,
        color=[COLORS[tokenizer] for tokenizer in ORDER],
        width=0.62,
    )
    axis.set_title(title, loc="left", fontsize=16, fontweight="bold")
    axis.set_ylabel(ylabel)
    style_axes(axis)
    for bar, value in zip(bars, values):
        suffix = "%" if percent else ""
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:,.1f}{suffix}",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    save_figure(figure, name)


def document_distribution(documents):
    figure, axis = plt.subplots(figsize=(9, 5.4))
    for tokenizer in ORDER:
        rows = [row for row in documents if row["tokenizer"] == tokenizer]
        values = [float(row["tokens_per_kannada_character"]) for row in rows]
        axis.hist(
            values,
            bins=28,
            alpha=0.52,
            color=COLORS[tokenizer],
            label=LABELS[tokenizer],
        )
    axis.set_title("Document-level token density", loc="left", fontsize=16, fontweight="bold")
    axis.set_xlabel("Tokens per Kannada character")
    axis.set_ylabel("Number of documents")
    axis.legend(frameon=False)
    style_axes(axis)
    save_figure(figure, "document_token_density")


def word_distribution(words):
    figure, axis = plt.subplots(figsize=(9, 5.4))
    for tokenizer in ORDER:
        rows = [row for row in words if row["tokenizer"] == tokenizer]
        values = np.array([int(row["tokens"]) for row in rows])
        clipped = np.minimum(values, 30)
        axis.hist(
            clipped,
            bins=np.arange(0.5, 31.5, 1),
            alpha=0.5,
            color=COLORS[tokenizer],
            label=LABELS[tokenizer],
        )
    axis.set_title("Word fragmentation distribution", loc="left", fontsize=16, fontweight="bold")
    axis.set_xlabel("Tokens per word (values above 30 grouped at 30)")
    axis.set_ylabel("Number of Kannada words")
    axis.legend(frameon=False)
    style_axes(axis)
    save_figure(figure, "word_fragmentation_distribution")


def efficiency_summary(summary):
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    labels = [LABELS[tokenizer] for tokenizer in ORDER]
    colors = [COLORS[tokenizer] for tokenizer in ORDER]

    axes[0].bar(labels, [float(summary[tokenizer]["tokens"]) / 1_000_000 for tokenizer in ORDER], color=colors)
    axes[0].set_title("Total tokens", loc="left", fontweight="bold")
    axes[0].set_ylabel("Millions of tokens")

    axes[1].bar(labels, [float(summary[tokenizer]["characters_per_token"]) for tokenizer in ORDER], color=colors)
    axes[1].set_title("Characters represented per token", loc="left", fontweight="bold")
    axes[1].set_ylabel("Characters per token")

    for axis in axes:
        style_axes(axis)
    save_figure(figure, "efficiency_overview")


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    summary_rows = read_csv(SUMMARY)
    summary = {row["tokenizer"]: row for row in summary_rows}
    documents = read_csv(DOCUMENTS)
    words = read_csv(WORDS)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.titlesize": 16,
        "axes.labelsize": 11,
        "figure.facecolor": "white",
    })

    bar_chart(summary, "tokens", "Total tokens on the Sangraha benchmark", "Tokens", "total_tokens")
    bar_chart(summary, "tokens_per_kannada_character", "Tokenizer density for Kannada text", "Tokens per Kannada character", "tokens_per_kannada_character")
    bar_chart(summary, "tokens_per_word", "Average fragmentation of Kannada words", "Tokens per word", "tokens_per_word")
    bar_chart(summary, "single_token_percent", "Kannada words encoded as one token", "Words (%)", "single_token_words", percent=True)
    bar_chart(summary, "four_plus_tokens_percent", "Kannada words requiring four or more tokens", "Words (%)", "high_fragmentation_words", percent=True)
    efficiency_summary(summary)
    document_distribution(documents)
    word_distribution(words)

    print(f"Created visualization files in {OUTPUT}")


if __name__ == "__main__":
    main()