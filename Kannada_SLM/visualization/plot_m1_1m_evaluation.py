"""Visualize Base Qwen versus the full-parameter M1-1M evaluation."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
EVALUATION = ROOT / "evaluations" / "m1_1m_comparison.json"
CONTINUATION = ROOT / "evaluations" / "m1_1m_continuation.json"
OUTPUT = ROOT / "visualization" / "outputs"
LABELS = {"base": "Base Qwen", "M1-1M": "M1-1M full CPT"}
COLORS = {"base": "#64748B", "M1-1M": "#0B6E4F"}
RUNS = ["base", "M1-1M"]


def style(axis, direction="y"):
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.grid(axis=direction, color="#D9E2E8", linewidth=0.8)
    axis.set_axisbelow(True)


def save(figure, name):
    figure.tight_layout()
    figure.savefig(OUTPUT / f"{name}.png", dpi=220, bbox_inches="tight")
    figure.savefig(OUTPUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(figure)


def grouped_bars(axis, values, title, ylabel, ylim=None):
    positions = np.arange(len(next(iter(values.values()))))
    width = 0.36
    for offset, run in zip((-width / 2, width / 2), RUNS):
        bars = axis.bar(
            positions + offset,
            values[run],
            width,
            label=LABELS[run],
            color=COLORS[run],
        )
        for bar, value in zip(bars, values[run]):
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.02,
                f"{value:.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    axis.set_title(title, loc="left", fontweight="bold")
    axis.set_ylabel(ylabel)
    axis.set_ylim(*(ylim or (0, 1.15)))
    style(axis)


def main():
    evaluation = json.loads(EVALUATION.read_text(encoding="utf-8"))
    continuation = json.loads(CONTINUATION.read_text(encoding="utf-8"))
    runs = evaluation["runs"]
    OUTPUT.mkdir(parents=True, exist_ok=True)

    figure, axes = plt.subplots(1, 2, figsize=(10, 4.8))
    loss_values = {run: [runs[run]["validation"]["loss"]] for run in RUNS}
    perplexity_values = {run: [runs[run]["validation"]["perplexity"]] for run in RUNS}
    positions = [0]
    width = 0.36
    for axis, values, title, ylabel in (
        (axes[0], loss_values, "Validation loss", "Cross-entropy"),
        (axes[1], perplexity_values, "Validation perplexity", "Perplexity"),
    ):
        for offset, run in zip((-width / 2, width / 2), RUNS):
            value = values[run][0]
            bar = axis.bar([offset], [value], width, label=LABELS[run], color=COLORS[run])
            axis.text(offset, value + 0.02, f"{value:.3f}", ha="center", fontsize=9)
        axis.set_xticks(positions, ["Same\n101K-token\nvalidation"])
        axis.set_title(title, loc="left", fontweight="bold")
        axis.set_ylabel(ylabel)
        style(axis)
    axes[1].legend(frameon=False)
    save(figure, "m1_1m_loss_perplexity")

    categories = list(runs["base"]["proxy_metrics"])
    category_labels = {
        "kannada_generation": "Kannada generation",
        "kannada_qa": "Kannada QA",
        "conversation_context_retention": "Conversation context",
        "code_mixing": "Code mixing",
        "reasoning_kannada": "Kannada reasoning",
        "english_comparison": "English comparison",
    }
    metrics = (
        ("kannada_char_ratio", "Kannada character ratio", "Output-script composition; not correctness"),
        ("unique_word_ratio", "Unique word ratio", "Lower values can indicate repetition"),
    )
    for metric, title, subtitle in metrics:
        figure, axis = plt.subplots(figsize=(10, 6.4))
        positions = np.arange(len(categories))
        for offset, run in zip((0.18, -0.18), RUNS):
            values = [runs[run]["proxy_metrics"][category][metric] for category in categories]
            bars = axis.barh(positions + offset, values, height=0.32, label=LABELS[run], color=COLORS[run])
            for bar, value in zip(bars, values):
                axis.text(value + 0.015, bar.get_y() + bar.get_height() / 2, f"{value:.2f}", va="center", fontsize=8)
        axis.set_yticks(positions, [category_labels[category] for category in categories])
        axis.set_xlim(0, 1.12)
        axis.set_xlabel("Score (0 to 1)")
        axis.set_title(title, loc="left", fontsize=17, fontweight="bold", pad=16)
        axis.text(0, 1.02, subtitle, transform=axis.transAxes, fontsize=10, color="#52606D")
        axis.legend(loc="lower right", frameon=False)
        axis.invert_yaxis()
        style(axis, "x")
        save(figure, f"m1_1m_{metric}")

    figure, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    prompt_labels = ["Capital fragment", "City fragment"]
    for axis, mode in zip(axes, ("greedy", "sampled_controlled")):
        matrix = np.array([
            [
                int(continuation["runs"][run][mode][prompt]["contains_expected_term"])
                for prompt in ("capital_fragment", "city_fragment")
            ]
            for run in RUNS
        ])
        axis.imshow(matrix, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
        axis.set_xticks(np.arange(2), prompt_labels)
        axis.set_yticks(np.arange(len(RUNS)), [LABELS[run] for run in RUNS])
        axis.set_title(f"Continuation correctness\n{mode.replace('_', ' ')}", fontweight="bold")
        axis.set_xlabel("Expected continuation")
        for row in range(matrix.shape[0]):
            for column in range(matrix.shape[1]):
                value = matrix[row, column]
                axis.text(
                    column,
                    row,
                    "PASS\n1/1" if value else "FAIL\n0/1",
                    ha="center",
                    va="center",
                    fontsize=11,
                    fontweight="bold",
                    color="black",
                )
        axis.tick_params(length=0)
        for spine in axis.spines.values():
            spine.set_visible(False)
    save(figure, "m1_1m_continuation_correctness")

    figure, axis = plt.subplots(figsize=(9, 5.2))
    modes = ["greedy", "sampled_controlled"]
    labels = ["Greedy\ncapital", "Greedy\ncity", "Sampled\ncapital", "Sampled\ncity"]
    for index, run in enumerate(RUNS):
        values = [
            continuation["runs"][run][mode][prompt]["repetition_ratio"]
            for mode in modes
            for prompt in ("capital_fragment", "city_fragment")
        ]
        axis.bar(np.arange(4) + (index - 0.5) * 0.36, values, 0.36, label=LABELS[run], color=COLORS[run])
        for x, value in zip(np.arange(4) + (index - 0.5) * 0.36, values):
            axis.text(x, value + 0.02, f"{value:.2f}", ha="center", fontsize=8)
    axis.set_xticks(np.arange(4), labels)
    axis.set_ylabel("Adjacent repetition ratio")
    axis.set_ylim(0, 1.15)
    axis.set_title("Continuation repetition", loc="left", fontweight="bold")
    axis.legend(frameon=False)
    style(axis)
    save(figure, "m1_1m_continuation_repetition")
    print(f"Created M1-1M evaluation charts in {OUTPUT}")


if __name__ == "__main__":
    main()