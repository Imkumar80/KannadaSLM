"""
Create comparison charts for Base Qwen vs LoRA-CPT evaluation results.

Input:
    evaluations/cpt_comparison.json

Output:
    visualization/outputs/
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


# ---------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent
INPUT = ROOT / "evaluations" / "cpt_comparison.json"
OUTPUT = ROOT / "visualization" / "outputs"

LABELS = {
    "base": "Base Qwen",
    "lora_cpt": "LoRA CPT",
}

COLORS = {
    "base": "#64748B",
    "lora_cpt": "#0B6E4F",
}


# ---------------------------------------------------------------------
# Plot styling
# ---------------------------------------------------------------------

def style_vertical(axis):
    """Style for vertical bar charts."""
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.grid(
        axis="y",
        color="#D9E2E8",
        linewidth=0.8,
    )
    axis.set_axisbelow(True)


def style_horizontal(axis):
    """Style for horizontal bar charts."""
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.grid(
        axis="x",
        color="#D9E2E8",
        linewidth=0.8,
    )
    axis.set_axisbelow(True)


def save_figure(figure, name):
    """Save chart as PNG and PDF."""
    OUTPUT.mkdir(parents=True, exist_ok=True)

    figure.tight_layout()

    figure.savefig(
        OUTPUT / f"{name}.png",
        dpi=220,
        bbox_inches="tight",
    )

    figure.savefig(
        OUTPUT / f"{name}.pdf",
        bbox_inches="tight",
    )

    plt.close(figure)


# ---------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------

def load_data():
    """Load and validate the evaluation JSON."""
    if not INPUT.exists():
        raise FileNotFoundError(
            f"Evaluation file not found:\n{INPUT}"
        )

    with INPUT.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if "runs" not in data:
        raise KeyError("JSON does not contain 'runs'.")

    runs = data["runs"]

    for run_name in ("base", "lora_cpt"):
        if run_name not in runs:
            raise KeyError(
                f"JSON does not contain '{run_name}' run."
            )

    return data


# ---------------------------------------------------------------------
# Loss / perplexity chart
# ---------------------------------------------------------------------

def plot_loss_perplexity(runs):
    """Create validation loss and perplexity comparison."""

    labels = [
        LABELS["base"],
        LABELS["lora_cpt"],
    ]

    losses = [
        runs["base"]["validation"]["loss"],
        runs["lora_cpt"]["validation"]["loss"],
    ]

    perplexities = [
        runs["base"]["validation"]["perplexity"],
        runs["lora_cpt"]["validation"]["perplexity"],
    ]

    figure, axes = plt.subplots(
        1,
        2,
        figsize=(10, 4.8),
    )

    charts = [
        (
            axes[0],
            losses,
            "Validation loss",
            "Cross-entropy",
        ),
        (
            axes[1],
            perplexities,
            "Validation perplexity",
            "Perplexity",
        ),
    ]

    for axis, values, title, ylabel in charts:

        bars = axis.bar(
            labels,
            values,
            color=[
                COLORS["base"],
                COLORS["lora_cpt"],
            ],
            width=0.55,
        )

        axis.set_title(
            title,
            loc="left",
            fontweight="bold",
        )

        axis.set_ylabel(ylabel)

        style_vertical(axis)

        # Add value labels above bars
        for bar, value in zip(bars, values):
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{value:.3f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    save_figure(
        figure,
        "cpt_loss_perplexity",
    )


# ---------------------------------------------------------------------
# Proxy metrics
# ---------------------------------------------------------------------

CATEGORY_LABELS = {
    "kannada_generation": "Kannada generation",
    "kannada_qa": "Kannada QA",
    "conversation_context_retention": "Conversation context",
    "code_mixing": "Code mixing",
    "reasoning_kannada": "Kannada reasoning",
    "english_comparison": "English comparison",
}


METRIC_SPECS = [
    (
        "nonempty_rate",
        "Nonempty response rate",
        "Fraction of prompts producing a response",
    ),
    (
        "kannada_char_ratio",
        "Kannada character ratio",
        "Fraction of non-space output characters in Kannada script",
    ),
    (
        "unique_word_ratio",
        "Unique word ratio",
        "Unique whitespace-separated words divided by all words",
    ),
]


def get_categories(runs):
    """Return categories available in both runs."""

    base_metrics = runs["base"].get("proxy_metrics", {})
    cpt_metrics = runs["lora_cpt"].get("proxy_metrics", {})

    categories = [
        category
        for category in CATEGORY_LABELS
        if category in base_metrics and category in cpt_metrics
    ]

    if not categories:
        raise ValueError(
            "No common proxy-metric categories found "
            "between Base Qwen and LoRA CPT."
        )

    return categories


def plot_proxy_metric(runs, categories, metric, title, subtitle):
    """Create one horizontal comparison chart."""

    base_values = [
        runs["base"]["proxy_metrics"][category][metric]
        for category in categories
    ]

    cpt_values = [
        runs["lora_cpt"]["proxy_metrics"][category][metric]
        for category in categories
    ]

    positions = np.arange(len(categories))

    figure, axis = plt.subplots(
        figsize=(10, 6.4)
    )

    # Base Qwen
    base_bars = axis.barh(
        positions + 0.18,
        base_values,
        height=0.32,
        label=LABELS["base"],
        color=COLORS["base"],
    )

    # LoRA CPT
    cpt_bars = axis.barh(
        positions - 0.18,
        cpt_values,
        height=0.32,
        label=LABELS["lora_cpt"],
        color=COLORS["lora_cpt"],
    )

    axis.set_yticks(
        positions,
        [
            CATEGORY_LABELS[category]
            for category in categories
        ],
    )

    axis.set_xlim(0, 1.12)

    axis.set_xlabel("Score (0 to 1)")

    axis.set_title(
        title,
        loc="left",
        fontsize=17,
        fontweight="bold",
    )

    axis.text(
        0,
        1.02,
        subtitle,
        transform=axis.transAxes,
        fontsize=10,
        color="#52606D",
    )

    axis.legend(
        loc="lower right",
        frameon=False,
    )

    axis.invert_yaxis()

    style_horizontal(axis)

    # Add values to bars
    for bar, value in zip(base_bars, base_values):
        axis.text(
            value + 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.2f}",
            va="center",
            fontsize=9,
        )

    for bar, value in zip(cpt_bars, cpt_values):
        axis.text(
            value + 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.2f}",
            va="center",
            fontsize=9,
        )

    save_figure(
        figure,
        f"cpt_{metric}",
    )


# ---------------------------------------------------------------------
# Compact overview
# ---------------------------------------------------------------------

def plot_compact_overview(runs, categories):
    """Create compact Kannada-character-ratio overview."""

    metric = "kannada_char_ratio"

    base_values = [
        runs["base"]["proxy_metrics"][category][metric]
        for category in categories
    ]

    cpt_values = [
        runs["lora_cpt"]["proxy_metrics"][category][metric]
        for category in categories
    ]

    positions = np.arange(len(categories))

    figure, axis = plt.subplots(
        figsize=(10, 6.2)
    )

    axis.barh(
        positions + 0.18,
        base_values,
        height=0.32,
        label=LABELS["base"],
        color=COLORS["base"],
    )

    axis.barh(
        positions - 0.18,
        cpt_values,
        height=0.32,
        label=LABELS["lora_cpt"],
        color=COLORS["lora_cpt"],
    )

    axis.set_yticks(
        positions,
        [
            CATEGORY_LABELS[category]
            for category in categories
        ],
    )

    axis.set_xlim(0, 1.12)

    axis.set_xlabel("Score (0 to 1)")

    axis.set_title(
        "Kannada character ratio by evaluation category",
        loc="left",
        fontsize=17,
        fontweight="bold",
        pad=16,
    )

    axis.legend(
        loc="lower right",
        frameon=False,
    )

    axis.invert_yaxis()

    style_horizontal(axis)

    save_figure(
        figure,
        "cpt_generation_proxy_metrics",
    )


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main():

    print(f"Loading evaluation results from:\n{INPUT}")

    data = load_data()

    runs = data["runs"]

    print("Generating validation charts...")
    plot_loss_perplexity(runs)

    categories = get_categories(runs)

    print("Generating proxy metric charts...")

    for metric, title, subtitle in METRIC_SPECS:

        # Skip missing metrics instead of crashing
        if not all(
            metric in runs[run]["proxy_metrics"][category]
            for run in ("base", "lora_cpt")
            for category in categories
        ):
            print(
                f"Skipping '{metric}' "
                f"(metric missing from JSON)."
            )
            continue

        plot_proxy_metric(
            runs,
            categories,
            metric,
            title,
            subtitle,
        )

    print("Generating compact overview...")
    plot_compact_overview(
        runs,
        categories,
    )

    print(
        f"\nCharts created successfully in:\n{OUTPUT}"
    )


if __name__ == "__main__":
    main()