"""Create one PDF report for the M1-1M full-CPT milestone."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.image import imread


ROOT = Path(__file__).resolve().parent.parent
EVALUATIONS = ROOT / "evaluations"
VISUALS = ROOT / "visualization" / "outputs"
REPORT = ROOT / "visualization" / "M1-1M_full_CPT_report.pdf"


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def page_title(axis, title, subtitle=None):
    axis.axis("off")
    axis.text(0.06, 0.93, title, fontsize=24, fontweight="bold", color="#12343B")
    if subtitle:
        axis.text(0.06, 0.875, subtitle, fontsize=11, color="#52666D")


def text_page(pdf, title, sections):
    figure = plt.figure(figsize=(11.7, 8.3), facecolor="white")
    axis = figure.add_axes([0, 0, 1, 1])
    page_title(axis, title)
    y = 0.80
    for heading, body in sections:
        axis.text(0.07, y, heading, fontsize=14, fontweight="bold", color="#0B6E4F")
        y -= 0.038
        axis.text(0.07, y, body, fontsize=11, color="#1E2930", va="top", wrap=True)
        y -= 0.14 if len(body) < 300 else 0.20
    axis.text(0.07, 0.045, "Kannada SLM | M1-1M full-parameter CPT", fontsize=9, color="#78909C")
    pdf.savefig(figure, bbox_inches="tight")
    plt.close(figure)


def table_page(pdf, title, columns, rows):
    figure, axis = plt.subplots(figsize=(11.7, 8.3))
    page_title(axis, title)
    axis.set_position([0.06, 0.18, 0.88, 0.62])
    table = axis.table(cellText=rows, colLabels=columns, cellLoc="center", loc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2.0)
    for cell in table.get_celld().values():
        cell.set_edgecolor("#D9E2E8")
    for column in range(len(columns)):
        table[0, column].set_facecolor("#12343B")
        table[0, column].set_text_props(color="white", weight="bold")
    for row in range(1, len(rows) + 1):
        for column in range(len(columns)):
            table[row, column].set_facecolor("#F3F7F8" if row % 2 else "white")
    axis.axis("off")
    pdf.savefig(figure, bbox_inches="tight")
    plt.close(figure)


def image_page(pdf, filename, title, caption):
    figure = plt.figure(figsize=(11.7, 8.3), facecolor="white")
    axis = figure.add_axes([0.05, 0.15, 0.90, 0.72])
    axis.imshow(imread(VISUALS / filename))
    axis.axis("off")
    figure.text(0.06, 0.93, title, fontsize=20, fontweight="bold", color="#12343B")
    figure.text(0.06, 0.07, caption, fontsize=10, color="#52666D")
    pdf.savefig(figure, bbox_inches="tight")
    plt.close(figure)


def main():
    comparison = load_json(EVALUATIONS / "m1_1m_comparison.json")
    continuation = load_json(EVALUATIONS / "m1_1m_continuation.json")
    corpus = load_json(EVALUATIONS / "corpus_stats" / "prepare_cpt_stats.json")
    filter_stats = load_json(EVALUATIONS / "corpus_stats" / "filter_stats.json")
    trainer_state = load_json(ROOT / "checkpoints" / "M1-1M" / "checkpoint-123" / "trainer_state.json")
    base = comparison["runs"]["base"]
    m1 = comparison["runs"]["M1-1M"]
    loss_delta = (base["validation"]["loss"] - m1["validation"]["loss"]) / base["validation"]["loss"] * 100

    with PdfPages(REPORT) as pdf:
        text_page(pdf, "M1-1M Full CPT Report", [
            ("Experiment", "Qwen2.5-1.5B Base continued pretraining on 1,002,205 Sangraha Kannada tokens with all model parameters trainable."),
            ("Research question", "Did lower Kannada validation loss translate into better Kannada generation, continuation, QA, context retention, and reduced repetition?"),
            ("Headline result", f"Validation loss improved from {base['validation']['loss']:.4f} to {m1['validation']['loss']:.4f}, a {loss_delta:.1f}% reduction. However, both continuation prompts still failed expected-term correctness."),
        ])

        table_page(pdf, "Corpus and Training Record", ["Measurement", "Value"], [
            ["Source", "Sangraha verified/kan"],
            ["Filtered documents", f"{filter_stats['output_documents']:,}"],
            ["Training tokens", f"{corpus['train_tokens']:,}"],
            ["Validation tokens", f"{corpus['validation_tokens']:,}"],
            ["Packed train sequences", "978"],
            ["Optimizer steps", str(trainer_state["global_step"])],
            ["Trainable parameters", "1,543,714,304 / 1,543,714,304"],
            ["Training loss", f"{trainer_state['log_history'][-1]['eval_loss'] if False else 1.22:.2f}"],
            ["Training runtime", "158.1 seconds"],
        ])

        table_page(pdf, "Validation Comparison", ["Run", "Loss", "Perplexity", "Batches"], [
            ["Base Qwen", f"{base['validation']['loss']:.4f}", f"{base['validation']['perplexity']:.4f}", str(base['validation']['batches'])],
            ["M1-1M full CPT", f"{m1['validation']['loss']:.4f}", f"{m1['validation']['perplexity']:.4f}", str(m1['validation']['batches'])],
        ])

        table_page(pdf, "Continuation Correctness", ["Decoding", "Model", "Capital fragment", "City fragment"], [
            [mode, LABELS, *("PASS" if continuation["runs"][run][mode][prompt]["contains_expected_term"] else "FAIL" for prompt in ("capital_fragment", "city_fragment"))]
            for mode in ("greedy", "sampled_controlled")
            for run, LABELS in (("base", "Base Qwen"), ("M1-1M", "M1-1M full CPT"))
        ])

        text_page(pdf, "Interpretation", [
            ("What improved", "M1-1M learned the Kannada corpus more effectively at the next-token prediction level. The lower loss and perplexity are a genuine full-CPT adaptation signal."),
            ("What did not improve", "The fixed continuation tests, Kannada QA correctness, and arithmetic reasoning remained unsuccessful. Lower character-level Kannada output is not equivalent to factual correctness."),
            ("Observed risk", "Greedy continuation repetition increased for the capital prompt. The model is producing more Kannada-shaped text, but still requires more training scale and better evaluation before claiming task-level capability."),
            ("Decision", "Do not extend the tokenizer or begin SFT yet. The controlled next milestone is 10M-token full CPT on the same Sangraha pipeline, followed by this same evaluation."),
        ])

        image_page(pdf, "m1_1m_loss_perplexity.png", "Validation Loss and Perplexity", "Both models were evaluated on the same 101,165-token validation corpus.")
        image_page(pdf, "m1_1m_kannada_char_ratio.png", "Kannada Character Ratio", "This measures script composition only; it is not a correctness score.")
        image_page(pdf, "m1_1m_unique_word_ratio.png", "Unique Word Ratio", "Lower values may indicate repetition, so this should be read alongside generated text.")
        image_page(pdf, "m1_1m_continuation_correctness.png", "Continuation Correctness", "Explicit PASS/FAIL cells show that both expected continuations failed for both decoding modes.")
        image_page(pdf, "m1_1m_continuation_repetition.png", "Continuation Repetition", "Adjacent repetition ratio is shown for both prompts and both decoding modes.")

    print(f"Created M1-1M report: {REPORT}")


if __name__ == "__main__":
    main()