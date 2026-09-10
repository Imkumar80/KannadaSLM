"""Create one detailed PDF study from the tokenizer benchmark outputs."""

import csv
import statistics
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.image import imread


ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
VISUALS = ROOT / "visualization" / "outputs"
PDF_PATH = ROOT / "visualization" / "kannada_tokenizer_study.pdf"

ORDER = ["kannada", "qwen", "rumik"]
LABELS = {"kannada": "Kannada", "qwen": "Qwen", "rumik": "Rumik"}
COLORS = {"kannada": "#0B6E4F", "qwen": "#D97706", "rumik": "#B42318"}


def read_csv(path):
    with path.open("r", encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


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
        y -= 0.13 if len(body) < 300 else 0.19
    axis.text(0.07, 0.045, "Kannada SLM | Real Sangraha tokenizer benchmark", fontsize=9, color="#78909C")
    pdf.savefig(figure, bbox_inches="tight")
    plt.close(figure)


def table_page(pdf, title, columns, rows, widths=None):
    figure, axis = plt.subplots(figsize=(11.7, 8.3))
    page_title(axis, title)
    axis.set_position([0.06, 0.18, 0.88, 0.62])
    table = axis.table(cellText=rows, colLabels=columns, cellLoc="center", loc="center", colWidths=widths)
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2.0)
    for cell in table.get_celld().values():
        cell.set_edgecolor("#D9E2E8")
    for column in range(len(columns)):
        cell = table[0, column]
        cell.set_facecolor("#12343B")
        cell.set_text_props(color="white", weight="bold")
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
    summary_rows = read_csv(RESULTS / "real_corpus_tokenizer_summary.csv")
    summary = {row["tokenizer"]: row for row in summary_rows}
    documents = read_csv(RESULTS / "real_corpus_sentence_results.csv")
    words = read_csv(RESULTS / "real_corpus_word_results.csv")

    document_groups = {
        tokenizer: [row for row in documents if row["tokenizer"] == tokenizer]
        for tokenizer in ORDER
    }
    word_groups = {
        tokenizer: [row for row in words if row["tokenizer"] == tokenizer]
        for tokenizer in ORDER
    }

    plt.rcParams.update({"font.family": "DejaVu Sans", "figure.facecolor": "white"})
    with PdfPages(PDF_PATH) as pdf:
        text_page(pdf, "Kannada Tokenizer Study", [
            ("Real-corpus benchmark", "A detailed comparison of the Kannada, Qwen, and Rumik tokenizers on 467 Kannada documents from the Sangraha verified/kan corpus."),
            ("Headline result", "The Kannada tokenizer produced 751,697 tokens, compared with 1,348,759 for Qwen and 1,891,796 for Rumik. It used 44.27% fewer tokens than Qwen and 60.27% fewer than Rumik."),
            ("Study status", "This report was generated directly from the saved benchmark CSV files. All figures and tables can be regenerated with the companion scripts in the visualization folder."),
        ])

        text_page(pdf, "Methodology and Corpus", [
            ("Source", "ai4bharat/sangraha, verified/kan split, streamed locally into data/raw/sangraha_kan.jsonl."),
            ("Corpus scale", "The downloader collected 1,000,309 raw characters across 468 documents. The benchmark evaluated 467 documents containing Kannada: 870,171 non-space characters and 826,565 Kannada characters."),
            ("Measurements", "Each tokenizer was run without special tokens. The study reports total tokens, tokens per Kannada character, tokens per word, characters per token, single-token words, highly fragmented words, and document-level variation."),
            ("Interpretation", "Lower token counts and lower tokens-per-character values indicate better compression for this Kannada corpus. The benchmark compares tokenization efficiency, not language-model quality or generation quality."),
        ])

        table_page(pdf, "Aggregate Tokenization Results", ["Tokenizer", "Vocab", "Tokens", "Tok/Kan char", "Tok/word", "Chars/token"], [
            [LABELS[t], "4,848" if t == "kannada" else ("151,665" if t == "qwen" else "277,406"), f"{int(summary[t]['tokens']):,}", f"{float(summary[t]['tokens_per_kannada_character']):.4f}", f"{float(summary[t]['tokens_per_word']):.3f}", f"{float(summary[t]['characters_per_token']):.3f}"]
            for t in ORDER
        ])

        qwen_tokens = float(summary["qwen"]["tokens"])
        kannada_tokens = float(summary["kannada"]["tokens"])
        rumik_tokens = float(summary["rumik"]["tokens"])
        text_page(pdf, "Relative Efficiency Findings", [
            ("Kannada vs Qwen", f"Kannada uses {qwen_tokens - kannada_tokens:,.0f} fewer tokens, a {(1 - kannada_tokens / qwen_tokens) * 100:.2f}% reduction. Qwen requires {qwen_tokens / kannada_tokens:.2f} times as many tokens."),
            ("Rumik vs Qwen", f"Rumik uses {rumik_tokens - qwen_tokens:,.0f} more tokens, a {(rumik_tokens / qwen_tokens - 1) * 100:.2f}% increase. This is consistent with stronger subword fragmentation on Kannada words."),
            ("Rumik vs Kannada", f"Rumik requires {rumik_tokens / kannada_tokens:.2f} times as many tokens as the Kannada tokenizer, or {(1 - kannada_tokens / rumik_tokens) * 100:.2f}% more token efficiency available to the Kannada tokenizer."),
            ("Practical meaning", "For a fixed context window, the Kannada tokenizer can represent substantially more Kannada text. For a fixed corpus, it also reduces the number of training-token operations and the attention burden caused by longer token sequences."),
        ])

        table_page(pdf, "Word-Level Fragmentation", ["Tokenizer", "Kannada words", "1 token", "<=2 tokens", "4+ tokens", "Median", "Maximum"], [
            [LABELS[t], f"{len(word_groups[t]):,}", f"{int(summary[t]['single_token_words']):,} ({float(summary[t]['single_token_percent']):.2f}%)", f"{float(summary[t]['two_or_less_tokens_percent']):.2f}%", f"{float(summary[t]['four_plus_tokens_percent']):.2f}%", f"{statistics.median(int(row['tokens']) for row in word_groups[t]):.0f}", f"{max(int(row['tokens']) for row in word_groups[t]):,}"]
            for t in ORDER
        ])

        table_page(pdf, "Document-Level Stability", ["Tokenizer", "Minimum", "Median", "Maximum", "Spread"], [
            [LABELS[t], f"{min(float(row['tokens_per_kannada_character']) for row in document_groups[t]):.3f}", f"{statistics.median(float(row['tokens_per_kannada_character']) for row in document_groups[t]):.3f}", f"{max(float(row['tokens_per_kannada_character']) for row in document_groups[t]):.3f}", f"{max(float(row['tokens_per_kannada_character']) for row in document_groups[t]) - min(float(row['tokens_per_kannada_character']) for row in document_groups[t]):.3f}"]
            for t in ORDER
        ])

        image_page(pdf, "efficiency_overview.png", "Efficiency Overview", "Lower total tokens and higher characters-per-token values indicate more compact representation of the benchmark corpus.")
        image_page(pdf, "tokens_per_kannada_character.png", "Token Density", "The Kannada tokenizer remains below one token per Kannada character on the aggregate benchmark.")
        image_page(pdf, "tokens_per_word.png", "Average Word Fragmentation", "Average tokens per Kannada word: Kannada 6.138, Qwen 11.013, Rumik 15.447.")
        image_page(pdf, "single_token_words.png", "Single-Token Kannada Words", "The Kannada tokenizer encodes 3.13% of analyzed Kannada words as a single token; Rumik encodes none.")
        image_page(pdf, "high_fragmentation_words.png", "High Fragmentation", "The share of Kannada words requiring four or more tokens is 83.36% for Kannada, 96.35% for Qwen, and 98.28% for Rumik.")
        image_page(pdf, "document_token_density.png", "Document-Level Distribution", "The distributions remain separated across documents, supporting the aggregate comparison rather than a single-document effect.")
        image_page(pdf, "word_fragmentation_distribution.png", "Word Fragmentation Distribution", "Values above 30 tokens are grouped at 30 for visual readability; the underlying CSV preserves every word-level result.")

        text_page(pdf, "Conclusion and Limitations", [
            ("Conclusion", "On this real Sangraha Kannada corpus, the Kannada tokenizer is substantially more efficient than both Qwen and Rumik. The result is stable at document level and visible in word-level fragmentation."),
            ("Limitations", "This is a tokenizer-efficiency study. It does not establish that the Kannada tokenizer produces better model quality, handles multilingual text better, or should replace a pretrained model without additional training and vocabulary integration experiments."),
            ("Recommended next experiment", "Train or continue pretraining the same model architecture with the Kannada tokenizer, then compare validation loss, downstream Kannada tasks, context utilization, and inference throughput against the Qwen and Rumik tokenizers."),
            ("Reproducibility", "Run: python visualization/plot_benchmark.py, then python visualization/create_study_pdf.py. The source CSVs are in results/."),
        ])

    print(f"Created study PDF: {PDF_PATH}")


if __name__ == "__main__":
    main()