import os
import json
import csv
import re

from transformers import AutoTokenizer
from tokenizers import Tokenizer


# ============================================================
# CONFIG
# ============================================================

TARGET_KANNADA_CHARS = 1_000_000

CORPUS_CANDIDATES = [
    "data/deduped/sangraha_kan_deduped.jsonl",
    "data/filtered/sangraha_kan_filtered.jsonl",
    "data/clean/sangraha_kan_clean.jsonl",
    "data/raw/sangraha_kan.jsonl",
]

OUTPUT_DIR = "results"

QWEN_MODEL = "Qwen/Qwen2.5-1.5B"
RUMIK_MODEL = "rumik-ai/rumik-oss-1"
KANNADA_MODEL = "ruthuvikas1998/kannada-tokenizer"


# ============================================================
# KANNADA DETECTION
# ============================================================

KANNADA_RE = re.compile(r"[\u0C80-\u0CFF]")


def count_kannada(text):
    return len(KANNADA_RE.findall(text))


def count_nonspace_chars(text):
    return len(re.sub(r"\s", "", text))


def count_words(text):
    return len(re.findall(r"\S+", text))


def get_words(text):
    return re.findall(r"\S+", text)


# ============================================================
# FIND CORPUS
# ============================================================

def find_corpus():

    for path in CORPUS_CANDIDATES:

        if os.path.exists(path):

            print("\nFound corpus:")
            print(f"  {path}")

            return path

    print("\nERROR: No Sangraha JSONL found.")

    print("\nLooked for:")

    for path in CORPUS_CANDIDATES:
        print(f"  {path}")

    print("\nRun this to find your JSONL files:")

    print(r"dir /s /b data\*.jsonl")

    raise FileNotFoundError(
        "Sangraha JSONL not found."
    )


# ============================================================
# LOAD TOKENIZERS
# ============================================================

def load_tokenizers():

    print("\nLoading tokenizers...")

    # --------------------------------------------------------
    # QWEN
    # --------------------------------------------------------

    print("Loading Qwen...")

    qwen = AutoTokenizer.from_pretrained(
        QWEN_MODEL,
        trust_remote_code=True
    )

    # --------------------------------------------------------
    # RUMIK
    # --------------------------------------------------------

    print("Loading Rumik...")

    rumik = AutoTokenizer.from_pretrained(
        RUMIK_MODEL,
        trust_remote_code=True
    )

    # --------------------------------------------------------
    # KANNADA TOKENIZER
    # --------------------------------------------------------

    print("Loading Kannada tokenizer...")

    kannada = Tokenizer.from_pretrained(
        KANNADA_MODEL
    )

    # --------------------------------------------------------
    # VOCABULARY SIZES
    # --------------------------------------------------------

    print("\nTokenizer vocabulary sizes:")

    print(f"Qwen:    {len(qwen):,}")
    print(f"Rumik:   {len(rumik):,}")
    print(f"Kannada: {kannada.get_vocab_size():,}")

    return {
        "qwen": qwen,
        "rumik": rumik,
        "kannada": kannada
    }


# ============================================================
# TOKENIZE
# ============================================================

def tokenize(tokenizer_name, tokenizer, text):

    # --------------------------------------------------------
    # STANDALONE TOKENIZERS
    # --------------------------------------------------------

    if tokenizer_name == "kannada":

        encoding = tokenizer.encode(
            text,
            add_special_tokens=False
        )

        return encoding.ids

    # --------------------------------------------------------
    # HUGGING FACE TOKENIZERS
    # --------------------------------------------------------

    return tokenizer.encode(
        text,
        add_special_tokens=False
    )


# ============================================================
# COLLECT CORPUS
# ============================================================

def collect_corpus(path):

    print("\nCollecting corpus...")

    documents = []

    total_kannada_chars = 0
    total_chars = 0
    total_docs = 0

    with open(
        path,
        "r",
        encoding="utf-8"
    ) as f:

        for line in f:

            try:

                obj = json.loads(line)

            except json.JSONDecodeError:

                continue

            text = obj.get(
                "text",
                ""
            )

            if not text:
                continue

            kannada_chars = count_kannada(text)

            if kannada_chars == 0:
                continue

            characters = count_nonspace_chars(
                text
            )

            documents.append({
                "document_id": obj.get(
                    "doc_id",
                    total_docs
                ),
                "text": text,
                "kannada_chars": kannada_chars,
                "characters": characters
            })

            total_kannada_chars += kannada_chars
            total_chars += characters
            total_docs += 1

            # Stop after approximately 1M
            # Kannada characters.

            if (
                total_kannada_chars
                >= TARGET_KANNADA_CHARS
            ):
                break

    print("\nCorpus selected:")

    print(
        f"Documents:        {total_docs:,}"
    )

    print(
        f"Characters:       {total_chars:,}"
    )

    print(
        f"Kannada chars:    {total_kannada_chars:,}"
    )

    return documents


# ============================================================
# ANALYZE ONE TOKENIZER
# ============================================================

def analyze_tokenizer(
    name,
    tokenizer,
    documents
):

    print(
        f"\nAnalyzing tokenizer: {name}"
    )

    total_chars = 0
    total_kannada_chars = 0
    total_words = 0
    total_tokens = 0

    kannada_words = 0

    single_token_words = 0
    two_or_less_tokens = 0
    four_plus_tokens = 0

    word_token_counts = []

    sentence_results = []
    word_results = []

    # ========================================================
    # DOCUMENT LOOP
    # ========================================================

    for i, doc in enumerate(documents):

        text = doc["text"]

        chars = count_nonspace_chars(
            text
        )

        kannada_chars = count_kannada(
            text
        )

        words = count_words(
            text
        )

        tokens = tokenize(
            name,
            tokenizer,
            text
        )

        num_tokens = len(tokens)

        # ----------------------------------------------------
        # AGGREGATE
        # ----------------------------------------------------

        total_chars += chars
        total_kannada_chars += kannada_chars
        total_words += words
        total_tokens += num_tokens

        # ----------------------------------------------------
        # DOCUMENT RESULTS
        # ----------------------------------------------------

        sentence_results.append({

            "document_id":
                doc["document_id"],

            "tokenizer":
                name,

            "characters":
                chars,

            "kannada_characters":
                kannada_chars,

            "words":
                words,

            "tokens":
                num_tokens,

            "tokens_per_character":
                (
                    num_tokens / chars
                    if chars
                    else 0
                ),

            "tokens_per_kannada_character":
                (
                    num_tokens / kannada_chars
                    if kannada_chars
                    else 0
                ),

            "tokens_per_word":
                (
                    num_tokens / words
                    if words
                    else 0
                ),

            "characters_per_token":
                (
                    chars / num_tokens
                    if num_tokens
                    else 0
                )
        })

        # ----------------------------------------------------
        # WORD LEVEL
        # ----------------------------------------------------

        for word in get_words(text):

            word_kannada_chars = count_kannada(
                word
            )

            # Only analyze words containing Kannada.

            if word_kannada_chars == 0:
                continue

            kannada_words += 1

            word_tokens = tokenize(
                name,
                tokenizer,
                word
            )

            word_token_count = len(
                word_tokens
            )

            word_token_counts.append(
                word_token_count
            )

            if word_token_count == 1:

                single_token_words += 1

            if word_token_count <= 2:

                two_or_less_tokens += 1

            if word_token_count >= 4:

                four_plus_tokens += 1

            word_results.append({

                "tokenizer":
                    name,

                "word":
                    word,

                "characters":
                    len(word),

                "kannada_characters":
                    word_kannada_chars,

                "tokens":
                    word_token_count
            })

        # ----------------------------------------------------
        # PROGRESS
        # ----------------------------------------------------

        if (i + 1) % 1000 == 0:

            print(
                f"  processed "
                f"{i + 1:,} documents"
            )

    # ========================================================
    # AGGREGATE METRICS
    # ========================================================

    if word_results:

        valid_word_results = [
            w
            for w in word_results
            if w["tokens"] > 0
        ]

    else:

        valid_word_results = []

    if valid_word_results:

        average_characters_per_token = (
            sum(
                len(w["word"]) / w["tokens"]
                for w in valid_word_results
            )
            / len(valid_word_results)
        )

    else:

        average_characters_per_token = 0

    summary = {

        "tokenizer":
            name,

        "documents":
            len(documents),

        "characters":
            total_chars,

        "kannada_characters":
            total_kannada_chars,

        "words":
            total_words,

        "tokens":
            total_tokens,

        "tokens_per_character":
            (
                total_tokens / total_chars
                if total_chars
                else 0
            ),

        "tokens_per_kannada_character":
            (
                total_tokens
                / total_kannada_chars
                if total_kannada_chars
                else 0
            ),

        "tokens_per_word":
            (
                total_tokens / total_words
                if total_words
                else 0
            ),

        "characters_per_token":
            (
                total_chars / total_tokens
                if total_tokens
                else 0
            ),

        "kannada_words":
            kannada_words,

        "single_token_words":
            single_token_words,

        "single_token_percent":
            (
                100
                * single_token_words
                / kannada_words
                if kannada_words
                else 0
            ),

        "two_or_less_tokens_percent":
            (
                100
                * two_or_less_tokens
                / kannada_words
                if kannada_words
                else 0
            ),

        "four_plus_tokens_percent":
            (
                100
                * four_plus_tokens
                / kannada_words
                if kannada_words
                else 0
            ),

        "average_tokens_per_word":
            (
                sum(word_token_counts)
                / len(word_token_counts)
                if word_token_counts
                else 0
            ),

        "average_characters_per_token":
            average_characters_per_token
    }

    return (
        summary,
        sentence_results,
        word_results
    )


# ============================================================
# SAVE CSV
# ============================================================

def save_csv(
    path,
    rows
):

    if not rows:
        return

    directory = os.path.dirname(path)

    if directory:
        os.makedirs(
            directory,
            exist_ok=True
        )

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=rows[0].keys()
        )

        writer.writeheader()

        writer.writerows(rows)

    print(
        f"Saved: {path}"
    )


# ============================================================
# PRINT SUMMARY
# ============================================================

def print_summary(results):

    print("\n")

    print("=" * 110)

    print(
        "TOKENIZER COMPARISON — "
        "REAL SANGRAHA CORPUS"
    )

    print("=" * 110)

    print()

    print(
        f"{'Tokenizer':<12}"
        f"{'Chars':>14}"
        f"{'Kan chars':>14}"
        f"{'Words':>12}"
        f"{'Tokens':>14}"
        f"{'Tok/char':>12}"
        f"{'Tok/Kan':>12}"
        f"{'Tok/word':>12}"
        f"{'Char/tok':>12}"
    )

    print("-" * 110)

    for r in results:

        print(
            f"{r['tokenizer']:<12}"
            f"{r['characters']:>14,}"
            f"{r['kannada_characters']:>14,}"
            f"{r['words']:>12,}"
            f"{r['tokens']:>14,}"
            f"{r['tokens_per_character']:>12.4f}"
            f"{r['tokens_per_kannada_character']:>12.4f}"
            f"{r['tokens_per_word']:>12.4f}"
            f"{r['characters_per_token']:>12.4f}"
        )

    print("=" * 110)


# ============================================================
# RELATIVE COMPARISON
# ============================================================

def print_relative(results):

    lookup = {
        r["tokenizer"]: r
        for r in results
    }

    qwen = lookup["qwen"]
    rumik = lookup["rumik"]
    kannada = lookup["kannada"]

    print("\n")

    print("=" * 80)

    print(
        "RELATIVE TOKEN EFFICIENCY"
    )

    print("=" * 80)

    # --------------------------------------------------------
    # Helper
    # --------------------------------------------------------

    def difference(a, b):

        if b == 0:
            return 0

        return (
            100 * (a - b) / b
        )

    # ========================================================
    # RUMIK VS QWEN
    # ========================================================

    rumik_token_change = difference(
        rumik["tokens"],
        qwen["tokens"]
    )

    rumik_tok_char_change = difference(
        rumik["tokens_per_character"],
        qwen["tokens_per_character"]
    )

    print("\nRumik vs Qwen:")

    print(
        f"  Token count change: "
        f"{rumik_token_change:+.2f}%"
    )

    print(
        f"  Tokens/char change: "
        f"{rumik_tok_char_change:+.2f}%"
    )

    # ========================================================
    # KANNADA TOKENIZER VS QWEN
    # ========================================================

    kannada_token_change = difference(
        kannada["tokens"],
        qwen["tokens"]
    )

    kannada_tok_char_change = difference(
        kannada["tokens_per_character"],
        qwen["tokens_per_character"]
    )

    print(
        "\nKannada tokenizer vs Qwen:"
    )

    print(
        f"  Token count change: "
        f"{kannada_token_change:+.2f}%"
    )

    print(
        f"  Tokens/char change: "
        f"{kannada_tok_char_change:+.2f}%"
    )

    # ========================================================
    # RUMIK VS KANNADA TOKENIZER
    # ========================================================

    if kannada["tokens"] > 0:

        ratio = (
            rumik["tokens"]
            / kannada["tokens"]
        )

        print(
            f"\nRumik requires "
            f"{ratio:.2f}x "
            f"the tokens of the "
            f"Kannada tokenizer."
        )

    print("=" * 80)


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n")
    print("=" * 80)
    print("KANNADA TOKENIZER REAL-CORPUS BENCHMARK")
    print("=" * 80)

    # --------------------------------------------------------
    # Create output directory
    # --------------------------------------------------------

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    # --------------------------------------------------------
    # Find Sangraha
    # --------------------------------------------------------

    corpus_path = find_corpus()

    # --------------------------------------------------------
    # Load tokenizers
    # --------------------------------------------------------

    tokenizers = load_tokenizers()

    # --------------------------------------------------------
    # Select 1M Kannada characters
    # --------------------------------------------------------

    documents = collect_corpus(
        corpus_path
    )

    if not documents:

        raise RuntimeError(
            "No Kannada documents found."
        )

    # --------------------------------------------------------
    # Analyze
    # --------------------------------------------------------

    all_summaries = []
    all_sentence_results = []
    all_word_results = []

    for name, tokenizer in tokenizers.items():

        (
            summary,
            sentence_results,
            word_results
        ) = analyze_tokenizer(
            name,
            tokenizer,
            documents
        )

        all_summaries.append(
            summary
        )

        all_sentence_results.extend(
            sentence_results
        )

        all_word_results.extend(
            word_results
        )

    # ========================================================
    # SAVE RESULTS
    # ========================================================

    save_csv(
        os.path.join(
            OUTPUT_DIR,
            "real_corpus_tokenizer_summary.csv"
        ),
        all_summaries
    )

    save_csv(
        os.path.join(
            OUTPUT_DIR,
            "real_corpus_sentence_results.csv"
        ),
        all_sentence_results
    )

    save_csv(
        os.path.join(
            OUTPUT_DIR,
            "real_corpus_word_results.csv"
        ),
        all_word_results
    )

    # ========================================================
    # PRINT RESULTS
    # ========================================================

    print_summary(
        all_summaries
    )

    print_relative(
        all_summaries
    )

    print("\nDONE.")

    print(
        "\nResults are in:"
    )

    print(
        f"  {OUTPUT_DIR}\\"
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()