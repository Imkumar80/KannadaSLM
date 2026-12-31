"""Compare Lumma/Qwen tokenization efficiency on one frozen Kannada JSONL.

Both tokenizers receive the same NFC-normalized text, with no special tokens.
The report stores the complete source-file SHA-256 and tokenizer identities.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from transformers import AutoTokenizer

from scripts.evaluation.evaluate_cpt import resolve_path
from scripts.reproducibility import atomic_write_json, sha256_file


LENGTH_LIMITS = (512, 1024, 2048, 4096)
CHAR_BUCKETS = ((0, 128), (128, 512), (512, 2048), (2048, None))


def summarize_token_counts(counts: list[int], limit_values=LENGTH_LIMITS) -> dict:
    if not counts:
        raise ValueError("Cannot summarize an empty token-count sample.")
    result = {
        "documents": len(counts),
        "total_tokens": sum(counts),
        "mean_tokens_per_document": statistics.mean(counts),
        "median_tokens_per_document": statistics.median(counts),
        "characters_per_token": None,
        "words_per_token": None,
        "documents_exceeding_sequence_limit_percent": {
            str(limit): 100 * sum(count > limit for count in counts) / len(counts)
            for limit in limit_values
        },
    }
    return result


def read_rows(path: Path, limit: int | None = None):
    with path.open("r", encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if limit is not None and line_no > limit:
                break
            if not line.strip():
                continue
            row = json.loads(line)
            text = row.get("text")
            if not isinstance(text, str) or not text:
                raise ValueError(f"Missing text at {path}:{line_no}")
            yield row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/cpt_200m/validation.jsonl")
    parser.add_argument("--lumma-tokenizer", default="checkpoints/lumma/M1-Lumma-100M")
    parser.add_argument("--lumma-revision", default=None)
    parser.add_argument("--qwen-tokenizer", default="Qwen/Qwen2.5-1.5B")
    parser.add_argument("--qwen-revision", default=None)
    parser.add_argument("--output-json", default="evaluations/tokenizer_benchmark/lumma_qwen_kn.json")
    parser.add_argument("--output-markdown", default="evaluations/tokenizer_benchmark/lumma_qwen_kn.md")
    parser.add_argument("--limit-documents", type=int, default=None, help="Test only; records the truncated sample explicitly")
    args = parser.parse_args()

    data_path = resolve_path(args.data)
    if not data_path.is_file():
        raise FileNotFoundError(data_path)
    lumma = AutoTokenizer.from_pretrained(args.lumma_tokenizer, revision=args.lumma_revision, trust_remote_code=True)
    qwen = AutoTokenizer.from_pretrained(args.qwen_tokenizer, revision=args.qwen_revision, trust_remote_code=True)
    tokenizers = {"lumma": lumma, "qwen": qwen}
    counts = {name: [] for name in tokenizers}
    source_domains: dict[str, dict[str, list[int]]] = defaultdict(lambda: {name: [] for name in tokenizers})
    char_buckets: dict[str, dict[str, list[int]]] = defaultdict(lambda: {name: [] for name in tokenizers})
    total_chars = total_nonspace_chars = total_words = 0
    docs = 0
    for row in read_rows(data_path, args.limit_documents):
        text = unicodedata.normalize("NFC", row["text"])
        chars = len(text)
        words = len(text.split())
        total_chars += chars
        total_nonspace_chars += sum(not c.isspace() for c in text)
        total_words += words
        docs += 1
        domain = str(row.get("domain") or row.get("source") or row.get("dataset") or "unspecified")
        bucket = next((f"{lo}-{hi}" if hi else f">={lo}" for lo, hi in CHAR_BUCKETS if chars >= lo and (hi is None or chars < hi)), "unknown")
        for name, tokenizer in tokenizers.items():
            token_count = len(tokenizer.encode(text, add_special_tokens=False))
            counts[name].append(token_count)
            source_domains[domain][name].append(token_count)
            char_buckets[bucket][name].append(token_count)

    report = {
        "schema_version": 1,
        "dataset": {
            "path": str(data_path),
            "sha256": sha256_file(data_path),
            "documents_evaluated": docs,
            "full_dataset": args.limit_documents is None,
            "limit_documents": args.limit_documents,
            "source_catalog": "data/cpt_200m/source_catalog.json",
            "normalization": "Unicode NFC before tokenization and character/word counts; original JSONL bytes remain unchanged.",
            "character_definition": "Python Unicode code points after NFC, including whitespace.",
            "word_definition": "Whitespace-delimited spans after NFC.",
        },
        "tokenizers": {},
        "source_domain_counts": {},
        "document_length_buckets": {},
        "comparison": {},
    }
    for name, tokenizer in tokenizers.items():
        stats = summarize_token_counts(counts[name])
        stats["total_characters"] = total_chars
        stats["total_nonwhitespace_characters"] = total_nonspace_chars
        stats["total_words"] = total_words
        stats["characters_per_token"] = total_chars / stats["total_tokens"]
        stats["words_per_token"] = total_words / stats["total_tokens"]
        stats["tokens_per_character"] = stats["total_tokens"] / total_chars if total_chars else None
        report["tokenizers"][name] = {
            "identifier": getattr(tokenizer, "name_or_path", args.lumma_tokenizer if name == "lumma" else args.qwen_tokenizer),
            "revision": args.lumma_revision if name == "lumma" else args.qwen_revision,
            "vocabulary_size": len(tokenizer),
            **stats,
        }
    for domain, by_tokenizer in source_domains.items():
        report["source_domain_counts"][domain] = {
            name: summarize_token_counts(values) for name, values in by_tokenizer.items() if values
        }
    for bucket, by_tokenizer in char_buckets.items():
        report["document_length_buckets"][bucket] = {
            name: summarize_token_counts(values) for name, values in by_tokenizer.items() if values
        }
    lumma_total = report["tokenizers"]["lumma"]["total_tokens"]
    qwen_total = report["tokenizers"]["qwen"]["total_tokens"]
    report["comparison"] = {
        "reference": "qwen",
        "target": "lumma",
        "token_count_reduction_from_qwen_to_lumma": (qwen_total - lumma_total) / qwen_total if qwen_total else None,
        "token_count_change_from_qwen_to_lumma_percent": 100 * (lumma_total - qwen_total) / qwen_total if qwen_total else None,
    }

    json_path, markdown_path = resolve_path(args.output_json), resolve_path(args.output_markdown)
    atomic_write_json(json_path, report)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    markdown = [
        "# Lumma and Qwen tokenizer efficiency on frozen Kannada text", "",
        f"- Dataset: `{data_path}`", f"- Dataset SHA-256: `{report['dataset']['sha256']}`",
        f"- Documents: {docs:,}", f"- Full dataset: {report['dataset']['full_dataset']}",
        "- Text handling: NFC normalization; no special tokens added.", "",
        "| Metric | Lumma | Qwen |", "|---|---:|---:|",
        f"| Total tokens | {lumma_total:,} | {qwen_total:,} |",
        f"| Mean tokens/document | {report['tokenizers']['lumma']['mean_tokens_per_document']:.3f} | {report['tokenizers']['qwen']['mean_tokens_per_document']:.3f} |",
        f"| Median tokens/document | {report['tokenizers']['lumma']['median_tokens_per_document']:.1f} | {report['tokenizers']['qwen']['median_tokens_per_document']:.1f} |",
        f"| Characters/token | {report['tokenizers']['lumma']['characters_per_token']:.4f} | {report['tokenizers']['qwen']['characters_per_token']:.4f} |",
        f"| Words/token | {report['tokenizers']['lumma']['words_per_token']:.4f} | {report['tokenizers']['qwen']['words_per_token']:.4f} |",
        f"| Token-count reduction Qwen → Lumma | {report['comparison']['token_count_reduction_from_qwen_to_lumma']:.2%} | — |",
        "", "Perplexity is not reported here. Any language-model loss comparison must use each model's own tokenizer and must not be interpreted as a direct cross-tokenizer ranking.",
    ]
    markdown_path.write_text("\n".join(markdown) + "\n", encoding="utf-8")
    print(f"JSON: {json_path}\nMarkdown: {markdown_path}")


if __name__ == "__main__":
    main()
