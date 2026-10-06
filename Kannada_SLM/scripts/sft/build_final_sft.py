"""Build the final Kannada SFT mixture for Lumma-0.6B.

Sources:
  1) adityabanerjee13/indic-sft-mini (Kannada)
  2) Cognitive-Lab/Kannada-Instruct-dataset
  3) Cognitive-Lab/Aya_Kannada
  4) local Gnani-Evon JSONL
  5) local voice/Kanglish JSONL

The public sources are streamed where possible. Every example is normalized to:
    {"messages": [{"role": "user", ...}, {"role": "assistant", ...}]}

Default training mixture:
    8000 Indic SFT Mini
    3000 Cognitive-Lab Kannada-Instruct
    3000 Aya Kannada
    3000 Gnani-Evon
    3000 voice/Kanglish
    = 20000 train examples

A 10% held-out validation pool is sampled per component before global
deduplication. The script never invents or rewrites answers.

Example:
  python scripts/sft/build_final_sft.py \
      --voice-files data/sft/voice/*.jsonl \
      --gnani-file data/sft/train_sft_evon_vllm.jsonl

Notes:
  - Cognitive-Lab's dataset may require accepting its Hugging Face access
    conditions/login.
  - Aya_Kannada is streamed and filtered to Kannada/native-script examples.
  - If a component cannot supply enough quality examples, the script fails
    rather than silently changing the requested mixture.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import logging
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

from datasets import load_dataset


LOG = logging.getLogger("build_final_sft")
KN_RE = re.compile(r"[\u0C80-\u0CFF]")
LATIN_RE = re.compile(r"[A-Za-z]")
SPACE_RE = re.compile(r"\s+")
BAD_RE = re.compile(
    r"(?:<\/?think>|<\/?analysis>|\\boxed\{|\\begin\{|\\end\{|"
    r"\bI(?:'|’)m sorry\b|\bI don(?:'|’)t know\b)",
    re.IGNORECASE,
)


def norm(text: Any) -> str:
    return SPACE_RE.sub(" ", str(text or "")).strip()


def words(text: str) -> int:
    return len(norm(text).split())


def kn_ratio(text: str) -> float:
    text = norm(text)
    chars = [c for c in text if not c.isspace()]
    if not chars:
        return 0.0
    return len(KN_RE.findall(text)) / len(chars)


def stable_key(messages: list[dict[str, str]]) -> str:
    raw = "||".join(f"{m['role']}:{norm(m['content']).lower()}" for m in messages)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def valid_messages(messages: Any, *, min_answer_words: int = 5,
                   max_answer_words: int = 120,
                   min_kn_ratio: float = 0.35) -> bool:
    if not isinstance(messages, list):
        return False
    usable = [m for m in messages if isinstance(m, dict)]
    if len(usable) < 2:
        return False
    if usable[0].get("role") != "user" or usable[-1].get("role") != "assistant":
        return False
    if any(m.get("role") not in {"user", "assistant"} for m in usable):
        return False
    if any(not norm(m.get("content")) for m in usable):
        return False

    answer = norm(usable[-1]["content"])
    if not (min_answer_words <= words(answer) <= max_answer_words):
        return False
    if kn_ratio(answer) < min_kn_ratio:
        return False
    if BAD_RE.search(answer):
        return False
    return True


def make_messages(user: Any, assistant: Any) -> list[dict[str, str]]:
    return [
        {"role": "user", "content": norm(user)},
        {"role": "assistant", "content": norm(assistant)},
    ]


def normalize_messages(raw: Any) -> list[dict[str, str]] | None:
    if not isinstance(raw, list):
        return None
    out = []
    for item in raw:
        if not isinstance(item, dict):
            return None
        role = norm(item.get("role")).lower()
        content = norm(item.get("content"))
        if role not in {"user", "assistant"} or not content:
            return None
        out.append({"role": role, "content": content})
    return out


def load_local_jsonl(paths: list[str]) -> list[dict[str, Any]]:
    rows = []
    expanded = []
    for p in paths:
        expanded.extend(glob.glob(p))
    for path in sorted(set(expanded)):
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                messages = normalize_messages(row.get("messages"))
                if messages and valid_messages(messages):
                    rows.append({
                        "messages": messages,
                        "source": row.get("source", Path(path).stem),
                        "task": row.get("task", "unknown"),
                    })
    return rows


def reservoir(stream: Iterable[dict[str, Any]], n: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    buf: list[dict[str, Any]] = []
    seen = 0
    for item in stream:
        seen += 1
        if len(buf) < n:
            buf.append(item)
        else:
            j = rng.randrange(seen)
            if j < n:
                buf[j] = item
    return buf


def stream_indic(target: int, seed: int) -> list[dict[str, Any]]:
    ds = load_dataset(
        "adityabanerjee13/indic-sft-mini",
        split="train",
        streaming=True,
    )

    def rows():
        for row in ds:
            if row.get("language") != "kn":
                continue
            messages = normalize_messages(row.get("messages"))
            if messages and valid_messages(messages):
                yield {
                    "messages": messages,
                    "source": f"indic_sft_mini/{row.get('source', 'unknown')}",
                    "task": row.get("task", "unknown"),
                }

    return reservoir(rows(), target, seed)


def stream_cognitive(target: int, seed: int) -> list[dict[str, Any]]:
    ds = load_dataset(
        "Cognitive-Lab/Kannada-Instruct-dataset",
        split="train",
        streaming=True,
    )

    # Prefer Kannada-output examples, with a smaller amount of Kannada-input /
    # English-output to retain useful bilingual behavior.
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    rng = random.Random(seed)
    seen = Counter()
    caps = {
        "kn_kn": max(target * 2, 6000),
        "en_kn": max(target * 2, 6000),
        "kn_en": max(target, 3000),
    }

    def add(bucket: str, item: dict[str, Any]) -> None:
        seen[bucket] += 1
        b = buckets[bucket]
        cap = caps[bucket]
        if len(b) < cap:
            b.append(item)
        else:
            j = rng.randrange(seen[bucket])
            if j < cap:
                b[j] = item

    for row in ds:
        oi = norm(row.get("original_instruction"))
        oo = norm(row.get("original_output"))
        ti = norm(row.get("translated_instruction"))
        to = norm(row.get("translated_output"))

        if not ti or not to or not oi or not oo:
            continue

        if valid_messages(make_messages(ti, to)):
            add("kn_kn", {
                "messages": make_messages(ti, to),
                "source": "cognitive_lab/kannada_instruct",
                "task": "instruction_kn_kn",
            })
        if valid_messages(make_messages(oi, to)):
            add("en_kn", {
                "messages": make_messages(oi, to),
                "source": "cognitive_lab/kannada_instruct",
                "task": "instruction_en_kn",
            })
        if valid_messages(make_messages(ti, oo), min_kn_ratio=0.10):
            add("kn_en", {
                "messages": make_messages(ti, oo),
                "source": "cognitive_lab/kannada_instruct",
                "task": "instruction_kn_en",
            })

    # 50% Kannada->Kannada, 33% English->Kannada, 17% Kannada->English.
    quotas = {
        "kn_kn": round(target * 0.50),
        "en_kn": round(target * 0.33),
    }
    quotas["kn_en"] = target - sum(quotas.values())

    out = []
    for bucket, quota in quotas.items():
        candidates = buckets[bucket]
        if len(candidates) < quota:
            raise RuntimeError(
                f"Cognitive-Lab bucket {bucket} has only {len(candidates)} "
                f"valid examples; need {quota}."
            )
        out.extend(candidates[:quota])
    rng.shuffle(out)
    return out


def stream_aya(target: int, seed: int) -> list[dict[str, Any]]:
    ds = load_dataset(
        "Cognitive-Lab/Aya_Kannada",
        split="train",
        streaming=True,
    )

    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    rng = random.Random(seed)
    seen = Counter()

    def category(task: str) -> str:
        t = (task or "").lower()
        if "question" in t or "answer" in t or "knowledge" in t:
            return "qa"
        if "summar" in t:
            return "summarization"
        if "translat" in t:
            return "translation"
        if "reason" in t:
            return "reasoning"
        if "how" in t or "instruction" in t:
            return "howto"
        return "general"

    for row in ds:
        language = norm(row.get("language")).lower()
        script = norm(row.get("script")).lower()
        user = norm(row.get("inputs"))
        answer = norm(row.get("targets"))

        # The filtered repository can contain bilingual/template metadata, so
        # use both metadata and actual Kannada script rather than trusting one.
        if language not in {"kn", "kan", "kannada"} and script not in {"knda", "kannada"}:
            if kn_ratio(user + " " + answer) < 0.45:
                continue

        messages = make_messages(user, answer)
        if not valid_messages(messages):
            continue

        cat = category(row.get("task_type", ""))
        item = {
            "messages": messages,
            "source": "cognitive_lab/aya_kannada",
            "task": cat,
        }

        # Keep a bounded reservoir per task category.
        seen[cat] += 1
        b = buckets[cat]
        cap = max(1000, target * 2)
        if len(b) < cap:
            b.append(item)
        else:
            j = rng.randrange(seen[cat])
            if j < cap:
                b[j] = item

    desired = {
        "qa": round(target * 0.27),
        "howto": round(target * 0.17),
        "reasoning": round(target * 0.13),
        "summarization": round(target * 0.10),
        "translation": round(target * 0.07),
    }
    desired["general"] = target - sum(desired.values())

    out = []
    for cat, quota in desired.items():
        if len(buckets[cat]) < quota:
            # If a rare category is unavailable, top up from other categories
            # rather than silently changing the requested total.
            LOG.warning("Aya category %s has %d; need %d. Will top up later.",
                        cat, len(buckets[cat]), quota)
            continue
        out.extend(buckets[cat][:quota])

    if len(out) < target:
        remaining = []
        for cat, rows in buckets.items():
            used = min(len(rows), desired.get(cat, 0))
            remaining.extend(rows[used:])
        if len(remaining) < target - len(out):
            raise RuntimeError(
                f"Aya_Kannada supplied only {len(out) + len(remaining)} valid "
                f"examples; need {target}."
            )
        out.extend(remaining[: target - len(out)])

    rng.shuffle(out)
    return out[:target]


def split_component(rows: list[dict[str, Any]], val_ratio: float, seed: int):
    rng = random.Random(seed)
    rows = list(rows)
    rng.shuffle(rows)
    n_val = max(1, round(len(rows) * val_ratio))
    return rows[n_val:], rows[:n_val]


def dedupe(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen = set()
    out = []
    for row in rows:
        key = stable_key(row["messages"])
        if key in seen:
            continue
        seen.add(key)
        out.append(row)
    return out


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(
                {"messages": row["messages"]},
                ensure_ascii=False,
            ) + "\n")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--indic-target", type=int, default=8000)
    p.add_argument("--cognitive-target", type=int, default=3000)
    p.add_argument("--aya-target", type=int, default=3000)
    p.add_argument("--gnani-target", type=int, default=3000)
    p.add_argument("--voice-target", type=int, default=3000)
    p.add_argument("--val-ratio", type=float, default=0.10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--gnani-file", default="data/sft/train_sft_evon_vllm.jsonl")
    p.add_argument("--voice-files", nargs="*", default=["data/sft/voice/*.jsonl"])
    p.add_argument("--output-dir", default="data/sft/final")
    return p.parse_args()


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    LOG.info("Building final Kannada SFT mixture...")
    LOG.info(
        "Targets: Indic=%d Cognitive=%d Aya=%d Gnani=%d Voice=%d",
        args.indic_target, args.cognitive_target, args.aya_target,
        args.gnani_target, args.voice_target,
    )

    components = {}

    components["indic"] = stream_indic(args.indic_target + max(200, round(args.indic_target * args.val_ratio)), args.seed)
    components["cognitive"] = stream_cognitive(args.cognitive_target + max(100, round(args.cognitive_target * args.val_ratio)), args.seed + 1)
    components["aya"] = stream_aya(args.aya_target + max(100, round(args.aya_target * args.val_ratio)), args.seed + 2)

    gnani = load_local_jsonl([args.gnani_file])
    if len(gnani) < args.gnani_target:
        raise RuntimeError(f"Gnani file has only {len(gnani)} valid examples; need {args.gnani_target}.")
    components["gnani"] = reservoir(gnani, args.gnani_target + max(100, round(args.gnani_target * args.val_ratio)), args.seed + 3)

    voice = load_local_jsonl(args.voice_files)
    if len(voice) < args.voice_target:
        raise RuntimeError(f"Voice data has only {len(voice)} valid examples; need {args.voice_target}.")
    components["voice"] = reservoir(voice, args.voice_target + max(100, round(args.voice_target * args.val_ratio)), args.seed + 4)

    train_parts = []
    val_parts = []

    for i, (name, rows) in enumerate(components.items()):
        train, val = split_component(rows, args.val_ratio, args.seed + 100 + i)

        target = {
            "indic": args.indic_target,
            "cognitive": args.cognitive_target,
            "aya": args.aya_target,
            "gnani": args.gnani_target,
            "voice": args.voice_target,
        }[name]

        if len(train) < target:
            raise RuntimeError(f"{name}: only {len(train)} train examples after split; need {target}.")

        train_parts.extend(train[:target])
        val_parts.extend(val)

    before_train = len(train_parts)
    before_val = len(val_parts)

    train_parts = dedupe(train_parts)
    val_parts = dedupe(val_parts)

    # Remove train/validation collisions.
    train_keys = {stable_key(r["messages"]) for r in train_parts}
    val_parts = [r for r in val_parts if stable_key(r["messages"]) not in train_keys]

    if len(train_parts) != before_train:
        LOG.warning("Global dedup removed %d train examples.", before_train - len(train_parts))

    if len(train_parts) < sum([
        args.indic_target, args.cognitive_target, args.aya_target,
        args.gnani_target, args.voice_target
    ]):
        raise RuntimeError(
            "Global dedup reduced the requested 20K mixture. "
            "Increase component candidate pools and rerun rather than silently "
            "duplicating examples."
        )

    rng = random.Random(args.seed)
    rng.shuffle(train_parts)
    rng.shuffle(val_parts)

    train_path = output / "train_sft_20k.jsonl"
    val_path = output / "val_sft_20k.jsonl"
    write_jsonl(train_path, train_parts)
    write_jsonl(val_path, val_parts)

    report = {
        "seed": args.seed,
        "train_count": len(train_parts),
        "validation_count": len(val_parts),
        "requested_train_count": sum([
            args.indic_target, args.cognitive_target, args.aya_target,
            args.gnani_target, args.voice_target
        ]),
        "components": {
            "indic_sft_mini": args.indic_target,
            "cognitive_lab": args.cognitive_target,
            "aya_kannada": args.aya_target,
            "gnani_evon": args.gnani_target,
            "voice_custom": args.voice_target,
        },
        "validation_pre_dedup": before_val,
        "format": "messages[user/assistant]",
    }
    with open(output / "BUILD_REPORT.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    LOG.info("Wrote %s (%d examples)", train_path, len(train_parts))
    LOG.info("Wrote %s (%d examples)", val_path, len(val_parts))
    LOG.info("Wrote %s", output / "BUILD_REPORT.json")


if __name__ == "__main__":
    main()
