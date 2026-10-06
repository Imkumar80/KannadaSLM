"""
scripts/sft/distill_evon_vllm.py

Async Kannada QA distillation from Gnani-Evon via a locally-served vLLM
OpenAI-compatible endpoint. Same strategy as generate_sft_with_teacher.py
(real Wikipedia passage -> teacher invents question + answer) but using
vLLM's continuous batching instead of manual HF generate() batching for
much higher throughput.

Requires a vLLM (or SGLang) server already running on localhost:8000
serving gnani/gnani-evon-v3.3-30B-A3B.

Output: train only, by design (data/sft/train_sft_evon_vllm.jsonl).
No validation split here -- combine with val data from the other
pipelines at merge time, or add --val-ratio if this becomes the sole
source for a given run.

Usage:
  python scripts/sft/distill_evon_vllm.py --target 20 --workers 4   # smoke run, read the file after
  python scripts/sft/distill_evon_vllm.py --target 5000 --workers 32
"""

import asyncio
import json
import logging
import re
import argparse
from pathlib import Path
from datasets import load_dataset
from openai import AsyncOpenAI

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s", datefmt="%H:%M:%S")


def log(msg: str):
    logging.info(msg)


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
OUTPUT_DIR = PROJECT_ROOT / "data" / "sft"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_FILE = OUTPUT_DIR / "train_sft_evon_vllm.jsonl"

TEACHER_SYSTEM = """ನೀವು ಕನ್ನಡದ ಭಾಷಾ ತಜ್ಞ. ನಿಮ್ಮ ಕೆಲಸ: ಕೊಟ್ಟ ಕನ್ನಡ ಪ್ಯಾರಾಗ್ರಾಫ್‌ನಿಂದ ಒಂದು ನೈಸರ್ಗಿಕ ಪ್ರಶ್ನೋತ್ತರ ಜೋಡಿ ತಯಾರಿಸಿ.

ನಿಯಮಗಳು:
1. ಪ್ರಶ್ನೆ ಮತ್ತು ಉತ್ತರ ಎರಡೂ ಸ್ಪಷ್ಟ ಕನ್ನಡದಲ್ಲಿರಬೇಕು
2. ಇಂಗ್ಲಿಷ್ ವಾಕ್ಯ ರಚನೆ (SVO) ಭಾಷಾಂತರಿಸಬೇಡಿ.
3. ನಿಮ್ಮ ಉತ್ತರವು ಕೇವಲ 1-2 ಪದಗಳಾಗಿರಬಾರದು.
4. ಉತ್ತರವು ಸಂಪೂರ್ಣ ವಾಕ್ಯಗಳಲ್ಲಿರಬೇಕು ಮತ್ತು 15 ರಿಂದ 45 ಪದಗಳಷ್ಟು ಉದ್ದವಿರಬೇಕು.
5. ಯಾವುದೇ ಯೋಚನೆ, ವಿವರಣೆ ಅಥವಾ <think> ಟ್ಯಾಗ್ ಬರೆಯಬೇಡಿ -- ನೇರವಾಗಿ ಕೆಳಗಿನ JSON ಮಾತ್ರ ಔಟ್‌ಪುಟ್ ಮಾಡಿ
6. JSON ಮಾತ್ರ ಔಟ್‌ಪುಟ್ ಮಾಡಿ: {"question": "...", "answer": "..."}"""

PROMPT_TEMPLATE = """ಈ ಕನ್ನಡ ಪ್ಯಾರಾಗ್ರಾಫ್ ಓದಿ ಒಂದು ಸ್ಪಷ್ಟ ಪ್ರಶ್ನೋತ್ತರ ಜೋಡಿ ಮಾಡಿ:

ಪ್ಯಾರಾಗ್ರಾಫ್:
{passage}

JSON ಉತ್ತರ (question ಮತ್ತು answer ಮಾತ್ರ):"""

KANNADA_RE = re.compile(r"[\u0C80-\u0CFF]")
THINK_TAG_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)

client = AsyncOpenAI(
    base_url="http://localhost:8000/v1",
    api_key="empty",
)


# -- Quality filters (ported from generate_sft_with_teacher.py -- don't let
#    this pipeline silently accept worse data than the other one) -----------

def kannada_char_ratio(text: str) -> float:
    non_ws = re.findall(r"\S", text)
    if not non_ws:
        return 0.0
    return len(KANNADA_RE.findall(text)) / len(non_ws)


def word_count(text: str) -> int:
    return len(text.split())


def strip_think(text: str) -> str:
    return THINK_TAG_RE.sub("", text).strip()


def is_valid_question(text: str) -> bool:
    wc = word_count(text)
    if not (3 <= wc <= 40):
        return False
    if kannada_char_ratio(text) < 0.35:
        return False
    return True


def is_valid_answer(text: str) -> bool:
    wc = word_count(text)
    if not (15 <= wc <= 45):
        return False
    if kannada_char_ratio(text) < 0.55:
        return False
    english_starts = ("sure", "certainly", "of course", "here is", "here's", "the answer")
    if text.lower().strip().startswith(english_starts):
        return False
    return True


async def generate_qa(passage: str, model_name: str) -> dict | None:
    """Call the vLLM server to generate a QA pair. Think-tags suppressed at
    the request level AND stripped defensively from the raw response before
    brace-based JSON extraction, so a reasoning block containing stray
    braces can't corrupt the parse."""
    user_msg = PROMPT_TEMPLATE.format(passage=passage[:600])

    try:
        response = await client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": TEACHER_SYSTEM},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.4,
            top_p=0.85,
            max_tokens=256,
            presence_penalty=0.0,
            frequency_penalty=0.0,  # intentionally off -- see module docstring
            extra_body={"enable_thinking": False},
        )

        content = response.choices[0].message.content.strip()
        content = strip_think(content)

        if "{" not in content or "}" not in content:
            return None

        json_str = content[content.find("{"):content.rfind("}") + 1]
        data = json.loads(json_str)

        q = strip_think(str(data.get("question", "")).strip())
        a = strip_think(str(data.get("answer", "")).strip())

        if not q or not a:
            return None
        if not is_valid_question(q):
            return None
        if not is_valid_answer(a):
            return None

        return {
            "messages": [
                {"role": "user", "content": q},
                {"role": "assistant", "content": a}
            ]
        }

    except Exception:
        return None


async def worker(queue: asyncio.Queue, out_file, model_name: str, stats: dict):
    while True:
        passage = await queue.get()
        if passage is None:
            queue.task_done()
            break

        result = await generate_qa(passage, model_name)

        if result:
            with open(out_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(result, ensure_ascii=False) + "\n")
            stats["accepted"] += 1
            if stats["accepted"] % 10 == 0:
                log(f"Progress: {stats['accepted']}/{stats['target']} samples generated "
                    f"(rejected: {stats['rejected']})")
        else:
            stats["rejected"] += 1

        queue.task_done()


async def main():
    parser = argparse.ArgumentParser(description="Distill Evon via local vLLM server")
    parser.add_argument("--target", type=int, default=100, help="Number of QA pairs to generate")
    parser.add_argument("--workers", type=int, default=32, help="Number of concurrent requests")
    parser.add_argument("--model", type=str, default="gnani/gnani-evon-v3.3-30B-A3B")
    args = parser.parse_args()

    log(f"Starting async generation targeting {args.target} samples using vLLM...")
    log(f"Endpoint: http://localhost:8000/v1 | Model: {args.model}")

    try:
        await client.models.list()
        log("Connected to vLLM server successfully!")
    except Exception:
        log("ERROR: Could not connect to vLLM. Make sure it is running on localhost:8000!")
        return

    dataset = load_dataset(
        "wikimedia/wikipedia",
        "20231101.kn",
        split="train",
        streaming=True,
    )

    queue = asyncio.Queue(maxsize=args.workers * 2)
    stats = {"accepted": 0, "rejected": 0, "target": args.target}

    workers = [
        asyncio.create_task(worker(queue, OUTPUT_FILE, args.model, stats))
        for _ in range(args.workers)
    ]

    log("Streaming dataset and feeding workers...")
    for item in dataset:
        text = item.get("text", "")
        if len(text) < 300 or len(KANNADA_RE.findall(text)) < 50:
            continue

        await queue.put(text)

        if stats["accepted"] >= args.target:
            break

    for _ in range(args.workers):
        await queue.put(None)

    await queue.join()

    rejection_rate = stats["rejected"] / max(1, stats["accepted"] + stats["rejected"]) * 100
    log(f"Generation complete! Saved {stats['accepted']} samples to {OUTPUT_FILE}")
    log(f"Rejected: {stats['rejected']} ({rejection_rate:.1f}%)")
    if rejection_rate > 50:
        log("Rejection rate is high -- worth checking a few raw responses manually "
            "(e.g. via --target 10 --workers 2) before scaling up further.")


if __name__ == "__main__":
    asyncio.run(main())