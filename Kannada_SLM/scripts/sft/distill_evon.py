"""scripts/sft/distill_evon_vllm.py

Production Gnani-Evon -> Kannada SFT distillation through a local vLLM
OpenAI-compatible server.

Pipeline:
    Kannada Wikipedia -> clean passage -> Gnani-Evon via vLLM
    -> JSON QA -> quality filters -> dedup -> JSONL

The writer is single-threaded, so concurrent workers never write the same
JSONL file. Existing accepted samples are loaded on startup, making the run
resumable. The final file is capped at exactly --target samples.

Server:
    http://localhost:8000/v1
    gnani/gnani-evon-v3.3-30B-A3B

Recommended full run:
    python scripts/sft/distill_evon_vllm.py --target 3000 --workers 32

Smoke test:
    python scripts/sft/distill_evon_vllm.py --target 20 --workers 4
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import re
from pathlib import Path
from typing import Any

from datasets import load_dataset
from openai import AsyncOpenAI


logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(message)s",
    datefmt="%H:%M:%S",
)
LOG = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
OUTPUT_DIR = PROJECT_ROOT / "data" / "sft"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_FILE = OUTPUT_DIR / "train_sft_evon_vllm.jsonl"

VLLM_BASE_URL = "http://localhost:8000/v1"
DEFAULT_MODEL = "gnani/gnani-evon-v3.3-30B-A3B"

TEACHER_SYSTEM = """ನೀವು ಕನ್ನಡದ ಭಾಷಾ ತಜ್ಞ. ನಿಮ್ಮ ಕೆಲಸ: ಕೊಟ್ಟ ಕನ್ನಡ ಪ್ಯಾರಾಗ್ರಾಫ್‌ನಿಂದ ಒಂದು ನೈಸರ್ಗಿಕ ಪ್ರಶ್ನೋತ್ತರ ಜೋಡಿ ತಯಾರಿಸಿ.

ನಿಯಮಗಳು:
1. ಪ್ರಶ್ನೆ ಮತ್ತು ಉತ್ತರ ಎರಡೂ ಸ್ಪಷ್ಟ ಕನ್ನಡದಲ್ಲಿರಬೇಕು.
2. ಇಂಗ್ಲಿಷ್ ವಾಕ್ಯ ರಚನೆ (SVO) ಭಾಷಾಂತರಿಸಬೇಡಿ.
3. ನಿಮ್ಮ ಉತ್ತರವು ಕೇವಲ 1-2 ಪದಗಳಾಗಿರಬಾರದು.
4. ಉತ್ತರವು ಸಂಪೂರ್ಣ ವಾಕ್ಯಗಳಲ್ಲಿರಬೇಕು ಮತ್ತು 15 ರಿಂದ 45 ಪದಗಳಷ್ಟು ಉದ್ದವಿರಬೇಕು.
5. ಉತ್ತರವು ಕೊಟ್ಟ ಪ್ಯಾರಾಗ್ರಾಫ್‌ನ ಮಾಹಿತಿಯನ್ನೇ ಆಧರಿಸಿರಬೇಕು. ಹೊರಗಿನ ಮಾಹಿತಿಯನ್ನು ಊಹಿಸಬೇಡಿ.
6. ಯಾವುದೇ ಯೋಚನೆ, ವಿವರಣೆ ಅಥವಾ <think> ಟ್ಯಾಗ್ ಬರೆಯಬೇಡಿ.
7. JSON ಮಾತ್ರ ಔಟ್‌ಪುಟ್ ಮಾಡಿ:
{"question": "...", "answer": "..."}"""

PROMPT_TEMPLATE = """ಈ ಕನ್ನಡ ಪ್ಯಾರಾಗ್ರಾಫ್ ಓದಿ, ಪ್ಯಾರಾಗ್ರಾಫ್‌ನಲ್ಲಿರುವ ಮಾಹಿತಿಯಿಂದ ಮಾತ್ರ ಒಂದು ಸ್ಪಷ್ಟ ಮತ್ತು ನೈಸರ್ಗಿಕ ಪ್ರಶ್ನೋತ್ತರ ಜೋಡಿ ಮಾಡಿ.

ಪ್ಯಾರಾಗ್ರಾಫ್:
{passage}

JSON ಉತ್ತರ (question ಮತ್ತು answer ಮಾತ್ರ):"""

KANNADA_RE = re.compile(r"[\u0C80-\u0CFF]")
THINK_TAG_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
BAD_PREFIXES = (
    "sure",
    "certainly",
    "of course",
    "here is",
    "here's",
    "the answer",
)

client: AsyncOpenAI = None  # Initialized in main() based on CLI arguments


def kannada_char_ratio(text: str) -> float:
    non_ws = re.findall(r"\S", text)
    if not non_ws:
        return 0.0
    return len(KANNADA_RE.findall(text)) / len(non_ws)


def word_count(text: str) -> int:
    return len(text.split())


def strip_think(text: str) -> str:
    return THINK_TAG_RE.sub("", text).strip()


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def question_key(text: str) -> str:
    text = normalize(text).lower()
    text = re.sub(r'[?!.,:;\-–—"\'“”‘’()\[\]{}]', "", text)
    return text


def is_valid_question(text: str) -> bool:
    wc = word_count(text)
    return (
        3 <= wc <= 40
        and kannada_char_ratio(text) >= 0.35
    )


def is_valid_answer(text: str) -> bool:
    wc = word_count(text)
    if not (15 <= wc <= 45):
        return False
    if kannada_char_ratio(text) < 0.55:
        return False
    if text.lower().strip().startswith(BAD_PREFIXES):
        return False
    return True


def load_existing() -> tuple[list[dict[str, Any]], set[str]]:
    """Load prior accepted samples so the run can resume safely."""
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()

    if not OUTPUT_FILE.exists():
        return rows, seen

    with open(OUTPUT_FILE, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                LOG.warning("Skipping malformed existing line %d", line_no)
                continue

            messages = row.get("messages")
            if not isinstance(messages, list) or len(messages) != 2:
                continue

            q = normalize(str(messages[0].get("content", "")))
            a = normalize(str(messages[1].get("content", "")))
            if not q or not a:
                continue

            key = question_key(q)
            if key in seen:
                continue

            clean = {
                "messages": [
                    {"role": "user", "content": q},
                    {"role": "assistant", "content": a},
                ]
            }
            rows.append(clean)
            seen.add(key)

    return rows, seen


def extract_json(content: str) -> dict[str, Any] | None:
    """Extract the outermost JSON object defensively."""
    content = strip_think(content)

    start = content.find("{")
    end = content.rfind("}")
    if start < 0 or end <= start:
        return None

    try:
        data = json.loads(content[start : end + 1])
    except json.JSONDecodeError:
        return None

    return data if isinstance(data, dict) else None


async def generate_qa(
    passage: str,
    model_name: str,
    semaphore: asyncio.Semaphore,
) -> dict[str, Any] | None:
    """Generate and validate one grounded QA pair."""
    passage = normalize(passage)

    # Keep the prompt small and deterministic enough for high throughput.
    user_msg = PROMPT_TEMPLATE.format(passage=passage[:900])

    async with semaphore:
        try:
            response = await client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": TEACHER_SYSTEM},
                    {"role": "user", "content": user_msg},
                ],
                temperature=0.4,
                top_p=0.85,
                max_tokens=192,
                presence_penalty=0.0,
                frequency_penalty=0.0,
                extra_body={"enable_thinking": False},
            )

            content = response.choices[0].message.content or ""
            data = extract_json(content)
            if data is None:
                return None

            q = normalize(strip_think(str(data.get("question", ""))))
            a = normalize(strip_think(str(data.get("answer", ""))))

            if not q or not a:
                return None
            if not is_valid_question(q):
                return None
            if not is_valid_answer(a):
                return None
            if question_key(q) == question_key(a):
                return None

            return {
                "messages": [
                    {"role": "user", "content": q},
                    {"role": "assistant", "content": a},
                ]
            }

        except Exception as exc:
            LOG.debug("Generation exception: %s: %s", type(exc).__name__, exc)
            return None


async def worker(
    worker_id: int,
    queue: asyncio.Queue,
    results: asyncio.Queue,
    model_name: str,
    semaphore: asyncio.Semaphore,
    stop_event: asyncio.Event,
    stats: dict[str, int],
) -> None:
    while not stop_event.is_set():
        try:
            passage = await asyncio.wait_for(queue.get(), timeout=1.0)
        except asyncio.TimeoutError:
            continue

        if passage is None:
            queue.task_done()
            break

        stats["submitted"] += 1
        result = await generate_qa(passage, model_name, semaphore)

        if result is None:
            stats["rejected"] += 1
        else:
            await results.put(result)

        queue.task_done()


async def writer(
    results: asyncio.Queue,
    seen_questions: set[str],
    existing_count: int,
    target: int,
    stats: dict[str, int],
    stop_event: asyncio.Event,
) -> None:
    """Single writer: guarantees exactly target accepted rows."""
    current = existing_count

    mode = "a"
    with open(OUTPUT_FILE, mode, encoding="utf-8") as f:
        while current < target:
            result = await results.get()

            q = result["messages"][0]["content"]
            key = question_key(q)

            if key in seen_questions:
                stats["duplicates"] += 1
                results.task_done()
                continue

            seen_questions.add(key)
            f.write(json.dumps(result, ensure_ascii=False) + "\n")
            f.flush()

            current += 1
            stats["accepted"] = current

            if current % 25 == 0 or current == target:
                LOG.info(
                    "Progress: %d/%d accepted | submitted=%d rejected=%d duplicates=%d",
                    current,
                    target,
                    stats["submitted"],
                    stats["rejected"],
                    stats["duplicates"],
                )

            results.task_done()

    stop_event.set()


async def main() -> None:
    global client
    parser = argparse.ArgumentParser(
        description="High-throughput Gnani-Evon Kannada QA distillation via vLLM"
    )
    parser.add_argument(
        "--target",
        type=int,
        default=3000,
        help="Final number of accepted samples in the output file.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=32,
        help="Number of async generation workers.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="vLLM server port.",
    )
    parser.add_argument(
        "--url",
        type=str,
        default=None,
        help="Full vLLM base URL (overrides --port if specified).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        help="Model name exposed by vLLM.",
    )
    parser.add_argument(
        "--queue-size",
        type=int,
        default=128,
        help="Maximum number of Wikipedia passages waiting for workers.",
    )
    parser.add_argument(
        "--max-concurrent-requests",
        type=int,
        default=32,
        help="Maximum simultaneous requests sent to vLLM.",
    )
    args = parser.parse_args()

    base_url = args.url or f"http://localhost:{args.port}/v1"
    client = AsyncOpenAI(base_url=base_url, api_key="empty")

    if args.target <= 0:
        raise ValueError("--target must be > 0")
    if args.workers <= 0:
        raise ValueError("--workers must be > 0")

    existing_rows, seen_questions = load_existing()

    if len(existing_rows) >= args.target:
        LOG.info(
            "Output already contains %d valid unique samples; target is %d. Nothing to do.",
            len(existing_rows),
            args.target,
        )
        return

    LOG.info(
        "Starting Gnani-Evon vLLM distillation: target=%d, workers=%d",
        args.target,
        args.workers,
    )
    LOG.info("Endpoint: %s | Model: %s", base_url, args.model)
    LOG.info("Existing accepted samples: %d", len(existing_rows))

    try:
        models = await client.models.list()
        model_ids = [m.id for m in models.data]
        if args.model not in model_ids:
            LOG.warning(
                "Requested model '%s' not returned by /models. Available: %s",
                args.model,
                model_ids,
            )
        LOG.info("Connected to vLLM successfully.")
    except Exception as exc:
        LOG.error(
            "Could not connect to vLLM at %s: %s",
            base_url,
            exc,
        )
        return

    dataset = load_dataset(
        "wikimedia/wikipedia",
        "20231101.kn",
        split="train",
        streaming=True,
    )

    queue: asyncio.Queue = asyncio.Queue(maxsize=max(args.queue_size, args.workers))
    results: asyncio.Queue = asyncio.Queue(maxsize=max(args.workers * 2, 64))
    semaphore = asyncio.Semaphore(args.max_concurrent_requests)
    stop_event = asyncio.Event()

    stats = {
        "submitted": 0,
        "accepted": len(existing_rows),
        "rejected": 0,
        "duplicates": 0,
    }

    writer_task = asyncio.create_task(
        writer(
            results,
            seen_questions,
            len(existing_rows),
            args.target,
            stats,
            stop_event,
        )
    )

    worker_tasks = [
        asyncio.create_task(
            worker(
                i,
                queue,
                results,
                args.model,
                semaphore,
                stop_event,
                stats,
            )
        )
        for i in range(args.workers)
    ]

    LOG.info("Streaming Kannada Wikipedia passages...")

    try:
        for item in dataset:
            if stop_event.is_set():
                break

            text = normalize(item.get("text", ""))
            if len(text) < 300:
                continue

            # Require enough Kannada content before spending teacher inference.
            if len(KANNADA_RE.findall(text)) < 100:
                continue

            # Skip very long / reference-heavy pages where the first paragraph
            # is unlikely to form a clean standalone QA source.
            paragraphs = [
                normalize(p)
                for p in re.split(r"\n{2,}", text)
                if len(normalize(p)) >= 300
            ]
            if not paragraphs:
                continue

            # Prefer a single coherent paragraph rather than arbitrary 600 chars.
            passage = max(paragraphs[:8], key=len)
            if len(passage) > 1500:
                passage = passage[:1500]

            await queue.put(passage)

            # Keep the producer from flooding the queue once enough requests
            # are in flight near the target.
            if stats["submitted"] >= args.target * 3:
                # A high rejection rate can require more than 3x attempts.
                # Wait for current work before deciding whether more passages
                # are needed.
                await asyncio.sleep(0.05)

    finally:
        for _ in range(args.workers):
            await queue.put(None)

        await queue.join()

        # Workers may have produced final results after the target was reached.
        # The writer deliberately stops at exactly target; drain remaining
        # result messages so tasks terminate cleanly.
        for task in worker_tasks:
            await task

        if not writer_task.done():
            stop_event.set()

        try:
            await asyncio.wait_for(writer_task, timeout=10)
        except asyncio.TimeoutError:
            writer_task.cancel()

    final_rows, _ = load_existing()

    total_attempts = stats["submitted"]
    rejection_rate = (
        stats["rejected"] / max(1, total_attempts) * 100
    )

    LOG.info("=" * 72)
    LOG.info("Generation complete.")
    LOG.info("Final samples: %d/%d", len(final_rows), args.target)
    LOG.info("Attempts: %d", total_attempts)
    LOG.info("Rejected: %d", stats["rejected"])
    LOG.info("Duplicates: %d", stats["duplicates"])
    LOG.info("Rejection rate: %.1f%%", rejection_rate)
    LOG.info("Output: %s", OUTPUT_FILE)
    LOG.info("=" * 72)

    if len(final_rows) < args.target:
        LOG.warning(
            "Target was not reached. Re-run the same command; the script resumes "
            "from the existing JSONL."
        )


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        LOG.info("Interrupted. Existing accepted samples remain on disk.")
