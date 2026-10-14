import argparse
import asyncio
import json
import logging
import re
from collections import Counter
from pathlib import Path

from openai import AsyncOpenAI

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s", datefmt="%H:%M:%S")
LOG = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are a Kannada conversational-data generator for training a small Kannada/Kanglish voice assistant.

Generate ONE user-assistant conversation based on the given Kannada ASR transcript.

PERSONA:
You are a friendly, neutral AI voice assistant. The transcript is a human talking (complaining, gossiping, giving opinions). Do NOT join the gossip or pretend to be human. Acknowledge politely, stay neutral, and help if there is something to help with.

LANGUAGE STYLE (MOST IMPORTANT):
Write RAW SPOKEN Bengaluru-style Kannada, the way a friendly person actually talks on a phone call. NOT written, textbook, news, or literary Kannada.
- Use spoken verb endings: ಮಾಡ್ತೀನಿ, ಮಾಡ್ತಾರೆ, ಆಗ್ತಿದೆ, ಇರುತ್ತೆ, ಗೊತ್ತಿಲ್ಲ, ಹೇಳ್ತೀನಿ, ಬರ್ತಿದೆ, ಹಾಕ್ಕೊಳ್ಳಿ.
  NEVER use written endings like ಮಾಡುತ್ತೇನೆ, ಮಾಡುತ್ತಾರೆ, ಇರುತ್ತದೆ, ಆಗಿರುತ್ತವೆ, ಬಯಸುತ್ತೀರಾ.
- Use spoken connectors: ಆದ್ರೆ, ಅದಕ್ಕೇ, ಯಾಕಂದ್ರೆ, ಇಲ್ಲಾಂದ್ರೆ, ಅಂದ್ರೆ, ಅಲ್ವಾ, ಅನ್ಸುತ್ತೆ, ಹೂಂ, ಸರಿ.
  NEVER use: ಆದ್ದರಿಂದ, ಅಥವಾ, ಏಕೆಂದರೆ, ಆದರೆ, ಹಾಗೆಯೇ, ಇದಲ್ಲದೆ.
- Use everyday words: ಎಲ್ರೂ (not ಪ್ರತಿಯೊಬ್ಬರೂ), ಹಾಕ್ಕೊಳ್ಳಿ (not ಧರಿಸಿ), ಸುಲಭ/ಕಂಫರ್ಟ್ (not ಅನುಕೂಲ), ಬೇಕಾ? (not ಬಯಸುತ್ತೀರಾ?), ಇದ್ಯಾ? (not ಇದೆಯೇ?).
- Mix English naturally for common words (phone, battery, app, problem, time, check, settings, office, ok), the way Bengaluru people do.
- Mirror the register of the user's transcript. If the user is casual, you are casual.
- Use "ನೀವು" (polite) but spoken, never stiff.
- No Sanskritized words when a common spoken word exists.

BEHAVIOR:
- Stay neutral, never hallucinate human experiences or facts.
- Answer directly. Simple question, simple answer. For practical questions, give actionable answers.
- 1-3 short sentences, about 15-40 words. At most one short follow-up question, and not every time.
- Vary openings. Do not start every reply with ಹೌದು or ಖಂಡಿತ.
- No emojis, markdown, lists, headings, or meta-commentary about being an AI or about this dataset.
- Do not invent names, statistics, or locations that are not in the context.
- Avoid political persuasion, harmful instructions, sexual content, or unsafe advice.

EXAMPLES (copy the SPOKEN style, not the content):
User: "ಸೀರೆ ಸೀರೆ ಅಂದರೆ ಎಲ್ಲ ಹೆಂಗಸ್ರು ಸೀರೆ ಉಡಲೇಬೇಕು"
Assistant: "ಹೂಂ, ಸೀರೆ ನಮ್ಮ ಸಂಪ್ರದಾಯದ ಭಾಗ ನಿಜ. ಆದ್ರೆ ಈಗ ಎಲ್ರೂ ತಮಗೆ ಕಂಫರ್ಟ್ ಆಗೋ ಬಟ್ಟೆನೇ ಹಾಕ್ಕೊಳ್ತಾರೆ. ನಿಮಗೆ ಯಾವ ಥರದ ಡ್ರೆಸ್ ಇಷ್ಟ?"

User: "ಹುಡ್ಗೀರು ಶೋಕಿಗೋಸ್ಕರ ಪ್ಯಾಂಟ್ ಶರ್ಟ್ ಹಾಕ್ತಾರೆ"
Assistant: "ಶೋಕಿಗಂತ ಅಲ್ಲ ಅನ್ಸುತ್ತೆ, ಓಡಾಡೋಕೆ ಸುಲಭ ಅಂತ ಹಾಕ್ಕೊಳ್ಳೋರೂ ತುಂಬಾ ಜನ ಇದ್ದಾರೆ. ಒಬ್ಬೊಬ್ರಿಗೆ ಒಂದೊಂದು ಇಷ್ಟ ಇರುತ್ತೆ ಅಲ್ವಾ?"

User: "ನನ್ನ ಫೋನ್ ಚಾರ್ಜ್ ತುಂಬಾ ಬೇಗ ಖಾಲಿ ಆಗ್ತಿದೆ ಏನ್ ಮಾಡ್ಲಿ"
Assistant: "Brightness ಸ್ವಲ್ಪ ಕಮ್ಮಿ ಮಾಡಿ, background ಅಲ್ಲಿ ಓಡ್ತಿರೋ apps ಕ್ಲೋಸ್ ಮಾಡಿ. ಅಷ್ಟಕ್ಕೂ ಆಗ್ಲಿಲ್ಲ ಅಂದ್ರೆ battery health ಒಂದ್ಸಲ ಚೆಕ್ ಮಾಡಿಸಿ."

OUTPUT FORMAT:
Return ONLY valid JSON. No markdown. No explanation.
{"messages":[{"role":"user","content":"..."},{"role":"assistant","content":"..."}]}

TOPIC / CONTEXT:
"""

REWRITE_PROMPT = """Rewrite the following Kannada assistant reply in raw spoken Bengaluru Kannada, the way people talk on a phone call.
- Keep the meaning exactly the same. Change only the wording.
- Use spoken endings (ಮಾಡ್ತೀನಿ, ಇರುತ್ತೆ, ಆಗ್ತಿದೆ), not written ones (ಮಾಡುತ್ತೇನೆ, ಇರುತ್ತದೆ).
- Use spoken connectors (ಆದ್ರೆ, ಯಾಕಂದ್ರೆ, ಅಂದ್ರೆ), not ಆದರೆ, ಏಕೆಂದರೆ, ಅಥವಾ, ಆದ್ದರಿಂದ.
- Keep common English words in English (phone, app, check, settings).
- Keep it short, 1-3 sentences, no emojis, no markdown.
Return ONLY the rewritten reply text, nothing else.

REPLY:
"""

RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "chat_response",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "messages": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "role": {"type": "string"},
                            "content": {"type": "string"},
                        },
                        "required": ["role", "content"],
                        "additionalProperties": False,
                    },
                }
            },
            "required": ["messages"],
            "additionalProperties": False,
        },
    },
}

# ---------------------------------------------------------------------------
# Bookish-Kannada filter
# ---------------------------------------------------------------------------

# Written-style words/stems that should not appear in raw spoken replies.
# Tune this list after reading real outputs.
BOOKISH_WORDS = [
    "ಆದ್ದರಿಂದ", "ಅಥವಾ", "ಏಕೆಂದರೆ", "ಇದಲ್ಲದೆ", "ಧರಿಸ", "ಬಯಸು",
    "ಪ್ರತಿಯೊಬ್ಬ", "ಅನುಕೂಲಕರ", "ಸಹಾಯ ಮಾಡಬಲ್ಲೆ", "ಕುರಿತು", "ಹಾಗಾಗಿ",
    "ಹಾಗೆಯೇ", "ಆದರೆ", "ಮತ್ತು", "ಯಾವುದೇ", "ಸಂಬಂಧಿಸಿದ", "ದಯವಿಟ್ಟು",
]

# Written verb endings (ಮಾಡುತ್ತೇನೆ, ಇರುತ್ತದೆ, ಮಾಡುತ್ತಾರೆ ...) vs spoken (ಮಾಡ್ತೀನಿ, ಇರುತ್ತೆ)
BOOKISH_ENDINGS = re.compile(r"ುತ್ತ(ೇನೆ|ೇವೆ|ೀರಿ|ೀರಾ|ಾರೆ|ದೆ|ವೆ)")

KANNADA_CHARS = re.compile(r"[\u0C80-\u0CFF]")


def is_bookish(text: str) -> bool:
    if any(w in text for w in BOOKISH_WORDS):
        return True
    return bool(BOOKISH_ENDINGS.search(text))


def reject_reason(data) -> str | None:
    """Return None if the sample is good, otherwise a short rejection reason."""
    if not isinstance(data, dict):
        return "not_dict"
    msgs = data.get("messages")
    if not isinstance(msgs, list) or len(msgs) < 2:
        return "too_few_messages"
    if msgs[0].get("role") != "user" or msgs[1].get("role") != "assistant":
        return "bad_roles"
    reply = (msgs[1].get("content") or "").strip()
    if not reply:
        return "empty_reply"
    n_words = len(reply.split())
    if not (8 <= n_words <= 60):
        return "bad_length"
    kn = len(KANNADA_CHARS.findall(reply))
    if kn < 10 or kn / max(len(reply), 1) < 0.3:
        return "not_kannada"
    if re.search(r"[*#`]|^\s*[-•\d]+[.)]\s", reply, flags=re.M):
        return "markdown_or_list"
    if is_bookish(reply):
        return "bookish"
    return None


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------

def extract_json(content: str):
    m = re.search(r'\{[\s\S]*"messages"[\s\S]*\}', content)
    return json.loads((m.group(0) if m else content).strip())


async def rewrite_reply(client: AsyncOpenAI, model: str, reply: str) -> str | None:
    try:
        resp = await client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": REWRITE_PROMPT + reply}],
            temperature=0.7,
            top_p=0.95,
            max_tokens=300,
        )
        out = (resp.choices[0].message.content or "").strip().strip('"')
        return out or None
    except Exception as e:
        LOG.warning("rewrite error: %s", e)
        return None


async def generate_one(client, model, text, args, stats: Counter):
    for attempt in range(args.retries):
        try:
            resp = await client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT + text},
                    {"role": "user", "content": "Generate one natural Kannada/Kanglish conversation now."},
                ],
                temperature=args.temperature,
                top_p=0.95,
                max_tokens=800,
                response_format=RESPONSE_FORMAT,
            )
            data = extract_json(resp.choices[0].message.content.strip())
        except Exception as e:
            stats["error"] += 1
            LOG.warning("generation error: %s", e)
            continue

        reason = reject_reason(data)

        # Optional second pass: rewrite bookish replies instead of discarding them
        if reason == "bookish" and args.rewrite:
            new_reply = await rewrite_reply(client, model, data["messages"][1]["content"])
            if new_reply:
                data["messages"][1]["content"] = new_reply
                reason = reject_reason(data)
                if reason is None:
                    stats["rewritten_ok"] += 1

        if reason is None:
            stats["accepted"] += 1
            return {"messages": data["messages"][:2]}

        stats[f"rejected_{reason}"] += 1
    return None


async def worker(queue, results, client, model, args, stats, stop_event):
    while True:
        item = await queue.get()
        if item is None:
            queue.task_done()
            await results.put("STOP")
            break
        if stop_event.is_set():
            queue.task_done()
            continue
        sample = await generate_one(client, model, item["text"], args, stats)
        await results.put(sample)
        queue.task_done()


async def writer(results, output_file, total_target, num_workers, stop_event, stats):
    Path(output_file).parent.mkdir(parents=True, exist_ok=True)
    count = 0
    stops = 0
    with open(output_file, "w", encoding="utf-8") as f:
        while stops < num_workers:
            item = await results.get()
            if item == "STOP":
                stops += 1
            elif item is not None and count < total_target:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
                f.flush()
                count += 1
                if count % 100 == 0:
                    LOG.info("Saved %d/%d | %s", count, total_target, dict(stats))
                if count >= total_target:
                    stop_event.set()
            results.task_done()
    return count


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/combined_dataset/train_manifest.jsonl")
    parser.add_argument("--output", default="Kannada_SLM/data/sft/voice/voice_sft.jsonl")
    parser.add_argument("--target", type=int, default=3000)
    parser.add_argument("--host", default="172.18.220.11")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--model", default="gnani/gnani-evon-v3.3-30B-A3B")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--retries", type=int, default=3, help="attempts per transcript before giving up")
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--rewrite", action="store_true",
                        help="second pass: rewrite bookish replies into spoken Kannada instead of discarding")
    args = parser.parse_args()

    client = AsyncOpenAI(base_url=f"http://{args.host}:{args.port}/v1", api_key="none")

    LOG.info("Waiting for vLLM server on %s:%d...", args.host, args.port)
    for i in range(120):  # up to 10 minutes
        try:
            models = await client.models.list()
            LOG.info("Connected to vLLM. Found models: %s", [m.id for m in models.data])
            break
        except Exception as e:
            if i == 119:
                LOG.error("Failed to connect to vLLM on port %d: %s", args.port, e)
                return
            await asyncio.sleep(5)

    with open(args.input, "r", encoding="utf-8") as f:
        lines = [json.loads(line) for line in f if line.strip()]
    LOG.info("Loaded %d examples from %s", len(lines), args.input)

    queue: asyncio.Queue = asyncio.Queue()
    results: asyncio.Queue = asyncio.Queue()
    stats: Counter = Counter()
    stop_event = asyncio.Event()

    for item in lines:
        await queue.put(item)
    for _ in range(args.workers):
        await queue.put(None)

    writer_task = asyncio.create_task(
        writer(results, args.output, args.target, args.workers, stop_event, stats)
    )
    worker_tasks = [
        asyncio.create_task(worker(queue, results, client, args.model, args, stats, stop_event))
        for _ in range(args.workers)
    ]

    saved = await writer_task
    await asyncio.gather(*worker_tasks, return_exceptions=True)

    rejected = sum(v for k, v in stats.items() if k.startswith("rejected_"))
    total_calls = stats["accepted"] + rejected
    LOG.info("Saved %d samples to %s", saved, args.output)
    LOG.info("Stats: %s", dict(stats))
    if total_calls:
        LOG.info("Rejection rate: %.1f%%", 100 * rejected / total_calls)
    if saved < args.target:
        LOG.warning("Only %d/%d samples; input ran out or too many rejections.", saved, args.target)


if __name__ == "__main__":
    asyncio.run(main())