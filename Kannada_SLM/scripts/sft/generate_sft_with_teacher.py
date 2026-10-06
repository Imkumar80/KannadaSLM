"""
scripts/sft/generate_sft_with_teacher.py

Overnight Kannada SFT Data Generator using Gnani-Evon-v3.3-30B-A3B as teacher model.

Strategy: "Restructure real native Kannada text -> instruction pair"
  - NOT: "Generate Kannada conversations from scratch"
  - Real Wikipedia-kn text anchors natural grammar, vibhakti, idiom
  - Gnani-Evon 30B restructures it into QA / dialogue format
  - Prevents translationese / English-syntax leakage into SFT data

Teacher model: Qwen/Qwen2.5-32B-Instruct
  - Qwen2.5 has excellent native multilingual and Indic support.
  - 32B parameters in 4-bit uses ~18GB VRAM, leaving massive headroom on a 48GB Ada.
  - Native HuggingFace support (no custom Mamba/MoE kernels required), so bitsandbytes 
    works perfectly and generation will be extremely fast.

IMPORTANT -- verify before running for real:
  Gnani's own docs describe Evon as typically served behind an OpenAI-compatible
  endpoint (vLLM/SGLang), not necessarily as freely downloadable HF weights. This
  script assumes AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True)
  works for this repo id. If it doesn't, you need a locally-served vLLM/SGLang
  instance and the OpenAI-client approach (see distill_evon.py) instead.

  ALWAYS run with --smoke-test first (one small batch, raw output printed to
  the console) before committing to an overnight --target 7000 run. Confirm:
    1. The model actually loads.
    2. Raw output does NOT contain <think>...</think> reasoning traces leaking
       into the "answer" field.
    3. JSON extraction is actually succeeding (watch the rejection rate).

Usage:
  python scripts/sft/generate_sft_with_teacher.py --smoke-test
  python scripts/sft/generate_sft_with_teacher.py --target 8000 --batch-size 4
  python scripts/sft/generate_sft_with_teacher.py --resume   # continue from checkpoint
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
OUTPUT_DIR = PROJECT_ROOT / "data" / "sft"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TEACHER_MODEL = "Qwen/Qwen2.5-32B-Instruct"   # State-of-the-art multilingual 32B
REAL_TEXT_CORPUS = "wikimedia/wikipedia"
REAL_TEXT_CONFIG = "20231101.kn"         # Kannada Wikipedia (publicly accessible, no gating)

OUTPUT_FILE = OUTPUT_DIR / "train_sft_teacher_generated.jsonl"
VAL_FILE = OUTPUT_DIR / "val_sft_teacher_generated.jsonl"
CHECKPOINT_FILE = OUTPUT_DIR / "_generation_checkpoint.json"
LOG_FILE = OUTPUT_DIR / "_generation_log.txt"

KANNADA_RE = re.compile(r"[\u0C80-\u0CFF]")
THINK_TAG_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)

# -- Linguistic System Prompt -- prevents English-syntax Kannada, forbids CoT leakage --
TEACHER_SYSTEM = """ನೀವು ಕನ್ನಡದ ಭಾಷಾ ತಜ್ಞ. ನಿಮ್ಮ ಕೆಲಸ: ಕೊಟ್ಟ ಕನ್ನಡ ಪ್ಯಾರಾಗ್ರಾಫ್‌ನಿಂದ ಒಂದು ನೈಸರ್ಗಿಕ ಪ್ರಶ್ನೋತ್ತರ ಜೋಡಿ ತಯಾರಿಸಿ.

ನಿಯಮಗಳು:
1. ಪ್ರಶ್ನೆ ಮತ್ತು ಉತ್ತರ ಎರಡೂ ಸ್ಪಷ್ಟ ಕನ್ನಡದಲ್ಲಿರಬೇಕು
2. ಇಂಗ್ಲಿಷ್ ವಾಕ್ಯ ರಚನೆ (SVO) ಭಾಷಾಂತರಿಸಬೇಡಿ.
3. ನಿಮ್ಮ ಉತ್ತರವು ಕೇವಲ 1-2 ಪದಗಳಾಗಿರಬಾರದು. 
4. ಉತ್ತರವು ಸಂಪೂರ್ಣ ವಾಕ್ಯಗಳಲ್ಲಿರಬೇಕು ಮತ್ತು 15 ರಿಂದ 45 ಪದಗಳಷ್ಟು ಉದ್ದವಿರಬೇಕು.
5. ಯಾವುದೇ ಯೋಚನೆ, ವಿವರಣೆ ಅಥವಾ <think> ಟ್ಯಾಗ್ ಬರೆಯಬೇಡಿ -- ನೇರವಾಗಿ ಕೆಳಗಿನ JSON ಮಾತ್ರ ಔಟ್‌ಪುಟ್ ಮಾಡಿ
6. JSON ಮಾತ್ರ ಔಟ್‌ಪುಟ್ ಮಾಡಿ: {"question": "...", "answer": "..."}"""

PROMPT_TEMPLATES = [
    """ಈ ಕನ್ನಡ ಪ್ಯಾರಾಗ್ರಾಫ್ ಓದಿ ಒಂದು ಸ್ಪಷ್ಟ ಪ್ರಶ್ನೋತ್ತರ ಜೋಡಿ ಮಾಡಿ:

ಪ್ಯಾರಾಗ್ರಾಫ್:
{passage}

JSON ಉತ್ತರ (question ಮತ್ತು answer ಮಾತ್ರ):""",

    """ಈ ಕನ್ನಡ ಮಾಹಿತಿಯನ್ನು ದಿನನಿತ್ಯದ ಮಾತುಕತೆ ಶೈಲಿಯ ಪ್ರಶ್ನೆ-ಉತ್ತರ ಆಗಿ ಪರಿವರ್ತಿಸಿ:

ಮೂಲ ಪಠ್ಯ:
{passage}

ಧ್ವನಿ ಸಹಾಯಕ ಶೈಲಿಯ JSON (question, answer):""",

    """ಕೆಳಗಿನ ಕನ್ನಡ ಅಂಶದಿಂದ ಒಂದು ಸಂಕ್ಷಿಪ್ತ ಪ್ರಶ್ನೆ ಮತ್ತು ನೇರ ಉತ್ತರ ರಚಿಸಿ. \
ಉತ್ತರವು ಮಾತನಾಡಿದಂತೆ ಸ್ಪಷ್ಟವಾಗಿರಬೇಕು:

ಅಂಶ:
{passage}

JSON ಔಟ್‌ಪುಟ್:""",
]


# -- Quality Filters ----------------------------------------------------------

def kannada_char_ratio(text: str) -> float:
    non_ws = re.findall(r"\S", text)
    if not non_ws:
        return 0.0
    return len(KANNADA_RE.findall(text)) / len(non_ws)


def word_count(text: str) -> int:
    return len(text.split())


def strip_think(text: str) -> str:
    """Remove <think>...</think> reasoning traces wherever they appear --
    applied to the RAW model output before any JSON extraction is attempted,
    and again to extracted fields as a second safety net."""
    return THINK_TAG_RE.sub("", text).strip()


def is_valid_answer(text: str) -> bool:
    wc = word_count(text)
    kn_ratio = kannada_char_ratio(text)
    if not (15 <= wc <= 45):
        return False
    if kn_ratio < 0.55:
        return False
    english_starts = ("sure", "certainly", "of course", "here is", "here's", "the answer")
    if text.lower().strip().startswith(english_starts):
        return False
    return True


def is_valid_question(text: str) -> bool:
    wc = word_count(text)
    if not (3 <= wc <= 40):
        return False
    if kannada_char_ratio(text) < 0.35:
        return False
    return True


def extract_json_pair(raw_output: str) -> tuple[str, str] | None:
    """Extract question/answer pair from teacher model output.
    Think-tags are stripped FIRST, universally, regardless of which
    extraction path below ends up matching."""
    raw_output = strip_think(raw_output)

    json_match = re.search(r'\{[^{}]*"question"[^{}]*"answer"[^{}]*\}', raw_output, re.DOTALL)
    if not json_match:
        json_match = re.search(r'\{[^{}]*"answer"[^{}]*"question"[^{}]*\}', raw_output, re.DOTALL)

    if json_match:
        try:
            data = json.loads(json_match.group())
            q = strip_think(data.get("question", "").strip())
            a = strip_think(data.get("answer", "").strip())
            if q and a:
                return q, a
        except json.JSONDecodeError:
            pass

    # Fallback: line-by-line extraction
    lines = raw_output.strip().split("\n")
    q, a = "", ""
    for line in lines:
        line = line.strip()
        if "question" in line.lower() and ":" in line:
            q = line.split(":", 1)[-1].strip().strip('"')
        elif "answer" in line.lower() and ":" in line:
            a = line.split(":", 1)[-1].strip().strip('"')

    if q and a:
        return strip_think(q), strip_think(a)

    return None


SYSTEM_PROMPT_FOR_PAIRS = "ನೀವು ಕನ್ನಡದ ಧ್ವನಿ ಸಹಾಯಕ. ಸಂಕ್ಷಿಪ್ತವಾಗಿ ಮತ್ತು ಸ್ಪಷ್ಟವಾಗಿ ಮಾತನಾಡಿ."


def build_chatml(question: str, answer: str) -> dict:
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT_FOR_PAIRS},
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ]
    }


# -- Checkpoint System ---------------------------------------------------------

def load_checkpoint() -> dict:
    if CHECKPOINT_FILE.exists():
        with open(CHECKPOINT_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {
        "processed_articles": 0,
        "accepted_train": 0,
        "accepted_val": 0,
        "rejected": 0,
        "started_at": str(datetime.now()),
    }


def save_checkpoint(state: dict):
    with open(CHECKPOINT_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)


def append_sample(sample: dict, path: Path):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(sample, ensure_ascii=False) + "\n")


def log(msg: str):
    ts = datetime.now().strftime("%H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")


# -- Passage Preparation --------------------------------------------------------

def clean_passage(text: str) -> str:
    text = re.sub(r"==+.*?==+", "", text)
    text = re.sub(r"\[\[.*?\]\]", "", text)
    text = re.sub(r"\{\{.*?\}\}", "", text)
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def extract_good_passages(text: str, min_kn_ratio: float = 0.60,
                          min_words: int = 30, max_words: int = 150) -> list[str]:
    paragraphs = [p.strip() for p in re.split(r"\n\n+", text) if p.strip()]
    good = []
    for para in paragraphs:
        cleaned = clean_passage(para)
        wc = word_count(cleaned)
        kn = kannada_char_ratio(cleaned)
        if min_words <= wc <= max_words and kn >= min_kn_ratio:
            good.append(cleaned)
    return good


# -- Teacher Model Loading -------------------------------------------------------

def load_teacher(model_id: str):
    """Load the teacher model with 4-bit NF4 quantization."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    log(f"Loading teacher model: {model_id}")
    log("Quantization: 4-bit NF4 (bitsandbytes) -- targets ~15-18GB VRAM")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.bfloat16,
    )
    model.eval()

    if torch.cuda.is_available():
        used = torch.cuda.memory_allocated() / 1e9
        total = torch.cuda.get_device_properties(0).total_memory / 1e9
        log(f"VRAM used after loading: {used:.1f} GB / {total:.0f} GB")

    log("Teacher model loaded successfully!")
    return model, tokenizer


# -- Batch Generation -------------------------------------------------------------

def build_prompt(tokenizer, user_msg: str, system_prompt: str = TEACHER_SYSTEM) -> str:
    """Build the ChatML prompt, attempting to disable thinking/reasoning mode
    if the tokenizer's chat template supports an enable_thinking-style kwarg
    (as several recent Chinese-lab-descended chat templates do). Falls back
    gracefully if the kwarg isn't recognized.

    system_prompt is overridable so sibling scripts (e.g. the Anudesh
    answer-distillation script, which asks the teacher to answer a given
    question rather than invent a Q+A pair from a passage) can reuse this
    function with a different task instruction instead of duplicating it."""
    chat = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_msg},
    ]
    for kwargs in ({"enable_thinking": False}, {}):
        try:
            return tokenizer.apply_chat_template(
                chat, tokenize=False, add_generation_prompt=True, **kwargs
            )
        except TypeError:
            continue
        except Exception:
            break
    # Manual ChatML fallback if apply_chat_template isn't usable at all
    return (
        f"<|im_start|>system\n{TEACHER_SYSTEM}<|im_end|>\n"
        f"<|im_start|>user\n{user_msg}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


def generate_batch(model, tokenizer, passages: list[str],
                   max_new_tokens: int = 256) -> list[str]:
    import random
    import torch

    batch_chats = []
    for passage in passages:
        template = random.choice(PROMPT_TEMPLATES)
        # Be careful slicing unicode, slice by characters is usually ok but 
        # let's leave 600 chars of context.
        user_msg = template.format(passage=passage[:600])
        batch_chats.append([
            {"role": "system", "content": TEACHER_SYSTEM},
            {"role": "user", "content": user_msg},
        ])

    # Qwen MUST be tokenized directly by apply_chat_template. If we render to string first, 
    # the BPE tokenizer escapes the <|im_start|> tags as literal text, causing the model to 
    # hallucinate user completions instead of responding!
    try:
        inputs = tokenizer.apply_chat_template(
            batch_chats,
            tokenize=True,
            add_generation_prompt=True,
            padding=True,
            truncation=True,
            max_length=1024,
            return_dict=True,
            return_tensors="pt",
        ).to(model.device)
    except ValueError:
        # Fallback for older HF versions that don't support padding in apply_chat_template
        prompts_ids = [
            tokenizer.apply_chat_template(chat, tokenize=True, add_generation_prompt=True)
            for chat in batch_chats
        ]
        max_len = max(len(ids) for ids in prompts_ids)
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        padded_ids = []
        masks = []
        for ids in prompts_ids:
            pad_len = max_len - len(ids)
            padded_ids.append([pad_id] * pad_len + ids)
            masks.append([0] * pad_len + [1] * len(ids))
        inputs = {
            "input_ids": torch.tensor(padded_ids).to(model.device),
            "attention_mask": torch.tensor(masks).to(model.device)
        }

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.4,
            top_p=0.85,
            repetition_penalty=1.0,  # CRITICAL: > 1.0 ruins JSON structure (penalizes repeated { } and " ")
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    input_len = inputs["input_ids"].shape[1]
    results = []
    for out in output_ids:
        generated = tokenizer.decode(out[input_len:], skip_special_tokens=True).strip()
        results.append(generated)

    return results


# -- Main Loop ----------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Overnight Kannada SFT Generation with Gnani-Evon")
    parser.add_argument("--teacher", default=TEACHER_MODEL,
                        help=f"HuggingFace model ID for teacher (default: {TEACHER_MODEL})")
    parser.add_argument("--target", type=int, default=7000,
                        help="Target number of accepted samples (default: 7000)")
    parser.add_argument("--batch-size", type=int, default=4,
                        help="Generation batch size (default: 4, tune for VRAM)")
    parser.add_argument("--val-ratio", type=float, default=0.10,
                        help="Fraction held out for validation (default: 0.10)")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from last checkpoint")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--corpus-limit", type=int, default=200000,
                        help="Max Wikipedia articles to stream (default: 200000)")
    parser.add_argument("--smoke-test", action="store_true",
                        help="Run ONE batch, print raw teacher output for manual "
                             "inspection, and exit without writing checkpoint/output "
                             "files. Run this before any real --target run.")
    args = parser.parse_args()

    if args.smoke_test:
        args.target = args.batch_size  # exactly one batch worth

    log("=" * 65)
    log("  KannadaSLM -- Overnight SFT Data Generator")
    log(f"  Teacher:  {args.teacher}")
    log(f"  Mode:     {'SMOKE TEST (one batch, no files written)' if args.smoke_test else 'FULL RUN'}")
    log(f"  Target:   {args.target} accepted samples")
    log(f"  Batch:    {args.batch_size} passages per forward pass")
    log("=" * 65)

    state = load_checkpoint() if args.resume else {
        "processed_articles": 0,
        "accepted_train": 0,
        "accepted_val": 0,
        "rejected": 0,
        "started_at": str(datetime.now()),
    }
    if args.resume:
        log(f"Resuming from checkpoint: "
            f"{state['accepted_train'] + state['accepted_val']} samples already accepted")

    if not args.resume and not args.smoke_test:
        OUTPUT_FILE.unlink(missing_ok=True)
        VAL_FILE.unlink(missing_ok=True)
        LOG_FILE.unlink(missing_ok=True)
        log("Starting fresh generation run")

    model, tokenizer = load_teacher(args.teacher)

    log(f"\nStreaming Wikipedia Kannada corpus ({REAL_TEXT_CORPUS} / {REAL_TEXT_CONFIG}) ...")
    from datasets import load_dataset
    corpus = load_dataset(
        REAL_TEXT_CORPUS,
        REAL_TEXT_CONFIG,
        split="train",
        streaming=True,
        trust_remote_code=True,
    )

    val_target = max(1 if args.smoke_test else 50, int(args.target * args.val_ratio))
    train_target = args.target - val_target
    log(f"Target: {train_target} train + {val_target} val = {args.target} total")

    accepted_train = state["accepted_train"]
    accepted_val = state["accepted_val"]
    rejected = state["rejected"]
    passages_buffer = []
    article_count = 0
    start_time = time.time()
    last_checkpoint_multiple = (accepted_train + accepted_val) // 100

    log("\nStarting generation loop ...")

    for article in corpus:
        article_count += 1

        if args.resume and article_count <= state["processed_articles"]:
            continue

        raw_text = article.get("text", "")
        passages = extract_good_passages(raw_text)
        passages_buffer.extend(passages)

        while len(passages_buffer) >= args.batch_size:
            batch = passages_buffer[:args.batch_size]
            passages_buffer = passages_buffer[args.batch_size:]

            try:
                raw_outputs = generate_batch(
                    model, tokenizer, batch,
                    max_new_tokens=args.max_new_tokens,
                )
            except Exception as e:
                log(f"  [WARN] Generation error: {e} -- skipping batch")
                continue

            if args.smoke_test:
                log("\n--- SMOKE TEST: raw teacher output for this batch ---")
                for i, raw in enumerate(raw_outputs):
                    log(f"\n[sample {i}] RAW OUTPUT:\n{raw}")
                    has_think = "<think" in raw.lower()
                    log(f"[sample {i}] Contains <think> tag: {has_think}")
                    pair = extract_json_pair(raw)
                    if pair:
                        q, a = pair
                        log(f"[sample {i}] Extracted question: {q}")
                        log(f"[sample {i}] Extracted answer:   {a}")
                        log(f"[sample {i}] Passes question filter: {is_valid_question(q)}")
                        log(f"[sample {i}] Passes answer filter:   {is_valid_answer(a)}")
                    else:
                        log(f"[sample {i}] JSON extraction FAILED -- check format/prompt")
                log("\n--- SMOKE TEST COMPLETE -- no files written. ---")
                log("If <think> tags appeared, or extraction failed, fix the prompt/")
                log("parsing before running a real --target job.")
                return

            for raw in raw_outputs:
                pair = extract_json_pair(raw)
                if pair is None:
                    rejected += 1
                    continue

                q, a = pair
                if not is_valid_question(q) or not is_valid_answer(a):
                    rejected += 1
                    continue

                sample = build_chatml(q, a)
                if accepted_val < val_target:
                    append_sample(sample, VAL_FILE)
                    accepted_val += 1
                else:
                    append_sample(sample, OUTPUT_FILE)
                    accepted_train += 1

            total_accepted = accepted_train + accepted_val
            elapsed = time.time() - start_time
            rate = total_accepted / max(1, elapsed) * 3600
            remaining = max(0, args.target - total_accepted)
            eta_hours = remaining / max(1, rate)

            print(
                f"\r  Accepted: {total_accepted:5d}/{args.target} | "
                f"Rejected: {rejected:5d} | "
                f"Rate: {rate:.0f}/hr | "
                f"ETA: {eta_hours:.1f}h",
                end="", flush=True,
            )

            current_multiple = total_accepted // 100
            if current_multiple > last_checkpoint_multiple:
                last_checkpoint_multiple = current_multiple
                state.update({
                    "processed_articles": article_count,
                    "accepted_train": accepted_train,
                    "accepted_val": accepted_val,
                    "rejected": rejected,
                    "last_saved": str(datetime.now()),
                })
                save_checkpoint(state)

            if accepted_train >= train_target:
                break

        if accepted_train >= train_target:
            break

        if article_count >= args.corpus_limit:
            log(f"\nHit corpus limit ({args.corpus_limit} articles). Stopping.")
            break

    total_accepted = accepted_train + accepted_val
    elapsed = time.time() - start_time
    rejection_rate = rejected / max(1, total_accepted + rejected) * 100

    log("\n\n" + "=" * 65)
    log("  GENERATION COMPLETE")
    log("=" * 65)
    log(f"  Train samples:    {accepted_train}")
    log(f"  Val samples:      {accepted_val}")
    log(f"  Total accepted:   {total_accepted}")
    log(f"  Total rejected:   {rejected} ({rejection_rate:.1f}%)")
    log(f"  Total time:       {str(timedelta(seconds=int(elapsed)))}")
    log(f"  Avg rate:         {total_accepted / max(1, elapsed) * 3600:.0f} samples/hr")
    log("")
    log(f"  Train -> {OUTPUT_FILE}")
    log(f"  Val   -> {VAL_FILE}")
    log(f"  Log   -> {LOG_FILE}")
    log("=" * 65)

    state.update({
        "status": "complete",
        "total_accepted": total_accepted,
        "rejected": rejected,
        "finished_at": str(datetime.now()),
    })
    save_checkpoint(state)


if __name__ == "__main__":
    main()
    