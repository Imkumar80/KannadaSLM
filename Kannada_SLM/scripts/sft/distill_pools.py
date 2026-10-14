"""scripts/sft/distill_pools.py

Pool-based teacher distillation for Kannada SFT data.

Why pools: a closed-book "ask a teacher about Karnataka trivia" bank gives fluent
but unreliable facts. This script instead builds data from pools where answers are
either independent of the teacher's memory or can be checked programmatically.

Stage-specific pool shares (see docs/SFT_DISTILLATION_ROLLOUT.md):
    3K pilot:  behavior 45%, grounded 20%, multiturn 20%, codemixed 10%, facts 5%
    10K scale: behavior 40%, grounded 25%, multiturn 20%, codemixed 10%, facts 5%
    30K full:  behavior 35%, grounded 25%, multiturn 20%, codemixed 15%, facts 5%
    Each pool has an independent quota. Missing pool capacity is reported rather than
    silently reallocating its quota to other pools.

Commands:
    passages   build passages.jsonl from Kannada Wikipedia (title is prepended so the subject is named)
    expand     ask the teacher for varied user prompts per topic (prompts are masked in SFT loss)
    generate   run teacher answers through validators; resumable; writes raw.jsonl + rejected.jsonl
    finalize   dedupe, split by base topic, write train_pools.jsonl / val_pools.jsonl

Typical run:
    python scripts/sft/distill_pools.py passages --n 1500
    python scripts/sft/distill_pools.py expand --model gemma3:27b
    python scripts/sft/distill_pools.py generate --smoke-test --passages-file data/sft_pools/passages.jsonl
    python scripts/sft/distill_pools.py generate --target 3000 --workers 4 \
        --passages-file data/sft_pools/passages.jsonl --eval-file evaluations/eval_v1.json
    python scripts/sft/distill_pools.py finalize

Note: Kannada in the prompt templates below was written by an AI, not a native speaker.
Have a Kannada speaker read the templates and the first 50 outputs before a full run.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import random
import re
import sys
import time
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import aiohttp

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s: %(message)s", datefmt="%H:%M:%S")
LOG = logging.getLogger("distill_pools")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_DIR = PROJECT_ROOT / "data" / "sft_pools"

# Pool quotas are stage-specific. Keep these ratios in sync with
# docs/SFT_DISTILLATION_ROLLOUT.md.
STAGE_CONFIG = {
    "3k": {
        "target": 3000,
        "weights": {"behavior": 0.45, "grounded": 0.20, "multiturn": 0.20, "codemixed": 0.10, "facts": 0.05},
    },
    "10k": {
        "target": 10000,
        "weights": {"behavior": 0.40, "grounded": 0.25, "multiturn": 0.20, "codemixed": 0.10, "facts": 0.05},
    },
    "30k": {
        "target": 30000,
        "weights": {"behavior": 0.35, "grounded": 0.25, "multiturn": 0.20, "codemixed": 0.15, "facts": 0.05},
    },
}


def allocate_quotas(target: int, weights: Dict[str, float]) -> Dict[str, int]:
    """Largest-remainder allocation: quotas sum to target exactly."""
    raw = {pool: target * weight for pool, weight in weights.items()}
    quotas = {pool: int(value) for pool, value in raw.items()}
    remaining = target - sum(quotas.values())
    order = sorted(weights, key=lambda pool: raw[pool] - quotas[pool], reverse=True)
    for pool in order[:remaining]:
        quotas[pool] += 1
    return quotas

# --------------------------------------------------------------------------------------
# Text utilities
# --------------------------------------------------------------------------------------
LATIN_WORD = re.compile(r"[A-Za-z][A-Za-z0-9_'\-]*")
CODE_BLOCK = re.compile(r"```.*?```", re.S)
INLINE_CODE = re.compile(r"`[^`]*`")
THINK_TAG = re.compile(r"<think>.*?</think>|</?think>", re.S | re.I)
KN_WORD = re.compile(r"[\u0C80-\u0CFF]+")
TOKEN = re.compile(r"[\u0C80-\u0CFFA-Za-z0-9]+")
DIGIT_TABLE = str.maketrans("೦೧೨೩೪೫೬೭೮೯", "0123456789")
ENDS = (".", "?", "!", "।", ")", "”", '"', "…")

# Latin words allowed in code-mixed answers even if the user did not write them.
ALLOW_LATIN = {
    "api", "ram", "cpu", "gpu", "pdf", "ui", "os", "url", "usb", "sql", "otp", "upi", "vpn", "app", "apps",
    "wi-fi", "wifi", "email", "mobile", "laptop", "phone", "python", "javascript", "git", "docker", "linux",
    "bluetooth", "excel", "whatsapp", "google", "windows", "android", "ios", "file", "files", "link", "login",
    "password", "backup", "cloud", "code", "server", "browser", "router", "internet", "data", "database",
}


def is_kn(c: str) -> bool:
    return "\u0c80" <= c <= "\u0cff"


def clean(text: str) -> str:
    text = THINK_TAG.sub("", text)
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def norm(text: str) -> str:
    """Matching form: NFC, no ZWJ/ZWNJ, whitespace-collapsed."""
    text = unicodedata.normalize("NFC", text).replace("\u200c", "").replace("\u200d", "")
    return re.sub(r"\s+", " ", text).strip()


def kn_letters(text: str) -> int:
    return sum(1 for c in text if is_kn(c) and c.isalpha())


def kw_match(keyword: str, text: str) -> bool:
    """Prefix match so inflected forms count (ಮೈಸೂರು ~ ಮೈಸೂರಿನಲ್ಲಿ)."""
    k = norm(keyword)
    return k[: max(3, len(k) - 2)] in norm(text)


def grounding_score(answer: str, passage: str) -> float:
    pw = {w[:4] for w in KN_WORD.findall(norm(passage)) if len(w) >= 4}
    aw = [w[:4] for w in KN_WORD.findall(norm(answer)) if len(w) >= 4]
    if not aw:
        return 1.0
    return sum(w in pw for w in aw) / len(aw)


def digits_of(text: str) -> Set[str]:
    return set(re.findall(r"\d+", text.translate(DIGIT_TABLE)))


# --------------------------------------------------------------------------------------
# Tasks
# --------------------------------------------------------------------------------------
KIND_CFG = {
    "rewrite": dict(min_words=3, max_words=70, max_tokens=200),
    "letter": dict(min_words=15, max_words=200, max_tokens=520, end_punct=False),
    "advice": dict(min_words=8, max_words=170, max_tokens=450),
    "explain": dict(min_words=8, max_words=130, max_tokens=350),
    "smalltalk": dict(min_words=5, max_words=90, max_tokens=250),
    "translate": dict(min_words=3, max_words=60, max_tokens=200),
    "codemixed": dict(min_words=12, max_words=170, max_tokens=450, latin="allow"),
    "code": dict(min_words=12, max_words=170, max_tokens=450, latin="allow"),
    "fact": dict(min_words=2, max_words=60, max_tokens=200),
    "grounded_qa": dict(min_words=6, max_words=130, max_tokens=420),
    "grounded_sum": dict(min_words=6, max_words=130, max_tokens=420),
    "mt": dict(min_words=3, max_words=150, max_tokens=350),
}


@dataclass
class Task:
    pool: str
    kind: str
    turns: List[str]
    base_id: str
    passage: str = ""
    gen_question: bool = False
    latin: str = "none"          # "none" or "allow"
    min_words: int = 5
    max_words: int = 120
    max_tokens: int = 400
    end_punct: bool = True
    expect_any: List[str] = field(default_factory=list)
    expect_all: List[str] = field(default_factory=list)
    check_shorter: bool = False
    temperature: float = 0.4

    def tid(self) -> str:
        key = "|".join([self.pool, self.kind, "||".join(self.turns), self.passage[:300]])
        return hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]


def mk(pool: str, kind: str, turns: List[str], base: str, **kw) -> Task:
    cfg_key = "mt" if kind.startswith("mt_") else kind
    cfg = dict(KIND_CFG[cfg_key])
    cfg.update(kw)
    return Task(pool=pool, kind=kind, turns=turns, base_id=f"{kind}:{base}", **cfg)


# --------------------------------------------------------------------------------------
# Prompt seeds (template Kannada written by an AI; have a native speaker review)
# --------------------------------------------------------------------------------------
REWRITE_SENTENCES = [
    "ನಾಳೆ ನಾನು ಆಫೀಸಿಗೆ ಬರುವುದಿಲ್ಲ.", "ನಿನ್ನ ಪುಸ್ತಕ ಕೊಡು, ನಾಳೆ ವಾಪಸ್ ಕೊಡ್ತೀನಿ.",
    "ನನಗೆ ತುಂಬಾ ಹಸಿವಾಗಿದೆ, ಏನಾದರೂ ತಿನ್ನಲು ಕೊಡಿ.", "ಈ ಕೆಲಸ ಇವತ್ತೇ ಮುಗಿಸಬೇಕು.",
    "ನೀವು ಬರದಿದ್ದರೆ ನನಗೆ ಬೇಜಾರಾಗುತ್ತೆ.", "ಬಸ್ಸು ತುಂಬಾ ತಡವಾಗಿ ಬಂತು.",
    "ನಾನು ನಿಮ್ಮ ಸಹಾಯಕ್ಕೆ ಕೃತಜ್ಞನಾಗಿದ್ದೇನೆ.", "ಮಳೆ ಬರುತ್ತಿರುವುದರಿಂದ ಕಾರ್ಯಕ್ರಮವನ್ನು ಮುಂದೂಡಲಾಗಿದೆ.",
    "ದಯವಿಟ್ಟು ಸ್ವಲ್ಪ ನಿಧಾನವಾಗಿ ಮಾತನಾಡಿ.", "ನನ್ನ ಮೊಬೈಲ್ ಚಾರ್ಜ್ ಮುಗಿದಿದೆ.",
    "ನಾವು ಸಂಜೆ ಐದು ಗಂಟೆಗೆ ಭೇಟಿಯಾಗೋಣ.", "ಅವನು ನಿನ್ನೆ ಊರಿಗೆ ಹೋದ.",
    "ಪರೀಕ್ಷೆಗೆ ಚೆನ್ನಾಗಿ ತಯಾರಿ ಮಾಡಬೇಕು.", "ಇಲ್ಲಿ ಕುಳಿತುಕೊಳ್ಳಿ, ನಾನು ಈಗ ಬರುತ್ತೇನೆ.",
    "ಈ ಊಟ ತುಂಬಾ ರುಚಿಯಾಗಿದೆ.", "ನಮ್ಮ ಮನೆಗೆ ಬನ್ನಿ, ಚಹಾ ಕುಡಿಯೋಣ.",
    "ನನಗೆ ಈ ವಿಷಯ ಅರ್ಥವಾಗಲಿಲ್ಲ, ಇನ್ನೊಮ್ಮೆ ಹೇಳಿ.", "ಅಣ್ಣ ಇವತ್ತು ಬೆಂಗಳೂರಿಗೆ ಹೋಗುತ್ತಾನೆ.",
    "ಕರೆಂಟ್ ಹೋಗಿದೆ, ಮೇಣದಬತ್ತಿ ಹಚ್ಚು.", "ನೀವು ಕೊಟ್ಟ ಸಲಹೆ ನನಗೆ ತುಂಬಾ ಉಪಯೋಗವಾಯಿತು.",
]
REWRITE_PHRASINGS = [
    "ಈ ವಾಕ್ಯವನ್ನು ಹೆಚ್ಚು ಗೌರವಪೂರ್ವಕವಾಗಿ ಬದಲಿಸಿ: {s}",
    "ಈ ವಾಕ್ಯವನ್ನು ಆಡುಮಾತಿನ ಶೈಲಿಯಲ್ಲಿ ಬರೆಯಿರಿ: {s}",
    "ಈ ವಾಕ್ಯವನ್ನು ಬೇರೆ ಪದಗಳಲ್ಲಿ ಮತ್ತೆ ಬರೆಯಿರಿ: {s}",
    "ಈ ವಾಕ್ಯದ ವ್ಯಾಕರಣ ಮತ್ತು ಕಾಗುಣಿತ ಸರಿಯಾಗಿದೆಯೇ ಎಂದು ಪರಿಶೀಲಿಸಿ: {s}",
]
LETTER_SITUATIONS = [
    "ರಜೆಗಾಗಿ ಮುಖ್ಯೋಪಾಧ್ಯಾಯರಿಗೆ ಒಂದು ಅರ್ಜಿ ಪತ್ರ", "ಸ್ನೇಹಿತನ ಜನ್ಮದಿನಕ್ಕೆ ಶುಭಾಶಯ ಸಂದೇಶ",
    "ಶಿಕ್ಷಕರಿಗೆ ಕೃತಜ್ಞತಾ ಪತ್ರ", "ನೀರು ಸರಬರಾಜು ಸಮಸ್ಯೆಯ ಬಗ್ಗೆ ಪುರಸಭೆಗೆ ದೂರು ಪತ್ರ",
    "ಗೃಹಪ್ರವೇಶಕ್ಕೆ ಆಹ್ವಾನ ಪತ್ರ", "ಅಜ್ಜ-ಅಜ್ಜಿಗೆ ಕುಶಲ ವಿಚಾರಿಸುವ ಪತ್ರ",
    "ಸಹೋದ್ಯೋಗಿಗೆ ಸಭೆಯ ಸಮಯ ಬದಲಾದ ಬಗ್ಗೆ ಸಂದೇಶ", "ಮದುವೆಗೆ ಬರಲು ಸಾಧ್ಯವಿಲ್ಲ ಎಂದು ತಿಳಿಸುವ ಸಂದೇಶ",
    "ಹೊಸ ಉದ್ಯೋಗ ಪಡೆದ ಸ್ನೇಹಿತನಿಗೆ ಅಭಿನಂದನೆ ಸಂದೇಶ", "ಮನೆ ಬಾಡಿಗೆಯ ಬಗ್ಗೆ ಮಾಲೀಕರಿಗೆ ವಿನಂತಿ ಸಂದೇಶ",
    "ಅನಾರೋಗ್ಯದ ಕಾರಣ ಕಚೇರಿಗೆ ರಜೆ ಕೇಳುವ ಇಮೇಲ್", "ನೆರೆಹೊರೆಯವರಿಗೆ ಹಬ್ಬದ ಶುಭಾಶಯ ಸಂದೇಶ",
]
LETTER_PHRASINGS = [
    "{s} ಬರೆಯಿರಿ.", "{s} ಒಂದು ಚಿಕ್ಕ ಮಾದರಿ ಬರೆದುಕೊಡಿ.", "ನನಗೆ {s} ಬೇಕು, ಬರೆದುಕೊಡಿ.",
]
ADVICE_TOPICS = [
    "ನಿದ್ರೆ", "ಪರೀಕ್ಷೆ ತಯಾರಿ", "ಹಣ ಉಳಿತಾಯ", "ಸಂದರ್ಶನ ತಯಾರಿ", "ಹೊಸ ಊರಿಗೆ ಸ್ಥಳಾಂತರ", "ಅಡುಗೆ ಕಲಿಕೆ",
    "ಪ್ರವಾಸದ ಪ್ಯಾಕಿಂಗ್", "ಮಕ್ಕಳ ಓದುವ ಹವ್ಯಾಸ", "ಸಭೆಯಲ್ಲಿ ಮಾತನಾಡುವ ಧೈರ್ಯ", "ಸಮಯ ನಿರ್ವಹಣೆ",
    "ಒತ್ತಡ ನಿರ್ವಹಣೆ", "ಹೊಸ ಭಾಷೆ ಕಲಿಕೆ", "ಮನೆಯ ಸ್ವಚ್ಛತೆ", "ಸ್ನೇಹಿತರೊಂದಿಗಿನ ಭಿನ್ನಾಭಿಪ್ರಾಯ ಪರಿಹಾರ",
    "ಬೆಳಗಿನ ದಿನಚರಿ", "ಪುಸ್ತಕ ಓದುವ ಅಭ್ಯಾಸ", "ಕಚೇರಿಯ ಸಹೋದ್ಯೋಗಿ ಸಂಬಂಧ", "ಮೊಬೈಲ್ ಬಳಕೆ ನಿಯಂತ್ರಣ",
    "ಕೃತಜ್ಞತೆಯ ಅಭ್ಯಾಸ", "ಮನೆಯ ಬಜೆಟ್", "ಸಣ್ಣ ವ್ಯಾಪಾರ ಆರಂಭ", "ಪರಿಸರ ಸ್ನೇಹಿ ಜೀವನ", "ಮನೆಯ ತೋಟಗಾರಿಕೆ",
]
ADVICE_PHRASINGS = [
    "{t} ಬಗ್ಗೆ ಮೂರು ಸರಳ ಸಲಹೆಗಳನ್ನು ಕೊಡಿ.", "{t} ಬಗ್ಗೆ ನನಗೆ ಸ್ವಲ್ಪ ಮಾರ್ಗದರ್ಶನ ಬೇಕು.",
    "{t} ಕುರಿತು ಒಂದು ಚಿಕ್ಕ ಪ್ಯಾರಾಗ್ರಾಫ್ ಬರೆಯಿರಿ.", "{t} ಬಗ್ಗೆ ಯಾವ ತಪ್ಪುಗಳನ್ನು ತಪ್ಪಿಸಬೇಕು?",
]
EXPLAIN_CONCEPTS = [
    "ಮಳೆ", "ಇಂಟರ್ನೆಟ್", "ವಿದ್ಯುತ್", "ಗುರುತ್ವಾಕರ್ಷಣೆ", "ದ್ಯುತಿಸಂಶ್ಲೇಷಣೆ", "ಬ್ಯಾಂಕ್ ಬಡ್ಡಿ", "ಮೋಡ",
    "ಕಾಮನಬಿಲ್ಲು", "ಋತುಗಳು", "ಜಿಪಿಎಸ್", "ಲಸಿಕೆ", "ಸೌರಶಕ್ತಿ", "ಮರುಬಳಕೆ", "ಹಣದುಬ್ಬರ",
]
EXPLAIN_PHRASINGS = [
    "{c} ಎಂದರೇನು? ಹತ್ತು ವರ್ಷದ ಮಗುವಿಗೆ ಅರ್ಥವಾಗುವಂತೆ ವಿವರಿಸಿ.", "{c} ಬಗ್ಗೆ ಎರಡು ವಾಕ್ಯಗಳಲ್ಲಿ ಸರಳವಾಗಿ ಹೇಳಿ.",
]
SMALLTALK = [
    "ಶುಭೋದಯ!", "ಶುಭ ಸಂಜೆ, ಹೇಗಿದ್ದೀರಿ?", "ನಾನು ಇವತ್ತು ತುಂಬಾ ದಣಿದಿದ್ದೇನೆ.",
    "ಪರೀಕ್ಷೆಯ ಫಲಿತಾಂಶದ ಬಗ್ಗೆ ತುಂಬಾ ಭಯವಾಗುತ್ತಿದೆ.", "ನನ್ನ ಸ್ನೇಹಿತ ನನ್ನ ಜೊತೆ ಮಾತನಾಡುತ್ತಿಲ್ಲ, ಬೇಸರವಾಗಿದೆ.",
    "ನನಗೆ ಹೊಸ ಕೆಲಸ ಸಿಕ್ಕಿದೆ! ತುಂಬಾ ಖುಷಿಯಾಗಿದೆ.", "ನನಗೆ ಏನೂ ಮಾಡಲು ಮನಸ್ಸಿಲ್ಲ.",
    "ಧನ್ಯವಾದಗಳು, ನಿಮ್ಮ ಸಹಾಯ ಉಪಯುಕ್ತವಾಗಿತ್ತು.", "ಇವತ್ತು ನನ್ನ ಹುಟ್ಟುಹಬ್ಬ!", "ನನಗೆ ನಿದ್ರೆ ಬರುತ್ತಿಲ್ಲ.",
    "ನನ್ನ ಮಗ ಹೊಸ ಶಾಲೆಗೆ ಹೋಗುತ್ತಿದ್ದಾನೆ, ಅವನಿಗೆ ಶುಭ ಹಾರೈಸಿ.", "ಬೇಸರವಾಗುತ್ತಿದೆ, ಏನಾದರೂ ಮಾತಾಡೋಣ.",
]
SMALLTALK_EXPAND_TOPICS = [
    "ದಿನದ ಶುಭಾಶಯ ಮತ್ತು ಕುಶಲ ವಿಚಾರಣೆ", "ದಣಿವು ಅಥವಾ ಬೇಸರ ಹಂಚಿಕೊಳ್ಳುವುದು", "ಸಂತೋಷದ ಸುದ್ದಿ ಹಂಚಿಕೊಳ್ಳುವುದು",
    "ಪರೀಕ್ಷೆ ಅಥವಾ ಸಂದರ್ಶನದ ಆತಂಕ", "ಸ್ನೇಹಿತರೊಂದಿಗೆ ಮನಸ್ತಾಪ", "ನಿದ್ರೆ ಬರದಿರುವುದು", "ಧನ್ಯವಾದ ಹೇಳುವುದು",
    "ಹಬ್ಬದ ಶುಭಾಶಯ ಕೋರುವುದು",
]
TRANSLATE_EN = [
    "Please send me the report by tomorrow evening.", "The meeting has been postponed to next week.",
    "I am learning to cook traditional dishes.", "Could you tell me the way to the nearest bus stop?",
    "Drinking enough water is important for good health.", "My brother works in a software company in Bengaluru.",
    "The train will arrive at the station at six o'clock.", "Thank you for inviting us to your wedding.",
    "It has been raining heavily since morning.", "I would like to book a table for four people.",
    "Please keep your mobile phones on silent.", "The library is open from nine to five.",
    "He forgot to bring his umbrella today.", "We should plant more trees in our neighbourhood.",
    "Can you help me fill out this form?", "Education is the most powerful tool for change.",
]
TRANSLATE_PHRASINGS = ["ಈ ವಾಕ್ಯವನ್ನು ಕನ್ನಡಕ್ಕೆ ಅನುವಾದಿಸಿ: {e}", 'ಕನ್ನಡದಲ್ಲಿ ಹೇಗೆ ಹೇಳುವುದು: "{e}"']

TECH_TERMS = [
    "API", "database", "Git", "Wi-Fi router", "Excel formula", "RAM", "password manager", "WhatsApp backup",
    "UPI", "OTP", "cloud storage", "Python", "JavaScript", "Docker", "SQL query", "machine learning", "Linux",
    "Bluetooth", "VPN", "pdf file",
]
TECH_PHRASINGS = [
    "ನನಗೆ {t} ಅರ್ಥ ಆಗ್ತಿಲ್ಲ, ಸರಳವಾಗಿ ವಿವರಿಸಿ.", "{t} ಅಂದ್ರೆ ಏನು? ಉದಾಹರಣೆ ಸಹಿತ ಹೇಳಿ.",
    "ನನ್ನ ಕೆಲಸದಲ್ಲಿ {t} ಹೇಗೆ ಉಪಯೋಗಿಸಬೇಕು?",
]
TECH_SITUATIONS = [
    "ನಾಳೆ project submit ಮಾಡಬೇಕು, ಸಮಯ ಇಲ್ಲ. ಏನು ಮಾಡಲಿ?", "meeting ಗೆ prepare ಆಗೋದು ಹೇಗೆ?",
    "ನನ್ನ laptop ತುಂಬಾ slow ಆಗಿದೆ, ಏನು ಮಾಡಬೇಕು?", "ನನ್ನ phone ನಲ್ಲಿ storage full ಆಗಿದೆ, ಹೇಗೆ clean ಮಾಡಲಿ?",
    "interview ಗೆ ಹೇಗೆ prepare ಮಾಡಬೇಕು?", "ನಾನು resume ಹೇಗೆ ಬರೆಯಬೇಕು?",
    "ನನ್ನ email ನಲ್ಲಿ spam ತುಂಬಾ ಬರ್ತಿದೆ, ಏನು ಮಾಡಲಿ?", "online class ನಲ್ಲಿ focus ಮಾಡೋದು ಹೇಗೆ?",
    "ಹೊಸ app install ಮಾಡುವ ಮೊದಲು ಏನು check ಮಾಡಬೇಕು?",
    "ModuleNotFoundError: No module named 'numpy' ಅಂತ error ಬರ್ತಿದೆ, ಏನು ಮಾಡಲಿ?",
]
CODE_SNIPPETS = [
    "```python\nfor i in range(3):\n    print(i * 2)\n```",
    "```python\nnums = [1, 2, 3, 4]\nprint(sum(nums) / len(nums))\n```",
    '```python\nname = input()\nprint("Hello", name)\n```',
    "```sql\nSELECT name FROM students WHERE marks > 80;\n```",
    "```javascript\nconst total = items.reduce((a, b) => a + b, 0);\n```",
    '```bash\nls -l | grep ".txt"\n```',
]
FACTS = [  # (question, keywords; at least one must appear in the answer)
    ("ಜೋಗ ಜಲಪಾತ ಯಾವ ನದಿಯಿಂದ ಉಂಟಾಗಿದೆ?", ["ಶರಾವತಿ"]),
    ("ಹಂಪಿ ಯಾವ ಸಾಮ್ರಾಜ್ಯದ ರಾಜಧಾನಿಯಾಗಿತ್ತು?", ["ವಿಜಯನಗರ"]),
    ("ಕುವೆಂಪು ಅವರಿಗೆ ಜ್ಞಾನಪೀಠ ಪ್ರಶಸ್ತಿ ತಂದುಕೊಟ್ಟ ಕೃತಿ ಯಾವುದು?", ["ರಾಮಾಯಣ ದರ್ಶನಂ", "ರಾಮಾಯಣ"]),
    ("ಕಾವೇರಿ ನದಿ ಹುಟ್ಟುವ ಸ್ಥಳ ಯಾವುದು?", ["ತಲಕಾವೇರಿ"]),
    ("ಕರ್ನಾಟಕ ರಾಜ್ಯೋತ್ಸವವನ್ನು ಯಾವ ತಿಂಗಳಲ್ಲಿ ಆಚರಿಸಲಾಗುತ್ತದೆ?", ["ನವೆಂಬರ್"]),
    ("ಶ್ರವಣಬೆಳಗೊಳದ ಪ್ರಸಿದ್ಧ ಪ್ರತಿಮೆ ಯಾವುದು?", ["ಗೊಮ್ಮಟ", "ಬಾಹುಬಲಿ"]),
    ("ಯಕ್ಷಗಾನ ಕರ್ನಾಟಕದ ಯಾವ ಭಾಗದಲ್ಲಿ ಹೆಚ್ಚು ಪ್ರಸಿದ್ಧ?", ["ಕರಾವಳಿ", "ಉಡುಪಿ", "ದಕ್ಷಿಣ ಕನ್ನಡ"]),
    ("ಕರ್ನಾಟಕದ ರಾಜ್ಯ ಪ್ರಾಣಿ ಯಾವುದು?", ["ಆನೆ"]),
    ("ಕರ್ನಾಟಕದ ರಾಜ್ಯ ಪಕ್ಷಿ ಯಾವುದು?", ["ನೀಲಕಂಠ"]),
    ("ಸೌರವ್ಯೂಹದ ಅತ್ಯಂತ ದೊಡ್ಡ ಗ್ರಹ ಯಾವುದು?", ["ಗುರು"]),
    ("ಭೂಮಿಯ ಸುತ್ತ ತಿರುಗುವ ನೈಸರ್ಗಿಕ ಉಪಗ್ರಹ ಯಾವುದು?", ["ಚಂದ್ರ"]),
    ("ಭಾರತದ ಸ್ವಾತಂತ್ರ್ಯ ದಿನಾಚರಣೆ ಯಾವ ತಿಂಗಳಲ್ಲಿ ಬರುತ್ತದೆ?", ["ಆಗಸ್ಟ್"]),
    ("ಬಸವಣ್ಣನವರು ಯಾವ ಸಾಹಿತ್ಯ ಪ್ರಕಾರದ ಮೂಲಕ ಪ್ರಸಿದ್ಧರು?", ["ವಚನ"]),
]
FACT_PHRASINGS = ["{q}", "ಸಂಕ್ಷಿಪ್ತವಾಗಿ ಹೇಳಿ: {q}"]

NAMES = [
    "ರಮೇಶ್", "ಸುಮಾ", "ಕಿರಣ್", "ಅನಿತಾ", "ಮಂಜುನಾಥ್", "ಪ್ರಿಯಾ", "ವಿಜಯ್", "ಲಕ್ಷ್ಮಿ", "ಸಂದೀಪ್", "ಶ್ರುತಿ", "ಅರುಣ್",
    "ಕವಿತಾ", "ನವೀನ್", "ರೇಖಾ", "ಹರೀಶ್", "ದೀಪಾ", "ಗಿರೀಶ್", "ಸವಿತಾ", "ಮಹೇಶ್", "ಸುನೀತಾ", "ಪ್ರಕಾಶ್", "ಭಾರತಿ",
    "ಚೇತನ್", "ಮೀನಾ",
]
CITIES = ["ಮೈಸೂರು", "ಹುಬ್ಬಳ್ಳಿ", "ಮಂಗಳೂರು", "ಬೆಳಗಾವಿ", "ಶಿವಮೊಗ್ಗ", "ಧಾರವಾಡ", "ತುಮಕೂರು", "ಬೆಂಗಳೂರು"]
FOODS = ["ಮಸಾಲೆ ದೋಸೆ", "ಬಿಸಿಬೇಳೆ ಬಾತ್", "ರಾಗಿ ಮುದ್ದೆ", "ಪಾಯಸ", "ಉಪ್ಪಿಟ್ಟು", "ಇಡ್ಲಿ"]

GROUNDED_INSTRUCTIONS = [
    ("grounded_sum", "ಈ ಪಠ್ಯವನ್ನು ಎರಡು ವಾಕ್ಯಗಳಲ್ಲಿ ಸಾರಾಂಶ ಮಾಡಿ."),
    ("grounded_sum", "ಈ ಪಠ್ಯದ ಮುಖ್ಯ ಅಂಶಗಳನ್ನು ಮೂರು ಬಿಂದುಗಳಲ್ಲಿ ಬರೆಯಿರಿ."),
    ("grounded_sum", "ಈ ಪಠ್ಯವನ್ನು ಸರಳ ಭಾಷೆಯಲ್ಲಿ ವಿವರಿಸಿ."),
    ("grounded_sum", "ಈ ಪಠ್ಯದಲ್ಲಿ ಉಲ್ಲೇಖಿಸಿರುವ ಪ್ರಮುಖ ಹೆಸರುಗಳು ಅಥವಾ ಸ್ಥಳಗಳು ಯಾವುವು?"),
    ("grounded_qa", None),   # teacher writes one question, then answers it
    ("grounded_qa", None),
]

# --------------------------------------------------------------------------------------
# Teacher prompts
# --------------------------------------------------------------------------------------
SYS_BASE = """ನೀವು ಸಹಾಯಕ ಕನ್ನಡ AI ಸಹಾಯಕ. ಬಳಕೆದಾರರ ಸಂದೇಶಕ್ಕೆ ಸ್ಪಷ್ಟ, ನಿಖರ ಮತ್ತು ನೈಸರ್ಗಿಕ ಕನ್ನಡದಲ್ಲಿ ಉತ್ತರಿಸಿ.

ನಿಯಮಗಳು:
1. ಶಿಷ್ಟ ಕನ್ನಡ ಬಳಸಿ; ಅಗತ್ಯವಿಲ್ಲದೆ ಇಂಗ್ಲಿಷ್ ಪದಗಳನ್ನು ಬಳಸಬೇಡಿ.
2. ನೇರವಾಗಿ ಉತ್ತರಿಸಿ; ಪೀಠಿಕೆ ಬೇಡ.
3. ಉತ್ತರ ಪೂರ್ಣಗೊಂಡ ತಕ್ಷಣ ನಿಲ್ಲಿಸಿ. ಉದ್ದ ಹೆಚ್ಚಿಸಲು ಅನಗತ್ಯ ವಾಕ್ಯಗಳನ್ನು ಸೇರಿಸಬೇಡಿ.
4. ನಿಮಗೆ ಖಚಿತವಿಲ್ಲದ ಮಾಹಿತಿಯನ್ನು ಊಹಿಸಬೇಡಿ; ಗೊತ್ತಿಲ್ಲದಿದ್ದರೆ 'ನನಗೆ ಖಚಿತವಿಲ್ಲ' ಎಂದು ಹೇಳಿ.
5. ನೀವು ಒಬ್ಬ AI ಸಹಾಯಕ. ಮನುಷ್ಯರಂತೆ ತಿನ್ನುವುದು, ಧರಿಸುವುದು ಅಥವಾ ಕುಟುಂಬ ಹೊಂದಿರುವುದನ್ನು ಹೇಳಬೇಡಿ."""
SYS_ADD = {
    "grounded": "\n6. ಕೊಟ್ಟಿರುವ ಪಠ್ಯದಲ್ಲಿರುವ ಮಾಹಿತಿಯನ್ನು ಮಾತ್ರ ಬಳಸಿ. ಪಠ್ಯದಲ್ಲಿ ಉತ್ತರ ಇಲ್ಲದಿದ್ದರೆ 'ಈ ಪಠ್ಯದಲ್ಲಿ ಆ ಮಾಹಿತಿ ಇಲ್ಲ' ಎಂದು ಹೇಳಿ.",
    "codemixed": "\n6. ಬಳಕೆದಾರರು ಬಳಸಿದ ತಾಂತ್ರಿಕ ಇಂಗ್ಲಿಷ್ ಪದಗಳನ್ನು ಹಾಗೆಯೇ ಉಳಿಸಿ; ಉಳಿದ ವಿವರಣೆ ಕನ್ನಡದಲ್ಲಿರಲಿ.",
    "fact": "\n6. ಚಿಕ್ಕ ಮತ್ತು ನೇರ ಉತ್ತರ (1–2 ವಾಕ್ಯ) ನೀಡಿ.",
    "translate": "\n6. ಅನುವಾದ ಮಾತ್ರ ನೀಡಿ; ಬೇರೆ ವಿವರಣೆ ಬೇಡ.",
    "letter": "\n6. ಪತ್ರ ಅಥವಾ ಸಂದೇಶವನ್ನು ನೇರವಾಗಿ ಬರೆಯಿರಿ.",
}
QGEN_SYS = """ಕೊಟ್ಟಿರುವ ಪಠ್ಯದಿಂದ ಉತ್ತರಿಸಬಹುದಾದ ಒಂದೇ ಒಂದು ಸ್ಪಷ್ಟ ಪ್ರಶ್ನೆಯನ್ನು ಕನ್ನಡದಲ್ಲಿ ಬರೆಯಿರಿ.
ಪ್ರಶ್ನೆಯಲ್ಲಿ ವಿಷಯದ ಹೆಸರನ್ನು ಸ್ಪಷ್ಟವಾಗಿ ಬರೆಯಿರಿ ('ಈ ವ್ಯಕ್ತಿ', 'ಅವನು' ಎಂದು ಬರೆಯಬೇಡಿ). ಪ್ರಶ್ನೆ ಮಾತ್ರ ಔಟ್ಪುಟ್ ಮಾಡಿ."""
EXPAND_SYS = "ನೀವು ಕನ್ನಡ AI ಸಹಾಯಕರಿಗೆ ಬಳಕೆದಾರರು ಕಳುಹಿಸಬಹುದಾದ ನೈಜ ಸಂದೇಶಗಳನ್ನು ಬರೆಯುವ ಸಹಾಯಕ."
EXPAND_USER = ("ಒಬ್ಬ ಬಳಕೆದಾರ ಕನ್ನಡ AI ಸಹಾಯಕರಿಗೆ '{topic}' ವಿಷಯದ ಬಗ್ಗೆ ಕಳುಹಿಸಬಹುದಾದ {k} ವಿಭಿನ್ನ ಸಂದೇಶಗಳನ್ನು ಬರೆಯಿರಿ. "
               "ಪ್ರತಿಯೊಂದೂ ಬೇರೆ ಬೇರೆ ಶೈಲಿಯಲ್ಲಿರಲಿ (ಪ್ರಶ್ನೆ, ವಿನಂತಿ, ಸಮಸ್ಯೆಯ ವಿವರಣೆ). ಪ್ರತಿ ಸಂದೇಶ ಪ್ರತ್ಯೇಕ ಸಾಲಿನಲ್ಲಿರಲಿ, "
               "ಸಂಖ್ಯೆ ಹಾಕಬೇಡಿ. ಸಂದೇಶಗಳನ್ನು ಮಾತ್ರ ಔಟ್‌ಪುಟ್ ಮಾಡಿ.{extra}")
EXPAND_MULTITURN_USER = ("'{topic}' ವಿಷಯದ ಬಗ್ಗೆ {k} ವಿಭಿನ್ನ, ನೈಜ ಕನ್ನಡ ಸಂಭಾಷಣೆಗಳ user-turn sequence ರಚಿಸಿ. "
                         "ಪ್ರತಿ ಸಾಲಿನಲ್ಲಿ JSON string array ಮಾತ್ರ ಇರಲಿ; ಪ್ರತಿ array ಯಲ್ಲಿ 2 ರಿಂದ 4 user turns ಇರಲಿ. "
                         "ಪ್ರತಿ turn ಪ್ರತ್ಯೇಕ user ಸಂದೇಶವಾಗಿರಲಿ, assistant ಉತ್ತರಗಳನ್ನು ಸೇರಿಸಬೇಡಿ. "
                         "ಮುಂದಿನ turn ಹಿಂದಿನ turn/response ಗೆ ಸಹಜವಾಗಿ ಅನುಸರಿಸಲಿ. Markdown fences, numbering ಬೇಡ.{extra}")
EXPAND_CODEMIX = (" ಕನ್ನಡದ ಜೊತೆ ಇಂಗ್ಲಿಷ್ ತಾಂತ್ರಿಕ ಪದಗಳನ್ನು ಸ್ವಾಭಾವಿಕವಾಗಿ ಮಿಶ್ರ ಮಾಡಿ "
                  "(ಉದಾ: 'ನನ್ನ laptop slow ಆಗಿದೆ').")
DANGLING = ["ಈ ವ್ಯಕ್ತಿ", "ಈ ವ್ಯಕ್ತ", "ಅವನು", "ಅವಳು", "ಈತ", "ಆತ", "ಇವರು"]

# --------------------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------------------
def validate_turn(ans: str, finish: Optional[str], task: Task, ctx: str, passage: str = "",
                  prev_ans: Optional[str] = None, final: bool = True) -> Optional[str]:
    """Return a rejection reason, or None if the answer passes."""
    if not ans:
        return "empty"
    if finish == "length":
        return "truncated"
    body = INLINE_CODE.sub("", CODE_BLOCK.sub("", ans))
    if any(c.isalpha() and not is_kn(c) and not ("a" <= c.lower() <= "z") for c in body):
        return "foreign_script"
    words = LATIN_WORD.findall(body)
    if task.latin == "none":
        if words:
            return "latin_in_answer"
    else:
        allowed = ALLOW_LATIN | {w.lower() for w in LATIN_WORD.findall(ctx)}
        if any(w.lower() not in allowed for w in words):
            return "unlisted_latin"
        if kn_letters(body) < 3 * sum(len(w) for w in words):
            return "too_much_latin"
    n = len(ans.split())
    if n < task.min_words:
        return "too_short"
    if n > task.max_words:
        return "too_long"
    if kn_letters(body) < 6 and not CODE_BLOCK.search(ans):
        return "no_kannada"
    ws = body.split()
    grams = Counter(tuple(ws[i:i + 4]) for i in range(max(0, len(ws) - 3)))
    if grams and max(grams.values()) >= 3:
        return "repetition"
    if task.end_punct and not (ans.rstrip().endswith(ENDS) or ans.rstrip().endswith("```")):
        return "no_terminal_punct"
    if final:
        if task.expect_any and not any(kw_match(k, ans) for k in task.expect_any):
            return "expectation_failed"
        if task.expect_all and not all(kw_match(k, ans) for k in task.expect_all):
            return "expectation_failed"
        if task.check_shorter and prev_ans and len(ans.split()) > 0.8 * len(prev_ans.split()):
            return "not_shorter"
    if passage:
        if grounding_score(ans, passage) < 0.5:
            return "ungrounded"
        if not digits_of(ans) <= digits_of(passage) | digits_of(ctx):
            return "ungrounded_number"
    return None


def validate_question(q: str) -> Optional[str]:
    if not q.endswith("?"):
        return "no_question_mark"
    if LATIN_WORD.search(q):
        return "latin"
    if not (3 <= len(q.split()) <= 35) or kn_letters(q) < 6:
        return "length"
    if any(d in q for d in DANGLING):
        return "dangling_reference"
    return None


# --------------------------------------------------------------------------------------
# Eval-set filter
# --------------------------------------------------------------------------------------
class EvalSet:
    def __init__(self, prompts: List[str]):
        self.items = [set(TOKEN.findall(norm(p))) for p in prompts if p and p.strip()]
        self.items = [t for t in self.items if t]

    @classmethod
    def load(cls, path: Optional[str]) -> "EvalSet":
        prompts: List[str] = []
        if path:
            p = Path(path)
            raw = p.read_text(encoding="utf-8")

            def pick(o):
                if isinstance(o, str):
                    return [o]
                if isinstance(o, dict):
                    # Structured evaluation suites keep prompts under "cases".
                    # Prefer these prompt fields and ignore metadata/rubrics.
                    if isinstance(o.get("cases"), list):
                        return [s for case in o["cases"] for s in pick(case)]
                    for k in ("prompt", "user", "question", "input", "text"):
                        if isinstance(o.get(k), str):
                            return [o[k]]
                    if isinstance(o.get("messages"), list) and o["messages"]:
                        return [
                            m.get("content", "")
                            for m in o["messages"]
                            if isinstance(m, dict)
                            and m.get("role") == "user"
                            and isinstance(m.get("content"), str)
                        ]
                    return [v for v in (pick(x) for x in o.values() if isinstance(x, (list, dict))) for v in v]
                if isinstance(o, list):
                    return [s for x in o for s in pick(x)]
                return []
            try:
                prompts = pick(json.loads(raw))
            except json.JSONDecodeError:
                for line in raw.splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        prompts.extend(pick(json.loads(line)))
                    except json.JSONDecodeError:
                        prompts.append(line)
            LOG.info("Loaded %d eval prompts from %s", len(prompts), path)
        return cls(prompts)

    def near(self, text: str) -> bool:
        ts = set(TOKEN.findall(norm(text)))
        if not ts:
            return False
        for e in self.items:
            if len(e) >= 2 and e <= ts:          # candidate contains the whole eval prompt
                return True
            if len(ts | e) and len(ts & e) / len(ts | e) >= 0.6:
                return True
        return False


# --------------------------------------------------------------------------------------
# Bank construction
# --------------------------------------------------------------------------------------
MULTITURN_TOPICS = [
    "ನನ್ನ ಹೆಸರು, ಊರು ಮತ್ತು ಇಷ್ಟಗಳನ್ನು ನೆನಪಿಡುವುದು",
    "ಬಳಕೆದಾರರು ಮೊದಲು ಹೇಳಿದ ಮಾಹಿತಿಯನ್ನು ತಿದ್ದುವುದು",
    "ಮೊದಲ ಉತ್ತರವನ್ನು ಇನ್ನೂ ಚಿಕ್ಕದಾಗಿಸಲು ಕೇಳುವುದು",
    "ಹಿಂದಿನ ಉತ್ತರದ ಒಂದು ಅಂಶದ ಬಗ್ಗೆ ಮುಂದುವರಿದು ಕೇಳುವುದು",
    "ತಪ್ಪಾಗಿ ಅರ್ಥ ಮಾಡಿಕೊಂಡಾಗ ಸಹಾಯಕನನ್ನು ಸರಿಪಡಿಸುವುದು",
    "ಯೋಜನೆ ರೂಪಿಸಿ ನಂತರ ಒಂದು ವಿವರ ಬದಲಿಸುವುದು",
    "ವೈಯಕ್ತಿಕ ಆಯ್ಕೆಯನ್ನು ಹೇಳಿ ನಂತರ ಅದನ್ನು ನೆನಪಿದೆಯೇ ಎಂದು ಕೇಳುವುದು",
    "ಸಲಹೆ ಕೇಳಿ ನಂತರ ಇನ್ನೊಂದು ಆಯ್ಕೆಯೊಂದಿಗೆ ಹೋಲಿಕೆ ಮಾಡುವುದು",
    "ಒಂದು ಉತ್ತರವನ್ನು ಹೆಚ್ಚು ಸರಳವಾಗಿ ವಿವರಿಸಲು ಕೇಳುವುದು",
    "ಹಿಂದಿನ ಸಂದೇಶದ ಆಧಾರದಲ್ಲಿ ಮುಂದಿನ ಹಂತ ಕೇಳುವುದು",
    "ಸ್ನೇಹಪೂರ್ಣ ಮಾತುಕತೆಯಲ್ಲಿ ವಿಷಯವನ್ನು ಕ್ರಮೇಣ ಸ್ಪಷ್ಟಪಡಿಸುವುದು",
    "ಒಂದು ಕೆಲಸಕ್ಕೆ ಆದ್ಯತೆಗಳನ್ನು ಹೇಳಿ ನಂತರ ಬದಲಾಯಿಸುವುದು",
]

EXPAND_SPECS = [  # (kind, pool, topics, extra instruction)
    ("rewrite", "behavior", REWRITE_SENTENCES,
     "ಪ್ರತಿ prompt ಒಂದು ಸ್ಪಷ್ಟ rewrite, tone-change, grammar-check ಅಥವಾ paraphrase ವಿನಂತಿಯಾಗಿರಲಿ. ವಿಷಯದಲ್ಲಿರುವ ವಾಕ್ಯವನ್ನು ಬಳಸಿ."),
    ("advice", "behavior", ADVICE_TOPICS, ""),
    ("letter", "behavior", LETTER_SITUATIONS, ""),
    ("explain", "behavior", EXPLAIN_CONCEPTS,
     "ಪ್ರತಿ prompt ಈ ವಿಷಯವನ್ನು ಸರಳ ಕನ್ನಡದಲ್ಲಿ ವಿವರಿಸಲು ಕೇಳಲಿ; ವಿಷಯದ ಹೆಸರನ್ನು prompt ನಲ್ಲಿ ಸ್ಪಷ್ಟವಾಗಿ ಸೇರಿಸಿ."),
    ("smalltalk", "behavior", SMALLTALK_EXPAND_TOPICS, ""),
    ("translate", "behavior", TRANSLATE_EN,
     "English sentence ಅನ್ನು prompt ನಲ್ಲಿ ಉಳಿಸಿ, ಅದನ್ನು ಕನ್ನಡಕ್ಕೆ ಅನುವಾದಿಸಲು ಕೇಳಿ. English text ಈ task ಗೆ ಉದ್ದೇಶಿತವಾಗಿದೆ."),
    ("codemixed", "codemixed", TECH_TERMS + TECH_SITUATIONS, EXPAND_CODEMIX),
    ("code", "codemixed", ["Python for loops", "Python exceptions", "SQL joins", "SQL filtering", "JavaScript arrays", "JavaScript promises", "Git merge conflicts", "Docker containers", "REST API requests", "JSON parsing", "pandas data frames", "HTTP status codes"],
     "ಪ್ರತಿ prompt code snippet ಅಥವಾ error message ಬಗ್ಗೆ ಕೇಳುವ ನೈಸರ್ಗಿಕ code-mixed ಪ್ರಶ್ನೆಯಾಗಿರಲಿ. Prompt ಒಂದೇ ಸಾಲಿನಲ್ಲಿ ಇರಲಿ; code ಅನ್ನು inline ಆಗಿ ಮಾತ್ರ ಸೇರಿಸಿ."),
    ("mt_followup", "multiturn", MULTITURN_TOPICS,
     "ಪ್ರತಿ ಸಾಲು JSON string array ಆಗಿರಲಿ: 2–4 user turns. ಎಲ್ಲ turns ಕನ್ನಡದಲ್ಲಿರಲಿ. ನಂತರದ turn ಹಿಂದಿನ ಸಂಭಾಷಣೆಯನ್ನು ಅವಲಂಬಿಸಿರಲಿ. Assistant ಉತ್ತರಗಳನ್ನು ಸೇರಿಸಬೇಡಿ."),
]


def load_passages(path: Optional[str]) -> List[Tuple[str, str]]:
    out: List[Tuple[str, str]] = []
    if path and Path(path).exists():
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                d = json.loads(line)
                out.append((str(d.get("id", len(out))), d["text"]))
    return out


def build_bank(args, rng: random.Random, evalset: EvalSet) -> Dict[str, List[Task]]:
    pools: Dict[str, List[Task]] = {"behavior": [], "grounded": [], "multiturn": [], "codemixed": [], "facts": []}

    for i, s in enumerate(REWRITE_SENTENCES):
        for j, ph in enumerate(REWRITE_PHRASINGS):
            pools["behavior"].append(mk("behavior", "rewrite", [ph.format(s=s)], f"rw{i}"))
    for i, s in enumerate(LETTER_SITUATIONS):
        for ph in LETTER_PHRASINGS:
            pools["behavior"].append(mk("behavior", "letter", [ph.format(s=s)], f"lt{i}"))
    for i, t in enumerate(ADVICE_TOPICS):
        for ph in ADVICE_PHRASINGS:
            pools["behavior"].append(mk("behavior", "advice", [ph.format(t=t)], f"adv{i}"))
    for i, c in enumerate(EXPLAIN_CONCEPTS):
        for ph in EXPLAIN_PHRASINGS:
            pools["behavior"].append(mk("behavior", "explain", [ph.format(c=c)], f"ex{i}"))
    for i, s in enumerate(SMALLTALK):
        pools["behavior"].append(mk("behavior", "smalltalk", [s], f"st{i}"))
    for i, e in enumerate(TRANSLATE_EN):
        for ph in TRANSLATE_PHRASINGS:
            pools["behavior"].append(mk("behavior", "translate", [ph.format(e=e)], f"tr{i}"))

    for i, t in enumerate(TECH_TERMS):
        for ph in TECH_PHRASINGS:
            pools["codemixed"].append(mk("codemixed", "codemixed", [ph.format(t=t)], f"tt{i}"))
    for i, s in enumerate(TECH_SITUATIONS):
        pools["codemixed"].append(mk("codemixed", "codemixed", [s], f"ts{i}"))
    for i, code in enumerate(CODE_SNIPPETS):
        pools["codemixed"].append(mk("codemixed", "code", [f"ಈ code ಏನು ಮಾಡುತ್ತದೆ?\n\n{code}"], f"code{i}"))

    for i, (q, kws) in enumerate(FACTS):
        for ph in FACT_PHRASINGS:
            pools["facts"].append(mk("facts", "fact", [ph.format(q=q)], f"fact{i}", expect_any=kws))

    # multi-turn scripts (answers are verified programmatically)
    for n in NAMES:
        pools["multiturn"].append(mk("multiturn", "mt_name", [f"ನನ್ನ ಹೆಸರು {n}.", "ನನ್ನ ಹೆಸರು ಏನು?"], f"n:{n}", expect_any=[n]))
        pools["multiturn"].append(mk("multiturn", "mt_name", [f"ನಮಸ್ಕಾರ, ನಾನು {n}. ನಿಮ್ಮನ್ನು ಭೇಟಿಯಾಗಿ ಸಂತೋಷವಾಯಿತು.",
                                                              "ನಾನು ಯಾರು ಎಂದು ನಿಮಗೆ ನೆನಪಿದೆಯೇ?"], f"n2:{n}", expect_any=[n]))
    combos = [(n, c) for n in NAMES for c in CITIES]
    rng.shuffle(combos)
    for n, c in combos[:100]:
        pools["multiturn"].append(mk("multiturn", "mt_name", [
            f"ನನ್ನ ಹೆಸರು {n}.", f"ನಾನು {c} ನಗರದಲ್ಲಿ ವಾಸಿಸುತ್ತೇನೆ.", "ನನ್ನ ಹೆಸರು ಮತ್ತು ನಾನು ಎಲ್ಲಿ ವಾಸಿಸುತ್ತೇನೆ ಎಂದು ಹೇಳಿ."],
            f"nc:{n}:{c}", expect_all=[n, c]))
    for f in FOODS:
        pools["multiturn"].append(mk("multiturn", "mt_pref", [f"ನನಗೆ {f} ಅಂದ್ರೆ ತುಂಬಾ ಇಷ್ಟ.", "ನನ್ನ ಮೆಚ್ಚಿನ ತಿಂಡಿ ಯಾವುದು ಎಂದು ಹೇಳಿ."], f"p:{f}", expect_any=[f]))
        pools["multiturn"].append(mk("multiturn", "mt_pref", [f"ನನ್ನ ಮೆಚ್ಚಿನ ಆಹಾರ {f}.", "ನನ್ನ ಮೆಚ್ಚಿನ ಆಹಾರ ಏನು?"], f"p2:{f}", expect_any=[f]))
    pairs = [(a, b) for a in NAMES for b in NAMES if a != b]
    rng.shuffle(pairs)
    for a, b in pairs[:60]:
        pools["multiturn"].append(mk("multiturn", "mt_fix", [
            f"ನನ್ನ ಹೆಸರು {a}.", f"ಕ್ಷಮಿಸಿ, ತಪ್ಪಾಗಿ ಹೇಳಿದೆ. ನನ್ನ ಹೆಸರು {b}.", "ಈಗ ನನ್ನ ಹೆಸರು ಏನು?"], f"fix:{a}:{b}", expect_any=[b]))
    for i, t in enumerate(ADVICE_TOPICS):
        pools["multiturn"].append(mk("multiturn", "mt_shorten", [ADVICE_PHRASINGS[0].format(t=t), "ಇನ್ನೂ ಚಿಕ್ಕದಾಗಿ ಹೇಳಿ."],
                                     f"sh{i}", check_shorter=True))

    # passages -> grounded
    for pid, text in load_passages(args.passages_file):
        kind, instr = rng.choice(GROUNDED_INSTRUCTIONS)
        if instr is None:
            pools["grounded"].append(mk("grounded", "grounded_qa", [], f"passage:{pid}", passage=text, gen_question=True))
        else:
            pools["grounded"].append(mk("grounded", kind, [f"ಪಠ್ಯ:\n{text}\n\n{instr}"], f"passage:{pid}", passage=text))

        # Passage-backed factual extraction scales the facts pool without inventing
        # answer keys. The passage is included in the user turn and checked by
        # grounding_score() plus numeric consistency in validate_turn().
        title = text.splitlines()[0].strip() if text.splitlines() else "ಈ ವಿಷಯ"
        pools["facts"].append(mk(
            "facts", "grounded_qa",
            [f"ಪಠ್ಯ:\n{text}\n\nಕೊಟ್ಟಿರುವ ಪಠ್ಯವನ್ನು ಮಾತ್ರ ಆಧರಿಸಿ {title} ಕುರಿತು ಒಂದು ಮುಖ್ಯ ಸಂಗತಿಯನ್ನು ಚಿಕ್ಕದಾಗಿ ತಿಳಿಸಿ."],
            f"passage:{pid}", passage=text
        ))

    # teacher-expanded prompts
    exp_path = Path(args.out_dir) / "expanded_prompts.jsonl"
    if exp_path.exists():
        for line in exp_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            pool, kind = d.get("pool"), d.get("kind")
            if pool not in pools or not isinstance(kind, str) or (kind not in KIND_CFG and not kind.startswith("mt_")):
                LOG.warning("Skipping expanded prompt with unknown pool/kind: %s/%s", pool, kind)
                continue
            raw_turns = d.get("turns") if isinstance(d.get("turns"), list) else [d.get("prompt", "")]
            turns = [clean(t) for t in raw_turns if isinstance(t, str) and clean(t)]
            if not turns:
                continue
            pools[pool].append(mk(pool, kind, turns, f"{kind}:{d.get('topic', 'expanded')}"))

    # dedupe by first turn, eval-filter single-turn pools
    dropped = Counter()
    for pool, tasks in pools.items():
        seen: Set[str] = set()
        kept: List[Task] = []
        for t in tasks:
            key = "||".join(norm(x) for x in t.turns) + "|" + t.passage[:100]
            if key in seen:
                dropped["duplicate"] += 1
                continue
            seen.add(key)
            if pool in ("behavior", "codemixed", "facts") and evalset.near(t.turns[0]):
                dropped["near_eval"] += 1
                continue
            kept.append(t)
        rng.shuffle(kept)
        pools[pool] = kept
    if dropped:
        LOG.info("Bank filtering dropped: %s", dict(dropped))
    return pools


# --------------------------------------------------------------------------------------
# Teacher client
# --------------------------------------------------------------------------------------
async def detect_server(session: aiohttp.ClientSession, base: str, model: str) -> Tuple[bool, str]:
    t = aiohttp.ClientTimeout(total=5)
    try:  # Ollama first: it also serves /v1/models, so check its native endpoint before vLLM's
        async with session.get(f"{base}/api/tags", timeout=t) as r:
            if r.status == 200:
                names = [m.get("name") for m in (await r.json()).get("models", [])]
                if names and model not in names and f"{model}:latest" not in names:
                    LOG.warning("Model %s not in Ollama tags: %s", model, names)
                LOG.info("Detected Ollama at %s", base)
                return False, model
    except Exception:
        pass
    try:
        async with session.get(f"{base}/v1/models", timeout=t) as r:
            if r.status == 200:
                ids = [m["id"] for m in (await r.json()).get("data", [])]
                if model not in ids:
                    if len(ids) == 1:
                        LOG.warning("Model %s not served; using %s", model, ids[0])
                        model = ids[0]
                    else:
                        raise SystemExit(f"--model {model} not served by vLLM. Available: {ids}")
                LOG.info("Detected vLLM at %s", base)
                return True, model
    except SystemExit:
        raise
    except Exception as e:
        raise SystemExit(f"Cannot reach teacher at {base}: {e}")
    raise SystemExit(f"Cannot reach teacher at {base}")


class Teacher:
    def __init__(self, session, base, vllm, model, timeout):
        self.session, self.base, self.vllm, self.model, self.timeout = session, base, vllm, model, timeout
        self.stats: Counter = Counter()
        self._warned: Set[str] = set()

    async def chat(self, messages: List[dict], temperature: float, max_tokens: int) -> Tuple[Optional[str], Optional[str]]:
        # repetition penalty is pinned to 1.0: penalising repeated tokens damages Kannada text
        if self.vllm:
            url = f"{self.base}/v1/chat/completions"
            payload = {"model": self.model, "messages": messages, "temperature": temperature, "top_p": 0.9,
                       "max_tokens": max_tokens, "repetition_penalty": 1.0}
        else:
            url = f"{self.base}/api/chat"
            payload = {"model": self.model, "messages": messages, "stream": False,
                       "options": {"temperature": temperature, "top_p": 0.9, "num_predict": max_tokens,
                                   "repeat_penalty": 1.0}}
        for attempt in range(3):
            try:
                async with self.session.post(url, json=payload, timeout=aiohttp.ClientTimeout(total=self.timeout)) as r:
                    if r.status == 200:
                        d = await r.json()
                        if self.vllm:
                            ch = d["choices"][0]
                            return ch["message"]["content"] or "", ch.get("finish_reason")
                        return d.get("message", {}).get("content", ""), d.get("done_reason")
                    self.stats[f"http_{r.status}"] += 1
                    if f"http_{r.status}" not in self._warned:
                        self._warned.add(f"http_{r.status}")
                        LOG.warning("Teacher HTTP %d: %s", r.status, (await r.text())[:200])
            except Exception as e:
                self.stats[f"exc_{type(e).__name__}"] += 1
                if type(e).__name__ not in self._warned:
                    self._warned.add(type(e).__name__)
                    LOG.warning("Teacher request error: %s: %s", type(e).__name__, e)
            await asyncio.sleep(1 + attempt)
        return None, None


def system_for(task: Task) -> str:
    key = "grounded" if task.pool == "grounded" or task.passage else ("codemixed" if task.pool == "codemixed" else task.kind)
    return SYS_BASE + SYS_ADD.get(key, "")


# --------------------------------------------------------------------------------------
# Generation
# --------------------------------------------------------------------------------------
class Scheduler:
    def __init__(self, queues: Dict[str, List[Task]], quota: Dict[str, int], done: Counter):
        self.queues, self.quota, self.done = queues, quota, done
        self.inflight: Counter = Counter()
        self.halted: Set[str] = set()

    def next(self) -> Optional[Task]:
        best, best_def = None, 0
        for pool, q in self.queues.items():
            d = self.quota.get(pool, 0) - self.done[pool] - self.inflight[pool]
            if q and d > best_def and pool not in self.halted:
                best, best_def = pool, d
        if best is None:
            return None
        self.inflight[best] += 1
        return self.queues[best].pop()

    def idle(self) -> bool:
        return sum(self.inflight.values()) == 0


async def run_task(teacher: Teacher, task: Task, args, evalset: EvalSet, rejects: List[dict]) -> Tuple[Optional[List[dict]], Optional[str]]:
    system = system_for(task)
    turns = list(task.turns)
    if task.gen_question:
        q = None
        for _ in range(args.retries + 1):
            out, finish = await teacher.chat([{"role": "system", "content": QGEN_SYS},
                                              {"role": "user", "content": f"ಪಠ್ಯ:\n{task.passage}"}], 0.5, 120)
            if out is None:
                continue
            cand = clean(out).splitlines()[0].strip() if clean(out) else ""
            cand = re.sub(r"^(ಪ್ರಶ್ನೆ\s*[:：]\s*)", "", cand).strip()
            reason = validate_question(cand) or ("near_eval" if evalset.near(cand) else None)
            if reason is None:
                q = cand
                break
            teacher.stats[f"qgen:{reason}"] += 1
        if q is None:
            return None, "question_generation_failed"
        turns = [f"ಪಠ್ಯ:\n{task.passage}\n\nಪ್ರಶ್ನೆ: {q}"]

    history: List[dict] = []
    prev_ans: Optional[str] = None
    ctx_parts: List[str] = []
    for i, user in enumerate(turns):
        final = i == len(turns) - 1
        ctx_parts.append(user)
        ctx = "\n".join(ctx_parts)
        msgs = [{"role": "system", "content": system}] + history + [{"role": "user", "content": user}]
        ans, reason = None, "http_error"
        for _ in range(args.retries + 1):
            out, finish = await teacher.chat(msgs, task.temperature, task.max_tokens)
            if out is None:
                reason = "http_error"
                continue
            cand = clean(out)
            reason = validate_turn(cand, finish, task, ctx, passage=task.passage if final else "",
                                   prev_ans=prev_ans, final=final)
            if reason is None:
                ans = cand
                break
            teacher.stats[f"retry:{reason}"] += 1
        if ans is None:
            if len(rejects) < args.max_reject_log:
                rejects.append({"task_id": task.tid(), "pool": task.pool, "kind": task.kind, "reason": reason,
                                "turn": i, "user": user[-400:], "answer": (out or "")[:600]})
            return None, reason
        history += [{"role": "user", "content": user}, {"role": "assistant", "content": ans}]
        prev_ans = ans
    return history, None


def load_jsonl(path: Path) -> List[dict]:
    if not path.exists():
        return []
    rows = []
    malformed = 0
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            malformed += 1
            LOG.warning("Malformed JSONL in %s:%d (%s)", path, line_no, exc.msg)
    if malformed:
        LOG.warning("Skipped %d malformed JSONL row(s) from %s", malformed, path)
    return rows


async def cmd_generate(args) -> None:
    out_dir = Path(args.out_dir)
    if args.smoke_test:
        out_dir = out_dir / "smoke"
        args.target = args.smoke_n
    elif args.target is None:
        args.target = STAGE_CONFIG[args.stage]["target"]
    weights = STAGE_CONFIG[args.stage]["weights"]
    out_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir_main = str(Path(args.out_dir))
    rng = random.Random(args.seed)
    evalset = EvalSet.load(args.eval_file)
    # expanded prompts live in the main out dir even for smoke runs
    bank_args = argparse.Namespace(**{**vars(args), "out_dir": args.out_dir_main})
    pools = build_bank(bank_args, rng, evalset)

    raw_path, rej_path = out_dir / "raw.jsonl", out_dir / "rejected.jsonl"
    raw_rows = load_jsonl(raw_path)
    done_ids = {
        r["meta"]["task_id"] for r in raw_rows
        if isinstance(r, dict) and isinstance(r.get("meta"), dict)
        and isinstance(r["meta"].get("task_id"), str)
    }
    if not args.retry_rejected:
        done_ids |= {
            r["task_id"] for r in load_jsonl(rej_path)
            if isinstance(r, dict) and isinstance(r.get("task_id"), str)
        }
    done: Counter = Counter(
        r["meta"]["pool"] for r in raw_rows
        if isinstance(r, dict) and isinstance(r.get("meta"), dict)
        and isinstance(r["meta"].get("pool"), str)
    )

    for pool in pools:
        pools[pool] = [t for t in pools[pool] if t.tid() not in done_ids]

    desired = allocate_quotas(args.target, weights)
    bank_capacity = {p: done[p] + len(pools[p]) for p in pools}
    quota = {}
    for p, want in desired.items():
        cap = bank_capacity[p]
        quota[p] = min(want, cap)
        if cap < want:
            LOG.warning(
                "Pool %-9s needs %d total rows but the current bank supports %d. "
                "Expand this pool or add passages; its quota will NOT be reassigned.",
                p, want, cap,
            )
    LOG.info("Stage: %s | target: %d", args.stage, args.target)
    LOG.info("Bank (remaining tasks): %s", {p: len(t) for p, t in pools.items()})
    LOG.info("Desired quotas: %s", desired)
    LOG.info("Available quotas: %s | already accepted: %s", quota, dict(done))

    sched = Scheduler(pools, quota, done)
    rejects: List[dict] = []
    outcome: Counter = Counter()
    reasons: Counter = Counter()
    pool_reasons: Dict[str, Counter] = {p: Counter() for p in pools}
    start, written = time.time(), 0

    async with aiohttp.ClientSession() as session:
        base = f"http://{args.host}:{args.port}"
        vllm, model = await detect_server(session, base, args.model)
        teacher = Teacher(session, base, vllm, model, args.timeout)
        fout = open(raw_path, "a", encoding="utf-8")
        frej = open(rej_path, "a", encoding="utf-8")

        async def worker() -> None:
            nonlocal written
            while True:
                task = sched.next()
                if task is None:
                    if sched.idle():
                        return
                    await asyncio.sleep(0.2)
                    continue
                try:
                    msgs, reason = await run_task(teacher, task, args, evalset, rejects)
                except Exception as e:  # never let one task kill a worker
                    msgs, reason = None, f"exception_{type(e).__name__}"
                sched.inflight[task.pool] -= 1
                if msgs is None:
                    outcome[f"{task.pool}:rejected"] += 1
                    reasons[reason] += 1
                    pool_reasons[task.pool][reason] += 1
                    acc, rej = outcome[f"{task.pool}:accepted"], outcome[f"{task.pool}:rejected"]
                    if task.pool not in sched.halted and acc + rej >= args.halt_after and acc / (acc + rej) < 0.10:
                        sched.halted.add(task.pool)
                        LOG.error("Halting pool '%s': %d/%d tasks accepted this run. Top reasons: %s. "
                                  "Check the teacher model/prompt before spending more GPU time.",
                                  task.pool, acc, acc + rej, pool_reasons[task.pool].most_common(3))
                    frej.write(json.dumps({"task_id": task.tid(), "pool": task.pool, "kind": task.kind, "reason": reason},
                                          ensure_ascii=False) + "\n")
                    while rejects:
                        frej.write(json.dumps(rejects.pop(0), ensure_ascii=False) + "\n")
                    frej.flush()
                    continue
                row = {"messages": msgs, "meta": {"task_id": task.tid(), "pool": task.pool, "kind": task.kind,
                                                  "base_id": task.base_id, "teacher": model}}
                fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                fout.flush()
                done[task.pool] += 1
                outcome[f"{task.pool}:accepted"] += 1
                written += 1
                if args.smoke_test:
                    print("\n" + "=" * 60 + f"\n[{task.pool}/{task.kind}]")
                    for m in msgs:
                        print(f"{m['role']:>9}: {m['content'][:500]}")
                if written % 25 == 0:
                    LOG.info("accepted %d this run | %.2f rows/s | by pool %s", written,
                             written / max(time.time() - start, 1), dict(done))

        await asyncio.gather(*[worker() for _ in range(args.workers)])
        fout.close()
        frej.close()

    LOG.info("=" * 60)
    LOG.info("Accepted this run: %d | totals by pool: %s", written, dict(done))
    LOG.info("Task outcomes: %s", dict(outcome))
    LOG.info("Final-rejection reasons: %s", dict(reasons))
    LOG.info("Per-attempt retry/error counters: %s", dict(teacher.stats))
    shortfalls = {p: max(0, desired.get(p, 0) - done[p]) for p in desired}
    generation_report = {
        "stage": args.stage,
        "target": args.target,
        "desired_pool_quotas": desired,
        "accepted_by_pool_total": dict(done),
        "pool_shortfalls": shortfalls,
        "target_pool_quotas_met": not any(shortfalls.values()),
        "accepted_this_run": written,
        "rejected_this_run": dict(outcome),
        "rejection_reasons": dict(reasons),
        "available_bank_capacity_total": bank_capacity,
        "remaining_unscheduled_tasks": {p: len(q) for p, q in pools.items()},
        "teacher_model": model,
    }
    (out_dir / "generation_report.json").write_text(
        json.dumps(generation_report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    LOG.info("Generation report: %s", json.dumps(generation_report, ensure_ascii=False))
    LOG.info("Files: %s | %s | %s", raw_path, rej_path, out_dir / "generation_report.json")


# --------------------------------------------------------------------------------------
# Prompt expansion
# --------------------------------------------------------------------------------------
async def cmd_expand(args) -> None:
    if args.k < 1 or args.rounds < 1 or args.workers < 1:
        raise SystemExit("--k, --rounds, and --workers must all be >= 1")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "expanded_prompts.jsonl"
    existing = load_jsonl(path)
    seen = set()
    for row in existing:
        if not isinstance(row, dict):
            continue
        if isinstance(row.get("turns"), list):
            seen.add("||".join(norm(str(t)) for t in row["turns"]))
        elif isinstance(row.get("prompt"), str):
            seen.add(norm(row["prompt"]))

    topics_extra = json.loads(Path(args.topics_file).read_text(encoding="utf-8")) if args.topics_file else {}
    if not isinstance(topics_extra, dict):
        raise SystemExit("--topics-file must contain a JSON object mapping task kinds to topic arrays")
    evalset = EvalSet.load(args.eval_file)
    added = Counter()
    skipped = Counter()
    topic_jobs = 0

    async with aiohttp.ClientSession() as session:
        base = f"http://{args.host}:{args.port}"
        vllm, model = await detect_server(session, base, args.model)
        teacher = Teacher(session, base, vllm, model, args.timeout)
        sem = asyncio.Semaphore(args.workers)
        fout = open(path, "a", encoding="utf-8")

        async def one(kind: str, pool: str, topic: str, extra: str, round_index: int) -> None:
            prompt_template = EXPAND_MULTITURN_USER if kind.startswith("mt_") else EXPAND_USER
            round_hint = ""
            if round_index > 0:
                round_hint = (
                    f" ಈ ಬ್ಯಾಚ್ ಸುತ್ತು {round_index + 1}. ಹಿಂದಿನ ಸಾಮಾನ್ಯ ಪದಪ್ರಯೋಗಗಳನ್ನು ಮರುಬಳಕೆ ಮಾಡದೇ, "
                    "ಬೇರೆ ನೈಜ ಸಂದರ್ಭಗಳು, ವಾಕ್ಯ ರಚನೆಗಳು ಮತ್ತು ಪದಪ್ರಯೋಗಗಳನ್ನು ಆಯ್ಕೆಮಾಡಿ."
                )
            async with sem:
                out, _ = await teacher.chat(
                    [{"role": "system", "content": EXPAND_SYS},
                     {"role": "user", "content": prompt_template.format(
                         topic=topic, k=args.k, extra=extra + round_hint
                     )}],
                    0.8, 2200 if kind.startswith("mt_") else 1400
                )
            if not out:
                skipped[f"{kind}:empty_generation"] += 1
                return

            for line in clean(out).splitlines():
                if kind.startswith("mt_"):
                    candidate = re.sub(r"^\\s*(?:[-•*]|[\\d೦-೯]+[.)])\\s*", "", line.strip())
                    try:
                        turns = json.loads(candidate)
                    except json.JSONDecodeError:
                        skipped[f"{kind}:invalid_json_sequence"] += 1
                        continue
                    if not isinstance(turns, list) or not (2 <= len(turns) <= 4) or not all(isinstance(t, str) for t in turns):
                        skipped[f"{kind}:invalid_turn_count_or_type"] += 1
                        continue
                    turns = [clean(t) for t in turns]
                    if any(not t or not (3 <= len(t.split()) <= 45) or kn_letters(t) < 6 for t in turns):
                        skipped[f"{kind}:turn_length_or_language"] += 1
                        continue
                    if any(LATIN_WORD.search(t) for t in turns):
                        skipped[f"{kind}:latin_in_multiturn"] += 1
                        continue
                    key = "||".join(norm(t) for t in turns)
                    if key in seen:
                        skipped[f"{kind}:duplicate"] += 1
                        continue
                    if evalset.near(turns[0]):
                        skipped[f"{kind}:near_eval"] += 1
                        continue
                    seen.add(key)
                    fout.write(json.dumps(
                        {"kind": kind, "pool": pool, "topic": topic, "turns": turns, "prompt": turns[0]},
                        ensure_ascii=False
                    ) + "\\n")
                    fout.flush()
                    added[kind] += 1
                    continue

                p = re.sub(r"^\\s*(?:[-•*]|[\\d೦-೯]+[.)])\\s*", "", line).strip().strip('"“”')
                words = len(p.split())
                if not (3 <= words <= 45) or kn_letters(p) < 6:
                    skipped[f"{kind}:length_or_language"] += 1
                    continue
                # English is intentional input for translation/code tasks.
                if kind not in {"codemixed", "translate", "code"} and LATIN_WORD.search(p):
                    skipped[f"{kind}:latin_in_prompt"] += 1
                    continue
                if any(d in p for d in DANGLING):
                    skipped[f"{kind}:dangling_reference"] += 1
                    continue
                key = norm(p)
                if key in seen:
                    skipped[f"{kind}:duplicate"] += 1
                    continue
                if evalset.near(p):
                    skipped[f"{kind}:near_eval"] += 1
                    continue
                seen.add(key)
                fout.write(json.dumps(
                    {"kind": kind, "pool": pool, "topic": topic, "prompt": p},
                    ensure_ascii=False
                ) + "\\n")
                fout.flush()
                added[kind] += 1

        jobs = []
        for round_index in range(args.rounds):
            for kind, pool, topics, extra in EXPAND_SPECS:
                for topic in list(topics) + topics_extra.get(kind, []):
                    if not isinstance(topic, str) or not topic.strip():
                        skipped[f"{kind}:invalid_topic"] += 1
                        continue
                    jobs.append(one(kind, pool, topic, extra, round_index))
        topic_jobs = len(jobs)
        await asyncio.gather(*jobs)
        fout.close()

    all_rows = load_jsonl(path)
    totals_by_kind = Counter(
        row.get("kind", "unknown") for row in all_rows if isinstance(row, dict)
    )
    totals_by_pool = Counter(
        row.get("pool", "unknown") for row in all_rows if isinstance(row, dict)
    )
    report = {
        "teacher_model": model,
        "endpoint": base,
        "rounds_requested": args.rounds,
        "prompts_per_topic_per_round": args.k,
        "topic_jobs": topic_jobs,
        "existing_prompt_records_before_run": len(existing),
        "new_prompt_records_by_kind": dict(added),
        "skipped_by_reason": dict(skipped),
        "total_prompt_records_after_run": len(all_rows),
        "total_by_pool_after_run": dict(totals_by_pool),
        "total_by_kind_after_run": dict(totals_by_kind),
        "note": "Prompt bank size is only an upper bound on accepted SFT examples; generation_report.json is the source of truth for pool capacity and accepted teacher outputs.",
    }
    (out_dir / "expansion_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    LOG.info("Expanded prompts added: %s", dict(added))
    LOG.info("Prompt bank totals by pool: %s", dict(totals_by_pool))
    LOG.info("Expansion report: %s", out_dir / "expansion_report.json")

# --------------------------------------------------------------------------------------
# Passages from Kannada Wikipedia
# --------------------------------------------------------------------------------------
def passage_from_article(title: str, text: str) -> Optional[str]:
    """First clean paragraph, with the article title prepended so the subject is always named."""
    for p in (x.strip() for x in text.splitlines()):
        if not (250 <= len(p) <= 1000):
            continue
        letters = [c for c in p if c.isalpha()]
        if not letters or sum(is_kn(c) for c in letters) / len(letters) < 0.85:
            continue
        if sum(c.isdigit() or c in "೦೧೨೩೪೫೬೭೮೯" for c in p) / len(p) > 0.1:
            continue
        if p.count("|") or p.startswith(("*", "#", "=")):
            continue
        return f"{title.strip()}\n{p}"
    return None


def cmd_passages(args) -> None:
    from datasets import load_dataset  # lazy import
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ds = load_dataset("wikimedia/wikipedia", "20231101.kn", split="train", streaming=True)
    n = 0
    with open(out_dir / "passages.jsonl", "w", encoding="utf-8") as f:
        for item in ds:
            p = passage_from_article(item.get("title", ""), item.get("text", ""))
            if p:
                f.write(json.dumps({"id": item.get("id", n), "text": p}, ensure_ascii=False) + "\n")
                n += 1
                if n >= args.n:
                    break
    LOG.info("Wrote %d passages to %s (Wikipedia text is CC BY-SA: keep attribution in mind)", n, out_dir / "passages.jsonl")


# --------------------------------------------------------------------------------------
# Finalize
# --------------------------------------------------------------------------------------
def cmd_finalize(args) -> None:
    out_dir = Path(args.out_dir)
    rows = load_jsonl(out_dir / "raw.jsonl")
    seen_u: Set[str] = set()
    seen_a: Set[Tuple[str, str]] = set()
    kept, dropped = [], Counter()
    for r in rows:
        if not isinstance(r, dict) or not isinstance(r.get("messages"), list) or not isinstance(r.get("meta"), dict):
            dropped["invalid_record_schema"] += 1
            continue
        msgs, pool = r["messages"], r["meta"].get("pool")
        if not isinstance(pool, str) or not isinstance(r["meta"].get("base_id"), str) or not r["meta"]["base_id"]:
            dropped["missing_pool_or_base_id"] += 1
            continue
        if not msgs or any(not isinstance(m, dict) or m.get("role") not in {"user", "assistant", "system"} or not isinstance(m.get("content"), str) for m in msgs):
            dropped["invalid_message_schema"] += 1
            continue
        if msgs[-1].get("role") != "assistant":
            dropped["last_message_not_assistant"] += 1
            continue
        ukey = "||".join(norm(m["content"]) for m in msgs if m["role"] == "user")
        if not ukey:
            dropped["missing_user_turn"] += 1
            continue
        if ukey in seen_u:
            dropped["duplicate_prompt"] += 1
            continue
        if pool in ("behavior", "codemixed", "grounded"):
            kind = str(r["meta"].get("kind", "unknown"))
            akey = (pool + ":" + kind, " ".join(norm(msgs[-1]["content"]).split()[:12]))
            if akey in seen_a:
                dropped["duplicate_answer_start_within_task"] += 1
                continue
            seen_a.add(akey)
        seen_u.add(ukey)
        kept.append(r)
    train, val = [], []
    for r in kept:
        h = int(hashlib.md5(r["meta"]["base_id"].encode("utf-8")).hexdigest(), 16) % 1000
        (val if h < args.val_frac * 1000 else train).append(r)
    for name, data in (("train_pools.jsonl", train), ("val_pools.jsonl", val)):
        with open(out_dir / name, "w", encoding="utf-8") as f:
            for r in data:
                f.write(json.dumps({"messages": r["messages"]}, ensure_ascii=False) + "\n")
    per_pool = Counter(r["meta"]["pool"] for r in kept)
    per_kind = Counter(r["meta"]["kind"] for r in kept)
    wl = [len(r["messages"][-1]["content"].split()) for r in kept]
    report = {"raw_rows": len(rows), "kept": len(kept), "dropped": dict(dropped), "train": len(train), "val": len(val),
              "by_pool": dict(per_pool), "by_kind": dict(per_kind),
              "answer_words_mean": round(sum(wl) / max(len(wl), 1), 1) if wl else 0,
              "train_val_split_grouped_by": "meta.base_id",
              "note": "Inspect pool/task counts and manually review Kannada quality before training."}
    (out_dir / "dataset_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    LOG.info("Finalized: %s", json.dumps(report, ensure_ascii=False))
    LOG.info("Point train_sft.py --data-dir at %s (it loads train_*.jsonl / val_*.jsonl). "
             "Keep old data out of that folder.", out_dir)


# --------------------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="Pool-based Kannada SFT distillation")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--out-dir", default=str(DEFAULT_DIR))
        p.add_argument("--host", default="localhost")
        p.add_argument("--port", type=int, default=11434, help="11434 = Ollama, 8000 = vLLM")
        p.add_argument("--model", default="gemma3:27b", help="Ollama tag or the exact vLLM model name")
        p.add_argument("--workers", type=int, default=4)
        p.add_argument("--timeout", type=int, default=120)
        p.add_argument("--eval-file", default=None, help="eval prompts to keep out of training data")
        p.add_argument("--seed", type=int, default=42)

    g = sub.add_parser("generate")
    common(g)
    g.add_argument("--stage", choices=sorted(STAGE_CONFIG), default="3k",
                   help="3k pilot, 10k controlled expansion, or 30k full run; also selects pool proportions")
    g.add_argument("--target", type=int, default=None,
                   help="override the stage target (pool proportions still come from --stage)")
    g.add_argument("--passages-file", default=None)
    g.add_argument("--retries", type=int, default=1, help="extra samples per turn on validation failure")
    g.add_argument("--retry-rejected", action="store_true")
    g.add_argument("--max-reject-log", type=int, default=3000)
    g.add_argument("--halt-after", type=int, default=40, help="stop a pool if <10%% of its first N tasks pass")
    g.add_argument("--smoke-test", action="store_true")
    g.add_argument("--smoke-n", type=int, default=30)

    e = sub.add_parser("expand")
    common(e)
    e.add_argument("--k", type=int, default=8, help="prompts requested per topic per expansion round")
    e.add_argument("--rounds", type=int, default=1,
                   help="repeat the topic catalog to increase prompt-bank capacity; inspect expansion_report.json")
    e.add_argument("--topics-file", default=None, help='JSON like {"advice": ["topic", ...], "codemixed": [...]}')

    pa = sub.add_parser("passages")
    pa.add_argument("--out-dir", default=str(DEFAULT_DIR))
    pa.add_argument("--n", type=int, default=1500)

    f = sub.add_parser("finalize")
    f.add_argument("--out-dir", default=str(DEFAULT_DIR))
    f.add_argument("--val-frac", type=float, default=0.04)

    args = ap.parse_args()
    try:
        if args.cmd == "generate":
            asyncio.run(cmd_generate(args))
        elif args.cmd == "expand":
            asyncio.run(cmd_expand(args))
        elif args.cmd == "passages":
            cmd_passages(args)
        else:
            cmd_finalize(args)
    except KeyboardInterrupt:
        LOG.info("Interrupted. Accepted rows are already on disk; rerun the same command to resume.")


if __name__ == "__main__":
    main()
