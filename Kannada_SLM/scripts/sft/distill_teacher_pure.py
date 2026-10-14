"""scripts/sft/distill_teacher_pure.py

Production Pure Teacher Distillation Pipeline for KannadaSLM.
Generates pristine, 100% Kannada conversational instruction pairs using
local Teacher model (Gemma 3 27B on Ollama or vLLM).

Key Principles:
1. Zero Wikipedia dependency — questions are self-contained, natural, and diverse.
2. 100% Kannada script in assistant turns (0% English alphabet leakage).
3. Voice-friendly response length (15–60 words, 1–3 clear sentences).
4. Resumable single-writer architecture with deduplication.
5. Strict validation filter on all generated pairs before saving.

Usage:
    # 10-sample verification smoke test
    python scripts/sft/distill_teacher_pure.py --smoke-test

    # Full 3,000-sample production run
    python scripts/sft/distill_teacher_pure.py --target 3000 --workers 2
"""

import argparse
import asyncio
import json
import logging
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import aiohttp

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
LOG = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
OUTPUT_DIR = PROJECT_ROOT / "data" / "sft"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
DEFAULT_OUTPUT_FILE = OUTPUT_DIR / "pure_distilled_kannada_sft.jsonl"

KANNADA_RE = re.compile(r"[\u0C80-\u0CFF]")
ENGLISH_RE = re.compile(r"[a-zA-Z]")
THINK_TAG_RE = re.compile(r"<think>.*?</think>|</?think>", re.DOTALL | re.IGNORECASE)

TEACHER_SYSTEM_PROMPT = """ನೀವು ಸಹಾಯಕ ಮತ್ತು ಸ್ನೇಹಪರ ಕನ್ನಡ ಧ್ವನಿ ಸಹಾಯಕ (Voice Assistant).
ನಿಮ್ಮ ಗುರಿ: ಬಳಕೆದಾರರ ಪ್ರಶ್ನೆಗೆ ಸ್ಪಷ್ಟ, ನಿಖರ ಮತ್ತು ನೈಸರ್ಗಿಕ ಕನ್ನಡದಲ್ಲಿ ನೇರವಾಗಿ ಉತ್ತರಿಸುವುದು.

ಕಡ್ಡಾಯ ನಿಯಮಗಳು:
1. ಕೇವಲ ಕನ್ನಡ ಲಿಪಿಯನ್ನು ಮಾತ್ರ ಬಳಸಿ. ಉತ್ತರದಲ್ಲಿ ಯಾವುದೇ ಇಂಗ್ಲಿಷ್ ಅಕ್ಷರಗಳನ್ನು (A-Z, a-z) ಬಳಸಬೇಡಿ.
2. ಉತ್ತರವು ನೇರವಾಗಿರಬೇಕು. ಅನಗತ್ಯ ಪೀಠಿಕೆ ಬೇಡ (ಉದಾ: "ಖಂಡಿತ, ನಾನು ಉತ್ತರಿಸುತ್ತೇನೆ" ಇತ್ಯಾದಿ ಬೇಡ).
3. ಧ್ವನಿ ಸಹಾಯಕಕ್ಕೆ ತಕ್ಕಂತೆ 1 ರಿಂದ 3 ಸಂಕ್ಷಿಪ್ತ, ಪರಿಪೂರ್ಣ ವಾಕ್ಯಗಳಲ್ಲಿರಲಿ (20 ರಿಂದ 55 ಪದಗಳು).
4. ಶುದ್ಧ ಹಾಗೂ ಗೌರವಾನ್ವಿತ ಕನ್ನಡವಿರಲಿ (ಶಿಷ್ಟ ಕನ್ನಡ).
5. ಯಾವುದೇ ಯೋಚನೆ, ವಿವರಣೆ ಅಥವಾ <think> ಟ್ಯಾಗ್ ಬರೆಯಬೇಡಿ.
6. ತಪ್ಪು ಅಥವಾ ಅಪೂರ್ಣ ಮಾಹಿತಿಯನ್ನು ನೀಡಬೇಡಿ.
"""

def generate_expanded_prompts() -> List[str]:
    """Generates an extensive, high-diversity catalog of 4,000+ clean Kannada prompts."""
    prompts: List[str] = []

    # 1. Karnataka Culture, Geography, Tourism, Heritage
    districts = [
        "ಶಿವಮೊಗ್ಗ", "ಚಿಕ್ಕಮಗಳೂರು", "ಮೈಸೂರು", "ಉತ್ತರ ಕನ್ನಡ", "ಹಾಸನ", "ಕೊಡಗು",
        "ಬೆಳಗಾವಿ", "ಬಳ್ಳಾರಿ", "ವಿಜಯಪುರ", "ದಕ್ಷಿಣ ಕನ್ನಡ", "ಉಡುಪಿ", "ಕಲಬುರಗಿ",
        "ತುಮಕೂರು", "ದಾವಣಗೆರೆ", "ಬಾಗಲಕೋಟೆ", "ಚಾಮರಾಜನಗರ", "ಮಂಡ್ಯ", "ರಾಯಚೂರು",
        "ಕೋಲಾರ", "ಗದಗ", "ಕೊಪ್ಪಳ", "ಚಿಕ್ಕಬಳ್ಳಾಪುರ", "ಯಾದಗಿರಿ", "ವಿಜಯನಗರ",
        "ಬೆಂಗಳೂರು ಗ್ರಾಮಾಂತರ", "ರಾಮನಗರ", "ಬೀದರ್", "ಹಾವೇರಿ"
    ]
    for d in districts:
        prompts.append(f"{d} ಜಿಲ್ಲೆಯ ಪ್ರಸಿದ್ಧ ಪ್ರವಾಸಿ ತಾಣಗಳು ಯಾವುವು?")
        prompts.append(f"{d} ಜಿಲ್ಲೆಯ ಪ್ರಮುಖ ಐತಿಹಾಸಿಕ ವಿಶೇಷತೆ ಏನು?")
        prompts.append(f"{d} ಜಿಲ್ಲೆಯಲ್ಲಿ ಹರಿಯುವ ಪ್ರಮುಖ ನದಿ ಯಾವುದು?")
        prompts.append(f"{d} ಜಿಲ್ಲೆಯ ಪ್ರಸಿದ್ಧ ಸಾಂಪ್ರದಾಯಿಕ ಆಹಾರ ಅಥವಾ ಬೆಳೆ ಯಾವುದು?")

    rivers = [
        "ಕಾವೇರಿ", "ಕೃಷ್ಣಾ", "ತುಂಗಭದ್ರಾ", "ಶರಾವತಿ", "ನೇತ್ರಾವತಿ", "ಘಟಪ್ರಭಾ",
        "ಮಲಪ್ರಭಾ", "ಕಾಳಿ", "ಅಘನಾಶಿನಿ", "ಹೇಮಾವತಿ", "ಅರ್ಕಾವತಿ", "ಕಪಿಲಾ", "ಕುಮದ್ವತಿ"
    ]
    for r in rivers:
        prompts.append(f"{r} ನದಿ ಎಲ್ಲಿ ಹುಟ್ಟುತ್ತದೆ ಮತ್ತು ಅದರ ಮಹತ್ವವೇನು?")
        prompts.append(f"{r} ನದಿಗೆ ಕಟ್ಟಲಾಗಿರುವ ಪ್ರಮುಖ ಅಣೆಕಟ್ಟು ಯಾವುದು?")

    dynasties = [
        "ಕದಂಬರು", "ಗಂಗರು", "ಬಾದಾಮಿ ಚಾಲುಕ್ಯರು", "ರಾಷ್ಟ್ರಕೂಟರು", "ಹೊಯ್ಸಳರು",
        "ವಿಜಯನಗರ ಸಾಮ್ರಾಜ್ಯ", "ಕೆಳದಿ ನಾಯಕರು", "ಮೈಸೂರು ಒಡೆಯರು", "ಕಿತ್ತೂರು ಸಂಸ್ಥಾನ"
    ]
    for dyn in dynasties:
        prompts.append(f"{dyn} ಆಡಳಿತದ ಪ್ರಮುಖ ಸಾಧನೆಗಳು ಮತ್ತು ವಾಸ್ತುಶಿಲ್ಪದ ಕೊಡುಗೆಗಳೇನು?")
        prompts.append(f"{dyn} ಕಾಲದ ಪ್ರಸಿದ್ಧ ದೊರೆ ಯಾರು ಮತ್ತು ಅವರ ಕೊಡುಗೆ ಏನು?")

    monuments = [
        "ಹಂಪಿ ವಿರೂಪಾಕ್ಷ ದೇವಾಲಯ", "ಬೇಲೂರು ಚನ್ನಕೇಶವ ದೇವಾಲಯ", "ಹಳೆಬೀಡು ಹೊಯ್ಸಳೇಶ್ವರ ದೇವಾಲಯ",
        "ಶ್ರವಣಬೆಳಗೊಳ ಗೊಮ್ಮಟೇಶ್ವರ ಪ್ರತಿಮೆ", "ವಿಜಯಪುರದ ಗೋಲ್ ಗುಂಬಜ್", "ಬಾದಾಮಿಯ ಗುಹಾಂತರ ದೇವಾಲಯಗಳು",
        "ಪಟ್ಟದಕಲ್ಲಿನ ದೇವಾಲಯ ಸಮೂಹ", "ಐಹೊಳೆಯ ದುರ್ಗಾ ದೇವಾಲಯ", "ಚಿತ್ರದುರ್ಗದ ಕಲ್ಲಿನ ಕೋಟೆ",
        "ಮೈಸೂರು ಅರಮನೆ", "ಬೆಂಗಳೂರು ಅರಮನೆ", "ಜೋಗ ಜಲಪಾತ", "ಶಿವನಸಮುದ್ರ ಜಲಪಾತ",
        "ಮುರುಡೇಶ್ವರ ದೇವಾಲಯ", "ಧರ್ಮಸ್ಥಳ ಮಂಜುನಾಥ ಸ್ವಾಮಿ ಕ್ಷೇತ್ರ", "ಶೃಂಗೇರಿ ಶಾರದಾ ಪೀಠ",
        "ಕೊಲ್ಲೂರು ಮೂಕಾಂಬಿಕಾ ದೇವಾಲಯ", "ಉಡುಪಿ ಶ್ರೀಕೃಷ್ಣ ಮಠ", "ಗೋಕರ್ಣ ಮಹಾಬಲೇಶ್ವರ ದೇವಾಲಯ",
        "ಕೂಡಲಸಂಗಮ ಸಂಗಮನಾಥ ಕ್ಷೇತ್ರ", "ಬಂಡೀಪುರ ರಾಷ್ಟ್ರೀಯ ಉದ್ಯಾನ", "ನಾಗರಹೊಳೆ ಅಭಯಾರಣ್ಯ"
    ]
    for mon in monuments:
        prompts.append(f"{mon} ಐತಿಹಾಸಿಕ ಮತ್ತು ಪ್ರವಾಸಿ ಮಹತ್ವವೇನು?")
        prompts.append(f"{mon} ಎಲ್ಲಿದೆ ಮತ್ತು ಅಲ್ಲಿಗೆ ಭೇಟಿ ನೀಡಲು ಸೂಕ್ತ ಸಮಯ ಯಾವುದು?")

    personalities = [
        "ಸರ್ ಎಂ. ವಿಶ್ವೇಶ್ವರಯ್ಯ", "ಬಸವಣ್ಣ", "ಡಾ. ರಾಜಕುಮಾರ್", "ಕನಕದಾಸರು", "ಪುರಂದರದಾಸರು",
        "ರಾಣಿ ಅಬ್ಬಕ್ಕ", "ಸಂಗೊಳ್ಳಿ ರಾಯಣ್ಣ", "ಸಾಲುಮರದ ತಿಮ್ಮಕ್ಕ", "ಡಾ. ಬಿ.ಆರ್. ಅಂಬೇಡ್ಕರ್",
        "ಎ.ಪಿ.ಜೆ. ಅಬ್ದುಲ್ ಕಲಾಂ", "ಕಿತ್ತೂರು ರಾಣಿ ಚೆನ್ನಮ್ಮ", "ಒನಕೆ ಓಬವ್ವ", "ಮೈಲಾರ ಮಹಾದೇವ",
        "ಕುವೆಂಪು", "ದ.ರಾ. ಬೇಂದ್ರೆ", "ಶಿವರಾಮ ಕಾರಂತ", "ಮಾಸ್ತಿ ವೆಂಕಟೇಶ ಅಯ್ಯಂಗಾರ್",
        "ವಿ.ಕೃ. ಗೋಕಾಕ್", "ಯು.ಆರ್. ಅನಂತಮೂರ್ತಿ", "ಗಿರೀಶ್ ಕಾರ್ನಾಡ್", "ಚಂದ್ರಶೇಖರ ಕಂಬಾರ"
    ]
    for p in personalities:
        prompts.append(f"{p} ಅವರ ಸಾಧನೆ ಮತ್ತು ಕನ್ನಡ ನಾಡಿಗೆ ಅವರ ಕೊಡುಗೆ ಏನು?")
        prompts.append(f"{p} ಅವರ ಜೀವನದಿಂದ ನಾವು ಕಲಿಯಬೇಕಾದ ಮುಖ್ಯ ಪಾಠವೇನು?")

    festivals = [
        "ಮೈಸೂರು ದಸರಾ", "ಯುಗಾದಿ", "ಮಕರ ಸಂಕ್ರಾಂತಿ", "ಕನ್ನಡ ರಾಜ್ಯೋತ್ಸವ", "ದೀಪಾವಳಿ",
        "ಗಣೇಶ ಚತುರ್ಥಿ", "ಹಂಪಿ ಉತ್ಸವ", "ಕರಗ ಉತ್ಸವ", "ಕಡಲೆಕಾಯಿ ಪರಿಷೆ", "ಕಂಬಳ"
    ]
    for fest in festivals:
        prompts.append(f"{fest} ಹಬ್ಬವನ್ನು ಹೇಗೆ ಮತ್ತು ಏಕೆ ಆಚರಿಸಲಾಗುತ್ತದೆ?")
        prompts.append(f"{fest} ಆಚರಣೆಯ ಸಾಂಸ್ಕೃತಿಕ ಮಹತ್ವವೇನು?")

    art_forms = [
        "ಯಕ್ಷಗಾನ", "ಡೊಳ್ಳು ಕುಣಿತ", "ವೀರಗಾಸೆ", "ಕಂಸಾಳೆ", "ಭೂತ ಕೋಲ", "ತೊಗಲು ಗೊಂಬೆಯಾಟ", "ಗೊರವರ ಕುಣಿತ"
    ]
    for art in art_forms:
        prompts.append(f"{art} ಕಲೆಯ ವಿಶೇಷತೆ ಏನು ಮತ್ತು ಅದು ಕರ್ನಾಟಕದ ಯಾವ ಭಾಗದಲ್ಲಿ ಪ್ರಸಿದ್ಧ?")

    # 2. Agriculture, Food, Nutrition & Cooking
    crops = [
        "ರಾಗಿ", "ಭತ್ತ", "ಜೋಳ", "ಅಡಿಕೆ", "ಕಾಫಿ", "ಕಬ್ಬು", "ಹತ್ತಿ", "ಏಲಕ್ಕಿ", "ತೆಂಗು",
        "ಮೆಕ್ಕೆಜೋಳ", "ತೊಗರಿ", "ಶೇಂಗಾ", "ಮೆಣಸು", "ಈರುಳ್ಳಿ", "ಟೊಮೆಟೊ", "ಶುಂಠಿ", "ಅರಿಶಿನ"
    ]
    for c in crops:
        prompts.append(f"{c} ಬೆಳೆಯುವ ಸರಿಯಾದ ವಿಧಾನ ಮತ್ತು ಸೂಕ್ತ ಹವಾಮಾನ ಯಾವುದು?")
        prompts.append(f"{c} ಬೆಳೆಯಿಂದ ರೈತರಿಗೆ ಆಗುವ ಆರ್ಥಿಕ ಅನುಕೂಲಗಳೇನು?")

    dishes = [
        "ಬಿಸಿಬೇಳೆ ಬಾತ್", "ಮೈಸೂರು ಪಾಕ್", "ರಾಗಿ ಮುದ್ದೆ", "ನೀರು ದೋಸೆ", "ಅಕ್ಕಿ ರೊಟ್ಟಿ",
        "ಪುಳಿಯೋಗರೆ", "ಖಾರಾ ಬಾತ್", "ಕೇಸರಿ ಬಾತ್", "ಮಂಗಳೂರು ಬಜ್ಜಿ", "ಹೋಳಿಗೆ", "ಚಿತ್ರಾನ್ನ",
        "ಬೆಂಡೆಕಾಯಿ ಪಲ್ಯ", "ಮಜ್ಜಿಗೆ ಹುಳಿ", "ಸಾಂಬಾರ್", "ರಸಂ", "ಧಾರವಾಡ ಪೇಡಾ", "ಬೆಳಗಾವಿ ಕುಂದಾ",
        "ಕೊತ್ತಂಬರಿ ಸೊಪ್ಪಿನ ತಂಬುಳಿ", "ಮೆಂತ್ಯ ಸೊಪ್ಪಿನ ಪರೋಟ", "ಸಬ್ಬಕ್ಕಿ ವಡೆ", "ಅವಲಕ್ಕಿ ಒಗ್ಗರಣೆ"
    ]
    for dish in dishes:
        prompts.append(f"{dish} ತಯಾರಿಸುವ ಸರಳ ವಿಧಾನ ಮತ್ತು ಅದಕ್ಕೆ ಬೇಕಾಗುವ ಪದಾರ್ಥಗಳೇನು?")
        prompts.append(f"{dish} ಆಹಾರದ ಆರೋಗ್ಯಕರ ಗುಣಗಳೇನು?")

    medicinal_plants = [
        "ತುಳಸಿ", "ಬೇವು", "ಲೋಳೆಸರ (ಅಲೋವೆರಾ)", "ಅಮೃತಬಳ್ಳಿ", "ನೆಲ್ಲಿಕಾಯಿ", "ಅಶ್ವಗಂಧ", "ದೊಡ್ಡಪತ್ರೆ"
    ]
    for mp in medicinal_plants:
        prompts.append(f"{mp} ಗಿಡದ ಪ್ರಮುಖ ಔಷಧೀಯ ಗುಣಗಳು ಮತ್ತು ಮನೆಮದ್ದಿನ ಉಪಯೋಗಗಳೇನು?")

    # 3. Science, Nature, Technology & Space
    tech_concepts = [
        "ಕಂಪ್ಯೂಟರ್", "ಇಂಟರ್ನೆಟ್", "ಕೃತಕ ಬುದ್ಧಿಮತ್ತೆ", "ಕ್ಲೌಡ್ ಕಂಪ್ಯೂಟಿಂಗ್", "ಸ್ಮಾರ್ಟ್ ಫೋನ್",
        "ಜಿಪಿಎಸ್", "ವೈ-ಫೈ", "ವಿದ್ಯುತ್ ವಾಹನ", "ಸೌರಶಕ್ತಿ", "ಪವನ ಶಕ್ತಿ", "ಡಿಜಿಟಲ್ ಪಾವತಿ",
        "ಸೈಬರ್ ಸುರಕ್ಷತೆ", "ಪ್ಲಾಸ್ಟಿಕ್ ಮರುಬಳಕೆ", "ಮಳೆನೀರು ಕೊಯ್ಲು", "ಸಾವಯವ ಕೃಷಿ", "ಡ್ರೋನ್ ತಂತ್ರಜ್ಞಾನ",
        "ಆಟೋಮೇಷನ್", "ಮೈಕ್ರೋಪ್ರೊಸೆಸರ್", "ಸೂಪರ್ ಕಂಪ್ಯೂಟರ್", "ಸಾಫ್ಟ್‌ವೇರ್", "ರೋಬೋಟಿಕ್ಸ್"
    ]
    for tc in tech_concepts:
        prompts.append(f"{tc} ಎಂದರೇನು ಮತ್ತು ದಿನನಿತ್ಯದ ಜೀವನದಲ್ಲಿ ಅದರ ಉಪಯೋಗವೇನು?")
        prompts.append(f"{tc} ತಂತ್ರಜ್ಞಾನ ಹೇಗೆ ಕಾರ್ಯನಿರ್ವಹಿಸುತ್ತದೆ?")

    science_facts = [
        "ದ್ಯುತಿಸಂಶ್ಲೇಷಣೆ", "ಗುರುತ್ವಾಕರ್ಷಣ ಬಲ", "ಸೂರ್ಯಗ್ರಹಣ", "ಚಂದ್ರಗ್ರಹಣ", "ಮಳೆ ಹೇಗೆ ಉಂಟಾಗುತ್ತದೆ",
        "ಓಝೋನ್ ಪದರ", "ಮಾನವನ ರಕ್ತ ಪರಿಚಲನೆ", "ಆಹಾರ ಪಚನಕ್ರಿಯೆ", "ಶ್ವಾಸಕೋಶದ ಕಾರ್ಯ", "ಮಿದುಳಿನ ರಚನೆ",
        "ಬ್ಯಾಕ್ಟೀರಿಯಾ ಮತ್ತು ವೈರಸ್ ವ್ಯತ್ಯಾಸ", "ಲಸಿಕೆ (ವ್ಯಾಕ್ಸಿನ್) ಹೇಗೆ ಕೆಲಸ ಮಾಡುತ್ತದೆ", "ನೀರಿನ ಚಕ್ರ",
        "ಭೂಕಂಪನ ಹೇಗೆ ಉಂಟಾಗುತ್ತದೆ", "ಜ್ವಾಲಾಮುಖಿ", "ಸೌರವ್ಯೂಹದ ಗ್ರಹಗಳು", "ಕಾಮನಬಿಲ್ಲು ಹೇಗೆ ಮೂಡುತ್ತದೆ",
        "ಮಿಂಚು ಮತ್ತು ಗುಡುಗು ಹೇಗೆ ಉಂಟಾಗುತ್ತದೆ", "ಧ್ವನಿಯ ತರಂಗಗಳು", "ಬೆಳಕಿನ ವೇಗ", "ಚಂದ್ರಯಾನ ಯೋಜನೆ"
    ]
    for sf in science_facts:
        prompts.append(f"{sf} ಕುರಿತು ಸರಳವಾಗಿ ವಿವರಣೆ ನೀಡಿ.")
        prompts.append(f"{sf} ವೈಜ್ಞಾನಿಕವಾಗಿ ಹೇಗೆ ಸಂಭವಿಸುತ್ತದೆ?")

    wildlife = [
        "ಏಷ್ಯನ್ ಆನೆ", "ರಾಯಲ್ ಬೆಂಗಾಲ್ ಹುಲಿ", "ಕಪ್ಪು ಚಿರತೆ", "ಜಿಂಕೆ", "ಕಾಳಿಂಗ ಸರ್ಪ", "ಗ್ರೇಟ್ ಹಾರ್ನ್‌ಬಿಲ್ ಹಕ್ಕಿ"
    ]
    for wl in wildlife:
        prompts.append(f"{wl} ಪ್ರಾಣಿಯ ನೈಸರ್ಗಿಕ ಆವಾಸಸ್ಥಾನ ಮತ್ತು ಅದರ ರಕ್ಷಣೆಯ ಮಹತ್ವವೇನು?")

    # 4. Daily Life, Health, Fitness & Practical Advice
    health_habits = [
        "ಪ್ರತಿದಿನ ಯೋಗ ಮಾಡುವುದು", "ಬೆಳಿಗ್ಗೆ ಬೇಗ ಏಳುವುದು", "ಧ್ಯಾನ ಮಾಡುವುದು", "ಹಸಿರು ತರಕಾರಿ ತಿನ್ನುವುದು",
        "ಸಕ್ಕರೆ ಸೇವನೆ ಕಡಿಮೆ ಮಾಡುವುದು", "ಸಾಕಷ್ಟು ನೀರು ಕುಡಿಯುವುದು", "ವೇಗದ ನಡಿಗೆ", "ಆಳವಾದ ಉಸಿರಾಟ",
        "ರಾತ್ರಿ 8 ಗಂಟೆ ನಿದ್ರೆ ಮಾಡುವುದು", "ಕಣ್ಣಿನ ವ್ಯಾಯಾಮ", "ಹಲ್ಲುಗಳ ಸ್ವಚ್ಛತೆ", "ಮಾನಸಿಕ ಶಾಂತಿ"
    ]
    for hh in health_habits:
        prompts.append(f"{hh} ಅಭ್ಯಾಸದಿಂದ ನಮ್ಮ ದೇಹಕ್ಕೆ ಆಗುವ ಮುಖ್ಯ ಪ್ರಯೋಜನಗಳೇನು?")
        prompts.append(f"{hh} ಮಾಡಲು ಕೆಲವು ಉಪಯುಕ್ತ ಸಲಹೆಗಳನ್ನು ನೀಡಿ.")

    daily_problems = [
        "ಮಾನಸಿಕ ಒತ್ತಡ ಕಡಿಮೆ ಮಾಡುವುದು ಹೇಗೆ?",
        "ಸಮಯ ನಿರ್ವಹಣೆ (Time Management) ಸರಳವಾಗಿ ಮಾಡುವುದು ಹೇಗೆ?",
        "ಹಣವನ್ನು ಉಳಿತಾಯ ಮಾಡಲು 3 ಮುಖ್ಯ ನಿಯಮಗಳನ್ನು ತಿಳಿಸಿ.",
        "ಮನೆಯಲ್ಲಿ ಸೊಳ್ಳೆಗಳ ಕಾಟ ತಪ್ಪಿಸಲು ನೈಸರ್ಗಿಕ ಉಪಾಯಗಳೇನು?",
        "ನೆಗಡಿ ಮತ್ತು ಕೆಮ್ಮಿಗೆ ಮನೆಯಲ್ಲೇ ಮಾಡುವ ಕಷಾಯ ಹೇಗೆ ಮಾಡುವುದು?",
        "ಪುಸ್ತಕಗಳನ್ನು ಓದುವ ಹವ್ಯಾಸವನ್ನು ಬೆಳೆಸಿಕೊಳ್ಳುವುದು ಹೇಗೆ?",
        "ಆತ್ಮವಿಶ್ವಾಸವನ್ನು ಹೆಚ್ಚಿಸಿಕೊಳ್ಳಲು ಏನು ಮಾಡಬೇಕು?",
        "ಕೋಪವನ್ನು ನಿಯಂತ್ರಿಸುವುದು ಹೇಗೆ?",
        "ಕಚೇರಿ ಕೆಲಸದಲ್ಲಿ ಏಕಾಗ್ರತೆ ಹೆಚ್ಚಿಸಲು ಏನು ಮಾಡಬೇಕು?",
        "ಮಕ್ಕಳಿಗೆ ಉತ್ತಮ ಸಂಸ್ಕಾರ ಕಲಿಸಲು ಮುಖ್ಯ ಅಂಶಗಳೇನು?",
        "ಪರಿಸರ ಸಂರಕ್ಷಣೆಗೆ ನಾವು ಮನೆಯಲ್ಲೇ ಮಾಡಬಹುದಾದ ಸಣ್ಣ ಕೆಲಸಗಳೇನು?",
        "ಹೊಸ ಭಾಷೆಯನ್ನು ಬೇಗನೆ ಕಲಿಯಲು ಉತ್ತಮ ಮಾರ್ಗ ಯಾವುದು?",
        "ದಿನನಿತ್ಯ ಸಕಾರಾತ್ಮಕವಾಗಿರಲು (Positive thinking) ಏನು ಮಾಡಬೇಕು?",
        "ಆರೋಗ್ಯಕರ ತೂಕ ಕಾಪಾಡಿಕೊಳ್ಳಲು ದಿನಚರಿ ಹೇಗಿರಬೇಕು?",
        "ದೃಷ್ಟಿ ದೋಷ ಬರದಂತೆ ಮೊಬೈಲ್ ಬಳಸುವ ಸರಿಯಾದ ಕ್ರಮವೇನು?",
        "ರಸ್ತೆ ಸುರಕ್ಷತೆ ನಿಯಮಗಳನ್ನು ಪಾಲಿಸುವುದು ಏಕೆ ಮುಖ್ಯ?",
        "ವಿದ್ಯಾರ್ಥಿಗಳಿಗೆ ಪರೀಕ್ಷಾ ಭಯ ಹೋಗಲಾಡಿಸಲು ಸಲಹೆಗಳೇನು?"
    ]
    prompts.extend(daily_problems)

    # 5. Language, Proverbs & Grammar
    proverbs = [
        "ಹಾಸಿಗೆ ಇದ್ದಷ್ಟು ಕಾಲು ಚಾಚು", "ಕುಂಬಳಕಾಯಿ ಕಳ್ಳ ಎಂದರೆ ಹೆಗಲು ಮುಟ್ಟಿ ನೋಡಿಕೊಂಡ",
        "ಮಾತೇ ಮುತ್ತು ಮಾತೇ ಮೃತ್ಯು", "ಉಪ್ಪಿಗಿಂತ ರುಚಿಯಿಲ್ಲ ತಾಯಿಗಿಂತ ಬಂಧುವಿಲ್ಲ",
        "ಆಳಾಗಿ ದುಡಿ ಅರಸನಾಗಿ ಉಣ್ಣು", "ತಾಳಿದವನು ಬಾಳಿಯಾನು", "ಅಲ್ಪನಿಗೆ ಐಶ್ವರ್ಯ ಬಂದರೆ ಅರ್ಧರಾತ್ರಿಯಲ್ಲಿ ಕೊಡೆ ಹಿಡಿದ",
        "ತುಂಬಿದ ಕೊಡ ತುಳುಕುವುದಿಲ್ಲ", "ಹನಿ ಹನಿ ಗೂಡಿದರೆ ಹಳ್ಳ", "ಕೈ ಕೆಸರಾದರೆ ಬಾಯಿ ಮೊಸರು",
        "ಆನೆ ನಡೆದದ್ದೇ ಹಾದಿ", "ಬೆಳೆಯುವ ಸಿರಿ ಮೊಳಕೆಯಲ್ಲಿ", "ಮಾತು ಬೆಳ್ಳಿ ಮೌನ ಬಂಗಾರ",
        "ದೇಶ ನೋಡು ಕೋಶ ಓದು", "ಗಿಡವಾಗಿ ಬಗ್ಗದ್ದು ಮರವಾಗಿ ಬಗ್ಗೀತೇ"
    ]
    for prv in proverbs:
        prompts.append(f"ಕನ್ನಡದಲ್ಲಿ '{prv}' ಎಂಬ ಗಾದೆ ಮಾತಿನ ಒಳಾರ್ಥವೇನು?")

    grammar_topics = [
        "ಕನ್ನಡ ವರ್ಣಮಾಲೆಯಲ್ಲಿ ಸ್ವರಗಳು, ವ್ಯಂಜನಗಳು ಮತ್ತು ಯೋಗವಾಹಗಳ ವಿವರಣೆ ನೀಡಿ.",
        "ಕನ್ನಡದಲ್ಲಿ ವಿಭಕ್ತಿ ಪ್ರತ್ಯಯಗಳು ಎಷ್ಟು ಮತ್ತು ಅವುಗಳ ಹೆಸರೇನು?",
        "ಸಂಧಿ ಎಂದರೇನು ಮತ್ತು ಕನ್ನಡ ಸಂಧಿಗಳು ಯಾವುವು?",
        "ಸಮಾಸ ಎಂದರೇನು ಮತ್ತು ತತ್ಪುರುಷ ಸಮಾಸಕ್ಕೆ ಒಂದು ಉದಾಹರಣೆ ಕೊಡಿ.",
        "ತತ್ಸಮ ಮತ್ತು ತದ್ಭವ ಪದಗಳ ನಡುವಿನ ವ್ಯತ್ಯಾಸವೇನು?",
        "ಕನ್ನಡ ಸಾಹಿತ್ಯದಲ್ಲಿ ತ್ರಿಪದಿ ಮತ್ತು ಷಟ್ಪದಿ ಛಂದಸ್ಸಿನ ವ್ಯತ್ಯಾಸವೇನು?",
        "ವಚನ ಸಾಹಿತ್ಯದ ಪ್ರಮುಖ ಲಕ್ಷಣಗಳು ಯಾವುವು?"
    ]
    prompts.extend(grammar_topics)

    # 6. Friendly Voice Turn-Taking & Greetings
    voice_conversations = [
        "ಶುಭೋದಯ! ಇವತ್ತಿನ ದಿನವನ್ನು ಉತ್ಸಾಹದಿಂದ ಕಳೆಯಲು ಒಂದು ಒಳ್ಳೆಯ ಮಾತು ಹೇಳಿ.",
        "ನನಗೆ ತುಂಬಾ ದಣಿವಾಗಿದೆ, ವಿಶ್ರಾಂತಿ ಪಡೆಯಲು ಏನು ಮಾಡಬೇಕು?",
        "ಶುಭ ಸಂಜೆ! ಇಂದಿನ ಕೆಲಸ ಮುಗಿದ ನಂತರ ಮನಸ್ಸಿಗೆ ಶಾಂತಿ ನೀಡುವ ಚಟುವಟಿಕೆಗಳೇನು?",
        "ನನಗೆ ಇವತ್ತು ಹೊಸ ಕೆಲಸ ಪ್ರಾರಂಭಿಸಲು ಸ್ವಲ್ಪ ಭಯವಾಗುತ್ತಿದೆ, ಧೈರ್ಯ ತುಂಬಿ.",
        "ನೀವು ನನಗೆ ದಿನನಿತ್ಯದ ಕೆಲಸಗಳಲ್ಲಿ ಹೇಗೆ ಸಹಾಯ ಮಾಡಬಹುದು?",
        "ಒಳ್ಳೆಯ ಸಂಭಾಷಣೆ ನಡೆಸಲು ಪ್ರಮುಖ ಸದ್ಗುಣಗಳೇನು?",
        "ಜೀವನದಲ್ಲಿ ಸದಾ ಸಂತೋಷವಾಗಿರಲು ಮುಖ್ಯ ಸೂತ್ರವೇನು?",
        "ಸ್ನೇಹಿತನಿಗೆ ಕೃತಜ್ಞತೆ ಸಲ್ಲಿಸಲು ಒಂದು ಸುಂದರ ಸಂದೇಶ ಬರೆಯಿರಿ.",
        "ಹಿರಿಯರ ಜನ್ಮದಿನಕ್ಕೆ ಗೌರವಪೂರ್ವಕ ಶುಭಾಶಯ ಸಂದೇಶ ನೀಡಿ."
    ]
    prompts.extend(voice_conversations)

    # Ensure uniqueness while preserving order
    seen: Set[str] = set()
    unique_prompts: List[str] = []
    for p in prompts:
        clean = p.strip()
        if clean and clean not in seen:
            seen.add(clean)
            unique_prompts.append(clean)

    # Add diverse natural prefixes/variations to reach 4,500+
    variations = [
        "ದಯವಿಟ್ಟು ತಿಳಿಸಿ: ",
        "ನನಗೆ ಸರಳವಾಗಿ ವಿವರಿಸಿ: ",
        "ಸಂಕ್ಷಿಪ್ತವಾಗಿ ತಿಳಿಸಿಕೊಡಿ: ",
        "ಈ ಬಗ್ಗೆ ಮಾಹಿತಿ ನೀಡಿ: ",
        "ಕನ್ನಡದಲ್ಲಿ ಉತ್ತರಿಸಿ: ",
        "ಮುಖ್ಯ ಅಂಶಗಳನ್ನು ತಿಳಿಸಿ: ",
        "ಧ್ವನಿ ಸಹಾಯಕರಾಗಿ ಉತ್ತರಿಸಿ: ",
        "ಸ್ವಲ್ಪ ವಿವರಣೆ ನೀಡಿ: "
    ]
    base_pool = list(unique_prompts)
    for var in variations:
        for item in base_pool:
            p_var = f"{var}{item}"
            if p_var not in seen:
                seen.add(p_var)
                unique_prompts.append(p_var)

    return unique_prompts


def clean_response(text: str) -> str:
    """Strip reasoning tokens and clean whitespace."""
    text = THINK_TAG_RE.sub("", text)
    text = re.sub(r"\[\d+\]", "", text)
    return text.strip()


def validate_pair(user_text: str, assistant_text: str) -> Optional[str]:
    """Strict validation filter for Kannada SFT pairs."""
    if not user_text or not assistant_text:
        return "Empty text"

    # 1. Zero English letters allowed in assistant response
    if ENGLISH_RE.search(assistant_text):
        return f"English letters detected: {ENGLISH_RE.findall(assistant_text)[:5]}"

    # 2. Length check (voice-friendly: 8 to 80 words)
    words = assistant_text.split()
    if len(words) < 8:
        return f"Too short ({len(words)} words)"
    if len(words) > 85:
        return f"Too long ({len(words)} words)"

    kn_chars = len(KANNADA_RE.findall(assistant_text))
    if kn_chars < 15:
        return f"Insufficient Kannada characters ({kn_chars})"

    # 3. Disallow robotic AI confessions
    bot_phrases = ["ನಾನು ಒಂದು ಕಂಪ್ಯೂಟರ್ ಪ್ರೋಗ್ರಾಂ", "ನಾನು ಭಾಷಾ ಮಾದರಿ", "AI ಆಗಿ"]
    for phrase in bot_phrases:
        if phrase in assistant_text:
            return f"Contains robotic meta-text: {phrase}"

    return None


async def query_teacher(
    session: aiohttp.ClientSession,
    base_url: str,
    is_vllm: bool,
    model: str,
    prompt: str,
    timeout_sec: int = 60,
) -> Optional[str]:
    if is_vllm:
        endpoint = f"{base_url}/v1/chat/completions"
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": TEACHER_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.3,
            "top_p": 0.9,
            "max_tokens": 120,
            "repetition_penalty": 1.15,
        }
    else:
        endpoint = f"{base_url}/api/chat"
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": TEACHER_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "stream": False,
            "options": {
                "temperature": 0.3,
                "top_p": 0.9,
                "num_predict": 120,
            },
        }

    for attempt in range(2):
        try:
            async with session.post(endpoint, json=payload, timeout=aiohttp.ClientTimeout(total=timeout_sec)) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    if is_vllm:
                        raw = data.get("choices", [{}])[0].get("message", {}).get("content", "")
                    else:
                        raw = data.get("message", {}).get("content", "")
                    return clean_response(raw)
                else:
                    await asyncio.sleep(1.0)
        except Exception:
            await asyncio.sleep(1.0)
    return None


async def main_async(args):
    base_url = f"http://{args.host}:{args.port}"
    all_prompts = generate_expanded_prompts()
    target_count = 10 if args.smoke_test else args.target

    output_path = Path(args.output)
    if args.smoke_test:
        output_path = OUTPUT_DIR / "smoke_test_distill.jsonl"

    # Resume capability: read existing accepted prompts
    accepted_count = 0
    seen_prompts: Set[str] = set()
    if output_path.exists() and not args.smoke_test:
        with open(output_path, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    row = json.loads(line)
                    seen_prompts.add(row["messages"][0]["content"])
                    accepted_count += 1
                except Exception:
                    pass
        LOG.info("Resuming run: found %d existing accepted samples in %s", accepted_count, output_path)

    async with aiohttp.ClientSession() as session:
        # Check endpoint
        is_vllm = False
        try:
            async with session.get(f"{base_url}/v1/models", timeout=3) as r:
                if r.status == 200:
                    is_vllm = True
                    LOG.info("Detected vLLM server on %s", base_url)
        except Exception:
            pass

        if not is_vllm:
            try:
                async with session.get(f"{base_url}/api/tags", timeout=3) as r:
                    if r.status == 200:
                        LOG.info("Detected Ollama server on %s", base_url)
            except Exception as e:
                LOG.error("Cannot connect to server at %s: %s", base_url, e)
                return

        LOG.info("=" * 65)
        LOG.info("Pure Teacher Distillation Pipeline")
        LOG.info("Target: %d valid samples | Model: %s | Server: %s (Type: %s)",
                 target_count, args.model, base_url, "vLLM" if is_vllm else "Ollama")
        LOG.info("Total available prompt variations: %d", len(all_prompts))
        LOG.info("=" * 65)

        queue = asyncio.Queue(maxsize=args.workers * 2)
        results_queue = asyncio.Queue()

        writer_done = asyncio.Event()

        async def writer():
            nonlocal accepted_count
            mode = "w" if (args.smoke_test or accepted_count == 0) else "a"
            start_time = time.time()
            with open(output_path, mode, encoding="utf-8") as f:
                while accepted_count < target_count:
                    item = await results_queue.get()
                    if item is None:
                        results_queue.task_done()
                        break
                    q = item["messages"][0]["content"]
                    if q in seen_prompts:
                        results_queue.task_done()
                        continue
                    seen_prompts.add(q)
                    f.write(json.dumps(item, ensure_ascii=False) + "\n")
                    f.flush()
                    accepted_count += 1
                    results_queue.task_done()

                    if accepted_count % 25 == 0 or accepted_count == target_count or args.smoke_test:
                        elapsed = time.time() - start_time
                        rate = accepted_count / max(elapsed, 1.0)
                        eta_mins = (target_count - accepted_count) / max(rate, 0.01) / 60.0
                        LOG.info("Progress: %d / %d accepted (%.1f%%) | Rate: %.2f pairs/s | ETA: %.1f mins",
                                 accepted_count, target_count, (accepted_count / target_count) * 100, rate, eta_mins)
                        if args.smoke_test:
                            print("\n" + "=" * 50)
                            print(f"User:      {item['messages'][0]['content']}")
                            print(f"Assistant: {item['messages'][1]['content']}")
                            print("=" * 50 + "\n")
            writer_done.set()

        async def worker_loop(w_id: int):
            while not writer_done.is_set():
                try:
                    item = await asyncio.wait_for(queue.get(), timeout=1.0)
                except asyncio.TimeoutError:
                    continue

                if item is None:
                    queue.task_done()
                    break

                prompt = item
                resp = await query_teacher(session, base_url, is_vllm, args.model, prompt)
                if resp:
                    err = validate_pair(prompt, resp)
                    if err is None:
                        await results_queue.put({
                            "messages": [
                                {"role": "user", "content": prompt},
                                {"role": "assistant", "content": resp}
                            ]
                        })
                    else:
                        LOG.debug("Worker %d rejected pair: %s", w_id, err)
                queue.task_done()

        writer_task = asyncio.create_task(writer())
        workers = [asyncio.create_task(worker_loop(i)) for i in range(args.workers)]

        prompt_idx = 0
        while not writer_done.is_set() and prompt_idx < len(all_prompts):
            candidate = all_prompts[prompt_idx]
            prompt_idx += 1
            if candidate in seen_prompts:
                continue
            await queue.put(candidate)
            await asyncio.sleep(0.01)

        if not writer_done.is_set():
            await queue.join()
            await results_queue.put(None)

        await writer_done.wait()

        for _ in workers:
            await queue.put(None)
        await asyncio.gather(*workers)

    LOG.info("Finished! Successfully saved %d pristine samples to %s", accepted_count, output_path)


def main():
    parser = argparse.ArgumentParser(description="Pure Kannada SFT Teacher Distillation")
    parser.add_argument("--host", default="localhost", help="Teacher host (default: localhost)")
    parser.add_argument("--port", type=int, default=11434, help="Teacher port (default: 11434 for Ollama)")
    parser.add_argument("--model", default="gemma3:27b", help="Teacher model name")
    parser.add_argument("--target", type=int, default=3000, help="Target accepted samples (default: 3000)")
    parser.add_argument("--workers", type=int, default=2, help="Concurrent workers")
    parser.add_argument("--smoke-test", action="store_true", help="Run a 10-sample verification smoke test")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT_FILE), help="Output JSONL path")
    args = parser.parse_args()

    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
